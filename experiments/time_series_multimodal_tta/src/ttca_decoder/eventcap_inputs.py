"""Build issue-aligned historical records for every forecastable window, without outcome files."""
import argparse
import csv
import json
import pickle
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
import pandas as pd
import requests
import ground_data as gd
from ground_reader import metadata,publish
from eventllm_sources import RAW,STATIONS,mos
from eventllm_data import MORTALITY
from eventllm_extend import INTRO,DETAIL
from eventllm_api import Reader,MODEL,OPTIONS,digest

RUNS=gd.AREA/"runs_timecap_ttca"
OLD=RUNS/"timecap_eventsummary_n400_t0_s2026"
ILI="https://api.delphi.cmu.edu/epidata/fluview/?regions=nat&epiweeks=202201-202420&lag=1"
ORDER=("finance_sp500","healthcare_positive","healthcare_mortality","weather_hs","weather_ny","weather_sf")
LIMIT=320


def records(ds):
    f=(gd.CALENDAR if ds==gd.MORT else gd.ARCHIVE)/"split_manifest.csv"
    with f.open() as stream:
        rows=[r for r in csv.DictReader(stream) if r["dataset"]==ds]
    paths=gd.read(gd.SOURCE/"summary_paths.json")
    folder=gd.SOURCE/paths["summary_roots"][ds]
    pattern=paths["filename_patterns"][ds]
    if ds==gd.MORT:
        x,days=gd.mortality()
        with (gd.ROOT/"dataset/healthcare/time_series_mortality.pkl").open("rb") as stream:
            old=pickle.load(stream)
        pos={key:i for i,key in enumerate(old[:,0])}
    data=[]
    for i,r in enumerate(rows):
        start,end,ready=[int(r[k]) for k in ("input_start_row","input_end_row","target_ready_row")]
        assert start==i*(24 if ds in STATIONS else 1)
        key=start
        day=r["target_ready_time"][:10]
        if ds=="healthcare_positive":
            day=gd.calendar(*map(int,day.split())).isoformat()
        if ds==gd.MORT:
            assert day==days[ready]
            key=pos[x[i,0]]
            if key>=len(old)-20 or not np.array_equal(old[key:key+20],x[i:i+20]):
                key=-1
        hist=(folder/pattern.format(index=key)).read_text().strip() if key>=0 else ""
        v=dict(id=r["sample_id"],ds=ds,i=i,start=start,end=end,ready=ready,date=day,
               source=key,history=hist,original=r["original"],strict=r["strict"])
        if key<0:
            v["repair"]=MORTALITY+"\n".join(f"{a:g}, {b:g}, {c:g}, {d:.3f}"
                                            for a,b,c,d in x[i:i+20,1:].astype(float))
        data.append(v)
    assert len(set(r["id"] for r in data))==len(rows)
    assert all(a["date"]<b["date"] for a,b in zip(data,data[1:]))
    return data


def get_ili(out):
    path=out/"ili.json"
    if not path.exists():
        with requests.Session() as s:
            s.trust_env=False
            r=s.get(ILI,timeout=60)
            r.raise_for_status()
            assert len(r.json()["epidata"])>100
            publish(path,lambda f:f.write(r.content))
            metadata(out/"ili.source.json",dict(url=ILI,sha=gd.sha(path)))
    assert gd.sha(path)==gd.read(out/"ili.source.json")["sha"]
    records=gd.read(RAW/"ili.json")["epidata"]+gd.read(path)["epidata"]
    records=pd.DataFrame(records).dropna(subset=["release_date","wili"])
    records["release"]=pd.to_datetime(records.release_date)
    return records.sort_values(["epiweek","release"]).drop_duplicates("epiweek",keep="first")


def sources(out,ds):
    start=monotonic()
    rows=records(ds)
    days=[pd.Timestamp(r["date"]) for r in rows]
    if ds in STATIONS:
        # Reuse verified monthly files from prior runs when the request dates match.
        from eventllm_sources import fetch
        def read_month(target,station,begin,end):
            name=f"{station}_{begin.date()}_{end.date()}.csv.json"
            if (OLD/"mos"/name).exists():
                return fetch(OLD,station,begin,end)
            return fetch(target,station,begin,end)
        with patch("eventllm_sources.fetch",read_month):
            weather=mos(out,ds,days)
    elif ds.startswith("finance"):
        vix=pd.concat([pd.read_csv(RAW/f,parse_dates=["DATE"]).set_index("DATE").CLOSE
                       for f in ["VIX9D.csv","VIX3M.csv"]],axis=1).dropna().sort_index()
        vix=vix[vix.min(axis=1)>0]
        with (gd.ROOT/"dataset/finance/time_series.pkl").open("rb") as f:
            market=pickle.load(f)[:,0]
    else:
        ili=get_ili(out)
    for row,day in zip(rows,days):
        origin=day
        item=None
        if ds in STATIONS:
            item=weather.get(day)
        elif ds.startswith("finance"):
            assert market[row["ready"]]==day
            origin=pd.Timestamp(market[row["end"]])
            i=vix.index.searchsorted(origin)-1
            if i>=1 and (origin-vix.index[i]).days<=7:
                sh,lo=vix.iloc[i].to_numpy()
                delta=sh-vix.iloc[i-1,0]
                item=dict(asof=str(vix.index[i]),text=(
                    f"Earlier US implied volatility close: VIX9D {sh:.2f}, VIX3M {lo:.2f}, "
                    f"9-day minus 3-month {sh-lo:+.2f}, one-day VIX9D change {delta:+.2f}. "
                    "This measures expected volatility, not price direction."))
        else:
            g=ili[ili.release<day].tail(4)
            if len(g)==4 and (day-g.release.max()).days<=21:
                assert (g.lag==1).all()
                item=dict(asof=str(g.release.max()),weeks=g.epiweek.tolist(),text=(
                    "Latest four released US weighted outpatient influenza-like illness visit "
                    "percentages, oldest first: "+", ".join(f"{v:.2f}%" for v in g.wili)+
                    ". A surveillance proxy, not a lab positivity or mortality measurement."))
        if item:
            assert pd.Timestamp(item["asof"])<origin<=day
        row.update(origin=str(origin),evidence=item)
    metadata(out/"inputs"/(ds+".json"),dict(rows=rows,seconds=monotonic()-start))
    print(ds,len(rows),sum(bool(r["evidence"]) for r in rows),flush=True)


def generate(out,ds,api):
    start=monotonic()
    rows=gd.read(out/"inputs"/(ds+".json"))["rows"]
    missing=[r for r in rows if not r["history"]]
    if missing:
        for r,a in zip(missing,api.many(ds+"_calendar",[r.pop("repair") for r in missing],LIMIT)):
            assert a["finish"]=="stop"
            r.update(history=a["text"],repair_key=a["key"])
    jobs=[]
    for r in rows:
        evidence=r["evidence"]
        event=evidence["text"] if evidence else "No eligible external release. State that it is missing."
        detail=DETAIL[ds.split("_")[0]] if evidence else "Do not infer any external values."
        jobs.append(INTRO+detail+"\nHistory: "+r["history"]+"\nExternal evidence: "+event)
        r["direct"]=r["history"]+("\n"+event if evidence else "")
    answers=api.many(ds,jobs,LIMIT)
    for r,a in zip(rows,answers):
        assert a["finish"]=="stop" and a["text"] and a["model"]=="deepseek-v4-1-flash-261017"
        r.update(summary=a["text"],key=a["key"])
    meta=dict(seconds=monotonic()-start,model=MODEL,options=OPTIONS,limit=LIMIT,workers=api.workers,
              inputs=gd.sha(out/"inputs"/(ds+".json")),repairs=len(missing),rows=rows)
    metadata(out/"texts"/(ds+".json"),meta)
    if ds=="finance_sp500":
        twin="finance_nikkei"
        other=gd.read(out/"inputs"/(twin+".json"))["rows"]
        for r,t in zip(rows,other,strict=True):
            assert all(r[k]==t[k] for k in ("history","evidence","date","start","ready"))
            t.update({k:r[k] for k in ("summary","key","direct")})
        metadata(out/"texts"/(twin+".json"),dict(meta,rows=other,shared=ds,
                 inputs=gd.sha(out/"inputs"/(twin+".json"))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=("sources","generate"),required=True)
    p.add_argument("--datasets",nargs="+",choices=gd.DS)
    p.add_argument("--env",type=Path,default=gd.ROOT/".env")
    p.add_argument("--workers",type=int,default=12,choices=range(1,25))
    a=p.parse_args()
    np.random.seed(2026)
    for folder in ("inputs","texts"):
        (a.out/folder).mkdir(exist_ok=True,parents=True)
    if a.stage=="generate":
        api=Reader(a.out/"summaries",a.workers,a.env)
    for ds in a.datasets or (*ORDER[:1],"finance_nikkei",*ORDER[1:]):
        if a.stage=="sources":
            if not (a.out/"inputs"/(ds+".json")).exists():
                sources(a.out,ds)
        elif ds!="finance_nikkei" and not (a.out/"texts"/(ds+".json")).exists():
            generate(a.out,ds,api)


if __name__=="__main__":
    main()

