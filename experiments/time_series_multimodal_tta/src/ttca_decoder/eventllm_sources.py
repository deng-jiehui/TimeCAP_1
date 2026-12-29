"""Archive pre-origin GFS MOS runs and join two previously archived proxy series."""
from datetime import datetime,timezone
import argparse
import gzip
import pickle
from pathlib import Path
from time import monotonic,sleep
import numpy as np
import pandas as pd
import requests
import ground_data as gd
from ground_reader import metadata, publish

RAW=gd.AREA/"runs_timecap_ttca/timecap_all_sources_k8_alpha05_ridge1_seed2026/sources"
STATIONS={"weather_hs":"KHOU","weather_ny":"KLGA","weather_sf":"KSFO"}
URL="https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"


def fetch(out,station,begin,end):
    store=out/"mos"
    store.mkdir(exist_ok=True)
    path=store/f"{station}_{begin.date()}_{end.date()}.csv.gz"
    meta=path.with_suffix(".json")
    if not meta.exists():
        params=dict(station=station,model="GFS",year1=begin.year,month1=begin.month,day1=begin.day,hour1=12,
                    year2=end.year,month2=end.month,day2=end.day,hour2=12)
        start=monotonic()
        with requests.Session() as s:
            s.trust_env=False
            for attempt in range(5):
                try:
                    r=s.get(URL,params=params,timeout=(10,90))
                    r.raise_for_status()
                    if r.content.startswith(b"runtime,ftime,model,"):
                        break
                except requests.RequestException:
                    pass
                sleep(2**attempt)
            else:
                raise RuntimeError(path)
        archive=gzip.compress(r.content,mtime=0)
        if not path.exists():
            publish(path,lambda f:f.write(archive))
        assert path.read_bytes()==archive
        metadata(meta,dict(url=r.url,sha=gd.sha(path),seconds=monotonic()-start,
                           retrieved=datetime.now(timezone.utc).isoformat()))
        print(path.name,len(archive),flush=True)
    assert gd.sha(path)==gd.read(meta)["sha"]
    frame=pd.read_csv(path,parse_dates=["runtime","ftime"],low_memory=False)
    assert set(frame.station)=={station} and set(frame.model)=={"GFS"}
    return frame


def mos(out,ds,days):
    begin,end=min(days)-pd.Timedelta(days=1),max(days)-pd.Timedelta(days=1)
    frames=[fetch(out,STATIONS[ds],max(begin,m.start_time),min(end,m.end_time.normalize()))
            for m in pd.period_range(begin,end,freq="M")]
    f=pd.concat(frames,ignore_index=True)
    lead=(f.ftime-f.runtime).dt.total_seconds()/3600
    f=f[(f.runtime.dt.hour==12)&lead.isin([18,24,30,36])].copy()
    f["origin"]=f.runtime+pd.Timedelta(hours=12)
    f=f[["origin","runtime","ftime","p06","q06"]].drop_duplicates()
    assert not f.duplicated(["origin","ftime"]).any()
    groups={date:g.sort_values("ftime") for date,g in f.groupby("origin")}
    events={}
    for day in days:
        if day not in groups:
            continue
        g=groups[day]
        if len(g)!=4 or not (g.p06.between(0,100)&g.q06.between(0,6)).all():
            continue
        assert (g.runtime==day-pd.Timedelta(hours=12)).all()
        assert ((g.ftime-day).dt.total_seconds()/3600).tolist()==[6,12,18,24]
        p,q=g.p06.astype(int).tolist(),g.q06.astype(int).tolist()
        text=(f"Nearby airport {STATIONS[ds]} GFS MOS, 12 UTC cycle on prior day. "
              "For the coming day, successive 6-hour intervals 00-06, 06-12, 12-18, 18-24 UTC: "
              f"probability of any precipitation (%) {p}; amount categories (0-6, higher is wetter) {q}. "
              "These probabilities are not specific to rain intensity.")
        events[day]=dict(text=text,asof=str(g.runtime.iloc[0]),p=p,q=q)
    return events


def join(out,training=False):
    rows=gd.read(out/"seven.json")["rows"]
    if training:
        from unittest.mock import patch
        train=[]
        for ds in gd.DS:
            with patch.object(gd,"prefix_label",lambda ds,n:np.full(n,-1,int)):
                d=gd.load(ds)
            start=next(r["i"] for r in rows if r["ds"]==ds)
            for i in range(start):
                if d.ready[i]<d.start[start]:
                    train.append(dict(ds=ds,i=i,id=str(d.ids[i]),date=str(d.dates[i]),source=int(d.source_index[i])))
        rows=train
    provenance={}
    for f in ["VIX9D.csv","VIX3M.csv","ili.json"]:
        record=gd.read(RAW/(f+".source.json"))
        assert gd.sha(RAW/f)==record["digest"]
        provenance[f]=record
    vix=pd.concat([pd.read_csv(RAW/f,parse_dates=["DATE"]).set_index("DATE").CLOSE
                   for f in ["VIX9D.csv","VIX3M.csv"]],axis=1).dropna().sort_index()
    vix=vix[vix.min(axis=1)>0]
    ili=pd.DataFrame(gd.read(RAW/"ili.json")["epidata"]).dropna(subset=["release_date","wili"])
    ili["release"]=pd.to_datetime(ili.release_date)
    with (gd.ROOT/"dataset/finance/time_series.pkl").open("rb") as f:
        market=pickle.load(f)[:,0]
    with (gd.ROOT/"dataset/weather/dates.pkl").open("rb") as f:
        dates=pickle.load(f)
    events={}
    for ds in gd.DS:
        subset=[r for r in rows if r["ds"]==ds]
        days=[pd.Timestamp(r["date"]) for r in subset]
        if ds in STATIONS:
            forecasts=mos(out,ds,days)
        for r,day in zip(subset,days):
            item=None
            origin=day
            if ds in STATIONS:
                assert pd.Timestamp(dates[r["source"]+24])==day
                item=forecasts.get(day)
            elif ds.startswith("finance"):
                assert market[r["i"]+20]==day
                origin=pd.Timestamp(market[r["i"]+19])
                i=vix.index.searchsorted(origin)-1
                if i>=1 and (origin-vix.index[i]).days<=7:
                    sh,lo=vix.iloc[i].to_numpy()
                    delta=sh-vix.iloc[i-1,0]
                    item=dict(asof=str(vix.index[i]),text=(
                        f"Earlier US implied volatility close: VIX9D {sh:.2f}, VIX3M {lo:.2f}, "
                        f"9-day minus 3-month {sh-lo:+.2f}, one-day VIX9D change {delta:+.2f}. "
                        "This measures expected volatility, not price direction."))
            else:
                g=ili[ili.release<day].sort_values("epiweek").drop_duplicates("epiweek").tail(4)
                if len(g)==4 and (day-g.release.iloc[-1]).days<=21:
                    assert (g.lag==1).all()
                    item=dict(asof=str(g.release.max()),weeks=g.epiweek.tolist(),text=(
                        "Latest four released US weighted outpatient influenza-like illness visit "
                        "percentages, oldest first: "+", ".join(f"{v:.2f}%" for v in g.wili)+
                        ". A surveillance proxy, not a lab positivity or mortality measurement."))
            if item:
                assert pd.Timestamp(item["asof"])<origin<=day
            events[r["id"]]=dict(origin=str(origin),day=str(day),evidence=item)
        print(ds,len(subset),sum(events[r["id"]]["evidence"] is not None for r in subset),flush=True)
    assert len(rows)==len(events)
    metadata(out/("training_sources.json" if training else "sources.json"),dict(source=gd.sha(out/"seven.json"),events=events,archives=provenance,
             mos={p.name:gd.sha(p) for p in (out/"mos").glob("*.json")},code=gd.sha(Path(__file__))))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--training",action="store_true")
    args=ap.parse_args()
    join(args.out,args.training)

