"""Changes requested by development queries, based only on already observable public data."""
from records import *
from public_air import AIR
from case_taf import quarter,FIELDS
from collections import Counter
from bisect import bisect_right
from datetime import timedelta
from build_bank import candidates
from tape import series
import pandas as pd,csv,gzip

HISTORICAL=ROOT/"timecap_asof7_delta_k32_h64_c0.1_reg16_s2022-26"
BLS="https://www.bls.gov/news.release/archives/empsit_{}2019.htm"
# Numeric, as first released in each bulletin. Units are thousands, percent, thousands.
# The last column is the published *combined* revision to the preceding two monthly changes.
JOBS=(("0201",304,4.0,-70),("0308",20,3.8,12),("0405",196,3.8,14),("0503",263,3.6,16),
      ("0607",75,3.6,-75),("0705",224,3.7,-11),("0802",164,3.7,-41),("0906",130,3.7,-20))


def macro(z):
    for code,number,rate,revision in JOBS:
        dt=f"2019-{code[:2]}-{code[2:]}"
        # Conservatively wait through the entire US release date.
        ts=dated(dt)+36*CLOCK
        for i,cut in enumerate(z["times"]):
            if not 0<cut-ts<=7*DAY:continue
            title="US employment news: jobs and prior payroll revisions, "+dt
            body=(f"{title}. Bureau of Labor Statistics release data. New nonfarm jobs: {number:+d} thousand. "
                  f"Unemployment rate: {rate:.1f}%. Combined revision to the two preceding payroll changes: "
                  f"{revision:+d} thousand.")
            yield i,card("Nonfarm payroll release","macro_revision",ts,BLS.format(code),title,body,body,
                         [number,rate,revision],[revision],evidence=["transcribed official numeric fields",code])


@lru_cache(maxsize=1)
def tape():
    log={}
    frames={}
    last=pd.Timestamp("2019-09-16 23:59:00")
    for name in ("SPXUSD","JPXJPY","USDJPY"):
        frames[name]=series(HISTORICAL,name,last,log)
    return frames,log


def reversal(z):
    data,log=tape()
    instruments=("S&P 500 proxy","Nikkei proxy","USD JPY")
    for i,ts in enumerate(z["times"]):
        if not ts:continue
        last=pd.Timestamp(int(ts)-300,unit="s")
        grid=last-pd.to_timedelta(np.arange(720,-1,-15),unit="m")
        instruments_data=[]
        changes=[]
        messages=[]
        for index,(code,x) in enumerate(data.items()):
            pos=x.index.searchsorted(grid,side="right")-1
            ok=(pos>=0)&(grid-x.index[pos]<=pd.Timedelta("15min"))
            px=np.where(ok,x.values[pos],np.nan)
            assert (x.index[pos[ok]]<=last).all()
            v=100*np.log(px/px[0])
            if np.isfinite(v[[0,24,-1]]).all():
                early,late=v[24],v[-1]-v[24]
                diff=np.diff(v)
                opposite=float(early*late<0)
                turns=np.nansum(diff[:-1]*diff[1:]<0)
                a=[v[-1],np.nanmin(v),np.nanmax(v),early,late,opposite,turns]
                b=[late-early,v[-1]-np.nanmin(v),v[-1]-np.nanmax(v)]
                if opposite:
                    messages.append(f"{instruments[index]} signed 6h log moves {early:+.3f}% then {late:+.3f}%")
            else:a,b=[np.nan]*7,[np.nan]*3
            instruments_data.extend(a)
            changes.extend(b)
        if not messages:continue
        title="Intraday reversal in market quotes before the US close"
        body=title+" at "+stamp(int(ts)-300)+". "+"; ".join(messages)+"."
        urls=[log[k+"_2019"]["url"] for k in data]
        raw=body+" UTC. Last 12h by instrument (net, low, high, first and second half, reversal flag, turn count): "
        raw+=json.dumps(values(instruments_data))
        yield i,card("Intraday reversal","price_reversal",ts,urls[0],title,raw,body,
                      instruments_data,changes,evidence=urls)


def surveillance(t,z):
    archive=candidates(t)
    for i,docs in enumerate(archive):
        row=next((d for d in docs if d["source"]=="FluView"),None)
        if not row or row["change"][2] is None:continue
        change=np.array(row["change"],float)
        now=np.array(row["level"],float)
        if change[2]==0 or len(row["evidence"])<2:continue
        prev=next((d for ds in reversed(archive[:i]) for d in ds
                   if d["source"]=="FluView" and d["evidence"][0]==row["evidence"][1]),None)
        if not prev or prev["ts"]>=row["ts"]:continue
        np.testing.assert_allclose(now-np.array(prev["level"],float),change,equal_nan=True)
        title="US weekly CDC influenza specimen positivity and volume change"
        desc=title+". "+readouts(("tested","positive","positive pct","share A pct","share B pct"),now,now-change)
        yield i,card("Reported change","surveillance_change",row["ts"],row["url"],title,
               prev["body"]+"\n"+row["body"],desc,now,change,evidence=[prev["url"],row["url"]])


def parse_airport(port,upper):
    base=HISTORICAL/"inputs/air"
    p=base/(port+"_text.csv.gz")
    if not p.exists():return []
    note=read(base/(port+"_text.json"))
    assert sha(p)==note["sha256"]
    issues={}
    groups=defaultdict(set)
    flags={}
    with gzip.open(p,"rt") as f:
        for r in csv.DictReader(f):
            assert r["station"]==port
            key=r["product_id"]
            try:
                when=max(datetime.strptime(key[:12],"%Y%m%d%H%M"),datetime.fromisoformat(r["valid"]))
                dt=int(when.replace(tzinfo=timezone.utc).timestamp())
            except ValueError:continue
            if dt>upper:continue
            issues[key]=max(dt,issues.get(key,0))
            flags[key]=flags.get(key,False) or r["is_amendment"]=="True"
            typ=r["ftype"]
            if typ not in ("Forecast","Temporary","Probability 30","Probability 40"):continue
            try:
                a=datetime.fromisoformat(r["fx_valid"])
                b=datetime.fromisoformat(r["fx_valid_end"]) if r["fx_valid_end"] else a
            except ValueError:continue
            groups[key].add((a,b,typ,r["raw"]))
    same=Counter(issues.values())
    return sorted((ts,flags[k],groups[k],note["url"]+"#"+k) for k,ts in issues.items() if same[ts]==1)


def amended(t,z):
    airports={port:parse_airport(port,int(z["times"][-1])) for port in AIR[t]}
    for i,cut in enumerate(z["times"]):
        now=datetime.fromtimestamp(int(cut),timezone.utc).replace(tzinfo=None)
        selected=[]
        for port,products in airports.items():
            j=bisect_right(products,cut-1200,key=lambda x:x[0])-1
            if j<1:continue
            ts,amd,rows,link=products[j]
            previous,_,prev,before=products[j-1]
            if not amd or ts<=cut-12*CLOCK or previous<=cut-DAY:continue
            a,b=quarter(rows,now),quarter(prev,now)
            visible=(a[:,-1]>0)&(b[:,-1]>0)
            if not visible.any() or np.array_equal(a[visible],b[visible]):continue
            body=[]
            for ix,msg in ((previous,prev),(ts,rows)):
                body.append(port+" "+stamp(ix)+"\n"+"\n".join(f"{l} {typ} {raw}" for l,r,typ,raw in sorted(msg)))
            selected.append((ts,port,link,before,a[visible],b[visible],"\n".join(body)))
        if not selected:continue
        selected.sort()
        new=np.vstack([x[4] for x in selected])
        old=np.vstack([x[5] for x in selected])
        changed=new-old
        title=f"{PLACES[t]} aviation forecast amendment: "+", ".join(x[1] for x in selected)
        brief=title+". Matched 6h segments, fraction mentioning "+readouts(FIELDS,new.mean(0),old.mean(0))
        yield i,card("Aviation amendment","amendment",selected[-1][0]+1200,selected[-1][2],title,
             "\n".join(x[-1] for x in selected),brief,new.mean(0),changed.mean(0),
             begin=cut,until=z["end"][i],scope=PLACES[t],evidence=[v for x in selected for v in x[2:4]])


def additions(t,z):
    if t in AIR:yield from amended(t,z)
    elif t.startswith("finance"):
        yield from macro(z)
        yield from reversal(z)
    elif t.startswith("health"):yield from surveillance(t,z)
