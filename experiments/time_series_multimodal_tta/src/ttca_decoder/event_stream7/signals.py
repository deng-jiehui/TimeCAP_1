"""Fixed-scope public releases. Identify the nature of an update separately from its value."""
from records import *
from registry import align,library,path
from download import CODES,payload,path as extra
from bs4 import BeautifulSoup
from io import BytesIO
import warnings,pandas as pd

# Data dictionary, never a list of actions or prediction rules.
SENSORS={
    "Surface station observations":("rain or drizzle","rain amount log","dew spread","temperature F","pressure",
              "visibility","low clouds","snow","wind","wind N","wind E"),
    "Aviation forecast bulletin":("rain","moderate rain","showers","thunder","vicinity","temporary rain",
              "rain probability flag","low ceiling","coverage"),
    "District forecast clauses":("precipitation chance pct","wet","snow"),
    "GFS 18Z station outlook":("precipitation chance","amount category","liquid rain probability","temperature F",
         "dew spread","ceiling","visibility","thunder","wind","north wind","east wind","12h chance","snow","ice",
         "cloud cover","low visibility")}
MARKET={
    "USD JPY intraday quotes":("yen return from Tokyo","return from NY open","last hour","realized volatility",
                               "intraday range","age hours","range position"),
    "ETF volume and trading ranges":tuple(f"{code} {axis}" for axis in ("range","log volume ratio","close position")
                for code in ("EWJ","DXJ","FXY","HEWJ","QQQ","RSP","HYG","IWM","XLK")),
    "US breadth and sector moves":tuple(f"{code} {axis}" for axis in ("spread","intraday")
                for code in ("QQQ","RSP","HYG","IWM","XLK"))+("breadth","breadth intraday"),
}
CLINIC={"Patient age distribution":tuple(f"age group {j} {axis}" for axis in ("share","three week change")
                                               for j in (0,1,3,4,5))}
LABELS={"VIX9D":"short term US equity","VIX3M":"three month US equity","GVZ":"gold",
        "OVX":"oil","VXEWZ":"Brazil","VXFXI":"China"}


def previous_peak(x,i,length):
    # Descriptive print: new high / low over one reporting cycle. No magnitude cut is fitted.
    if i<length:return []
    past=x[i-length:i]
    good=np.isfinite(past).all(0)&np.isfinite(x[i])
    return np.flatnonzero(((x[i]>past.max(0))|(x[i]<past.min(0)))&good).tolist()


def streams(t,z):
    feeds,_,days=library(False)
    place=PLACES[t]
    data={}
    is_exchange=t.startswith("finance")
    source=SENSORS if place else MARKET if is_exchange else CLINIC
    narrow=set(source)
    if place:narrow.add("Previous GFS 12Z outlook")
    for feed in feeds:
        name=feed.name.removeprefix(place+" ")
        if name in narrow and (not place or feed.name.startswith(place+" ")):
            data[name]=align(feed,z["times"],days[t][:len(z["times"])])
    assert data.keys()==narrow
    for name,col in source.items():
        v,ts=data[name]
        tag=(place+" "+name).strip()
        revising=name.startswith("GFS ")
        assert revising or tag not in z["fields"]
        labels=tuple(f"{agg} {s}" for agg in ("mean","max","min") for s in col) if place else col
        assert len(labels)==v.shape[1]
        for i,x in enumerate(v):
            if ts[i]<=0 or not np.isfinite(x).any() or ts[i]!=z["times"][i]:continue
            if revising:
                old,old_ts=data["Previous GFS 12Z outlook"]
                if old_ts[i]!=ts[i] or not np.isfinite(old[i]).any():continue
                before=old[i]
                moved=(np.abs(x-before)>1.e-8)&np.isfinite(before)&np.isfinite(x)
                if not moved[[0,1,2,7,11,12,13,16,17,18,23,27,28,29]].any():continue
                title=tag+" rain probability and precipitation revision since 12Z for the same valid day"
                kind="revision"
            else:
                before=v[i-1] if i and 0<ts[i-1]<ts[i] else np.full_like(x,np.nan)
                period=7 if place else 5 if is_exchange else 4
                peaks=previous_peak(v,i,period)
                # Additional scheduled context is kept as an explicit control even when a value changes.
                kind="scheduled"
                title=tag+" new report"
                if not place and peaks:
                    kind="market_change" if is_exchange else "surveillance_change"
                    title=tag+" new high or low over prior "+str(period)+" releases on "+", ".join(labels[j] for j in peaks[:4])
            desc=readouts(labels,x,before,3)
            body=title+". "+("Previous cycle to current cycle. " if revising else
                  "Prior report to current report. ")+desc+". Available by "+stamp(ts[i])+"."
            uri=str(path(t,False))+"#"+str(i)+"/"+name
            # The current GFS level is in the fixed background. Only its revision is novel.
            yield i,card(name,kind,ts[i],uri,title,body,body,x,x-before,scope=place,
                    begin=z["times"][i] if revising else None,until=z["end"][i] if revising else None)


@lru_cache(maxsize=1)
def prints():
    series={}
    for key in LABELS:
        if not extra(key).is_file():continue
        raw,note=payload(key)
        f=pd.read_csv(BytesIO(raw))
        dates=pd.to_datetime(f["DATE"],format="%m/%d/%Y")
        assert dates.is_monotonic_increasing and dates.is_unique
        vals=pd.to_numeric(f["CLOSE" if "CLOSE" in f else key],errors="coerce")
        series[key]=(pd.Series(vals.values,index=dates),note["url"])
    frame=pd.DataFrame({k:q[0] for k,q in series.items()}).dropna()
    frame=frame[(frame>0.).all(axis=1)&(frame.index<"2019-09-17")]
    return frame,tuple(r[1] for r in series.values())


def derivatives(z):
    f,urls=prints()
    a=f.to_numpy()
    keys=[c+" "+LABELS[c] for c in f.columns]
    for i,cut in enumerate(z["times"]):
        if cut<=0:continue
        # No same-day closing print; allow an additional full UTC night for dissemination.
        day=pd.Timestamp(int(cut),unit="s").normalize()
        j=f.index.searchsorted(day)-1
        if j<6 or not 0<(day-f.index[j]).days<=7:continue
        ts=f.index[j].value//10**9+36*CLOCK
        if ts>=cut:continue
        now,prior=a[j],a[j-1]
        changes=100*np.log(now/prior)
        high=previous_peak(a,j,5)
        kind="market_change" if high else "scheduled"
        title="Cboe implied volatility across equities and commodities"
        if high:title+="; five-session high or low for "+", ".join(keys[k] for k in high)
        body=f"{title}. Closing date {f.index[j].date()}. "+readouts(keys,now,prior)
        yield i,card("Implied volatility",kind,ts,urls[0],title,body,body,np.log(now),changes,evidence=urls)


@lru_cache(maxsize=1)
def calendar():
    raw,note=payload("fed_meetings")
    node=BeautifulSoup(raw,"lxml").select_one("#article")
    text=surface(node.get_text(" "))
    assert "May 25, 2018" in text and "tentative meeting schedule for 2019" in text
    for date in ("January 29-30","March 19-20","April 30-May 1","June 18-19","July 30-31","September 17-18"):
        assert date in text
    dates=["01-29","03-19","04-30","06-18","07-30","09-17"]
    return [(dated("2019-"+day)+12*CLOCK,text,note["url"]) for day in dates]


def meetings(z):
    for i,(cut,end) in enumerate(zip(z["times"],z["end"],strict=True)):
        if cut<=0:continue
        for start,body,link in calendar():
            until=start+34*CLOCK
            if cut<until and start<end:
                title="US Federal Reserve FOMC monetary policy meeting scheduled during next trading window"
                day=int(cut>=start)
                yield i,card("FOMC calendar","calendar",dated("2018-05-27"),link,title,body,
                        title+". Tentative schedule announced in May 2018. No results known from this calendar.",
                        [1.,day],begin=start,until=until)


def other(t,z):
    yield from streams(t,z)
    if t.startswith("finance"):
        yield from derivatives(z)
        yield from meetings(z)
