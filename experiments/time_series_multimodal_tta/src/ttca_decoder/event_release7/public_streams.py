"""Later evaluation catalogue. Same issuance, revision and safety policies as the earlier bank."""
from announcements import *
from supplement import items,NOTES,sources,use
from io import BytesIO
from unittest.mock import patch
from registry import library
from news import Dated
from inputs import clean
from novel import external
from replay import eligible
import news,signals,extra_feeds,airwire
import pandas as pd

# BLS nonfarm payroll releases, first published October 4 and November 1, 2019.
# Units and effective time follow extra_feeds.macro. Only the following week is indexed.
EMPLOYMENT=(("1004",136,3.5,45),("1101",128,3.6,95))


@lru_cache(maxsize=1)
def positions():
    series={}
    for key in signals.LABELS:
        if not signals.extra(key).is_file():continue
        raw,note=signals.payload(key)
        f=pd.read_csv(BytesIO(raw))
        dates=pd.to_datetime(f["DATE"],format="%m/%d/%Y")
        assert dates.is_monotonic_increasing and dates.is_unique
        vals=pd.to_numeric(f["CLOSE" if "CLOSE" in f else key],errors="coerce")
        series[key]=(pd.Series(vals.values,index=dates),note["url"])
    frame=pd.DataFrame({k:v[0] for k,v in series.items()}).dropna()
    frame=frame[(frame>0.).all(axis=1)&(frame.index<"2019-12-01")]
    return frame,tuple(v[1] for v in series.values())


@lru_cache(maxsize=1)
def history():
    log={}
    last=pd.Timestamp("2019-11-29 23:59:00")
    frames={k:extra_feeds.series(extra_feeds.HISTORICAL,k,last,log) for k in ("SPXUSD","JPXJPY","USDJPY")}
    return frames,log


def market(z):
    prev=signals.calendar()
    assert "October 29-30" in prev[0][1]
    additional=(dated("2019-10-29")+12*CLOCK,prev[0][1],prev[0][2])
    with patch.multiple(signals,prints=positions,calendar=lambda:[*prev,additional]):
        yield from signals.derivatives(z)
        yield from signals.meetings(z)
    with patch.multiple(extra_feeds,tape=history,JOBS=EMPLOYMENT):
        yield from extra_feeds.reversal(z)
        yield from extra_feeds.macro(z)


def agency(z,t):
    assert set(read(NOTES/"air.json")["status"].values())=={"ok"}
    with use(),patch.object(airwire,"items",items):
        yield from airwire.air(t,z)
    yield from extra_feeds.amended(t,z)


def later_news():
    with patch.multiple(news,DOWNLOADS=NOTES,registry=sources,load=clock):
        texts,log=news.corpus()
    print(utc(),"articles",len(texts),log,flush=True)
    available=Dated(PAPER)
    for t in TASKS:
        for i,doc in news.reports(t,clock(t),texts,available):
            if eligible(doc) and external(doc,state(t)["fields"]):
                yield t,int(late(t)[i]),doc


def conditions(t):
    # Feed aligners see only original end-of-period sensor clocks, never outcomes.
    _,time,_=library(False)
    ix=late(t)
    z=dict(times=time[t][:ix[-1]+1],end=time[t][1:ix[-1]+2],fields=state(t)["fields"])
    if not PLACES[t]:
        for i,d in signals.streams(t,z):
            if i in ix and eligible(d) and external(d,z["fields"]):yield i,d
    later=clock(t)
    feeds=agency(later,t) if t in AIR else market(later) if t.startswith("finance") else ()
    for i,d in feeds:
        if eligible(d) and external(d,z["fields"]):yield int(ix[i]),d
