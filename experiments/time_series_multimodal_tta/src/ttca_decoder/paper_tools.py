"""Agent tools for discovery of public as-of weather, market and surveillance records."""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from time import monotonic
from urllib.parse import quote
from zoneinfo import ZoneInfo
import re
import shutil
import numpy as np
import pandas as pd

import case_taf
from ground_reader import sha
from paper_tools_cache import ROOT, RUNS, get, mos_year, read

def _spec(name,description,args,required):
    dates={k:dict(type="string",description="Inclusive YYYY-MM-DD") for k in ("start","end")}
    return dict(type="function",function=dict(name=name,description=description,
          parameters=dict(type="object",properties={**dates,**args},
                          required=["start","end",*required],additionalProperties=False)))

STATION=dict(type="string",description="Four-character US airport ICAO identifier")
TOOLS=[
    _spec("mos","Iowa Environmental Mesonet GFS MOS. For each target UTC day, four six-hour precipitation "
          "probabilities p1..p4 (percent) and amount categories q1..q4 (0-6), from previous UTC day. "
          "The cycle time is model initialization, not a verified delivery time.",
          dict(station=STATION,cycle=dict(type="integer",enum=[0,6,12,18],default=12)),["station"]),
    _spec("taf","Iowa Environmental Mesonet terminal weather bulletins. Latest airport forecast issued at "
          "least ten minutes before each requested UTC target day. Includes flags, duration and revision.",
          dict(station=STATION),["station"]),
    _spec("market","Yahoo historical daily open and unadjusted close. Request a single instrument. "
          "Use only after market close on the local session date; no future session.",
          dict(ticker=dict(type="string",description="Yahoo ticker, e.g. a US-listed ETF or an index")),["ticker"]),
    _spec("ili","Delphi FluView regional outpatient influenza-like illness issued surveillance. Request "
          "a publication date range. Join release dates strictly before the forecast origin.",
          dict(region=dict(type="string",default="nat"),lag=dict(type="integer",minimum=1,maximum=8,default=1)),[])
]
_TAF_CACHE=RUNS/"timecap_cases_d16_k32_lr-2e3_s2022-26"/"taf"/"raw"


def _station(s):
    if not isinstance(s,str) or not re.fullmatch(r"K[A-Z0-9]{3}",s.upper()):
        raise ValueError("Expected a US airport ICAO code")
    return s.upper()


def _calendar(start,end):
    a,b=[date.fromisoformat(s) for s in (start,end)]
    if not date(2000,1,1)<=a<=b<=datetime.now(timezone.utc).date() or (b-a).days>3653:
        raise ValueError("Expected historical dates in chronological order with at most ten years")
    return a,b


def _mos(root,offline,a,b,station,cycle=12):
    station=_station(station)
    if type(cycle)!=int or cycle not in (0,6,12,18):
        raise ValueError("Expected previous day's UTC cycle (0,6,12,18)")
    days=pd.date_range(a,b)
    times=days-pd.Timedelta(hours=24-cycle)
    tables=[]
    records=[]
    for year in sorted(set(times.year)):
        p,r=mos_year(root,station,int(year),offline)
        frame=pd.read_csv(p,usecols=["runtime","ftime","model","station","p06","q06"],
                          parse_dates=["runtime","ftime"])
        if set(frame.station)!={station} or set(frame.model)!={"GFS"}:
            raise ValueError("Unexpected airport station or model")
        tables.append(frame[(frame.runtime.dt.year==year)&frame.runtime.isin(times)])
        records.append(r)
    frame=pd.concat(tables).drop_duplicates().set_index(["runtime","ftime"])
    if not frame.index.is_unique:
        raise ValueError("Conflicting MOS rows at the same run and valid time")
    targets=(days.values[:,None]+np.arange(6,25,6,dtype="timedelta64[h]")).ravel()
    ix=pd.MultiIndex.from_arrays([times.repeat(4),targets])
    values=frame.reindex(ix)[["p06","q06"]].to_numpy(float).reshape(len(days),4,2)
    ok=((values>=0)&(values<=[100,6])).all((1,2))
    values[~ok]=np.nan
    data=dict(date=days.strftime("%Y-%m-%d"),issued=np.where(ok,times.strftime("%Y-%m-%dT%H:%M"),""),valid=ok)
    for k,name in enumerate(("p","q")):
        for j in range(4):
            data[name+str(j+1)]=values[:,j,k]
    return pd.DataFrame(data),dict(clock="UTC model cycle",station=station,cycle=cycle,sources=records)


def _taf_files(root,offline,station,a,b):
    days=(a-timedelta(days=1),b)
    # Use the earlier public archive for exactly matching request windows.
    cuts=sorted({date.fromisoformat(x) for x in case_taf.RANGES}|{date(2018,1,1)}|
                {date(y,1,1) for y in range(days[0].year,days[1].year+2) if y<=2012 or y>=2018})
    for left,right in zip(cuts,cuts[1:]):
        if left>=days[1] or right<=days[0]:
            continue
        name=f"{station}_{left}_{right}.csv.gz"
        folder=root/"taf"/"raw"
        folder.mkdir(exist_ok=True,parents=True)
        old=_TAF_CACHE/name
        if not (folder/name).with_suffix(".json").exists() and old.exists() and old.with_suffix(".json").exists():
            if read(old.with_suffix(".json"))["sha256"]!=sha(old):
                raise ValueError("Invalid historical TAF receipt")
            for obj in [old,old.with_suffix(".json")]:
                if not (folder/obj.name).exists():
                    shutil.copyfile(obj,folder/obj.name)
        path=case_taf.fetch(root/"taf",station,left.isoformat(),right.isoformat(),offline=offline)
        yield path


def _taf(root,offline,a,b,station):
    station=_station(station)
    files=list(_taf_files(root,offline,station,a,b))
    index,sections,amended,audit=case_taf.products(files,station)
    if not index:
        raise ValueError("No archived terminal forecasts")
    records=[dict(read(p.with_suffix(".json")),file=p.name) for p in files]
    idx=tuple(zip(*index))
    rows=[]
    for t in pd.date_range(a,b).to_pydatetime():
        x,valid,r=case_taf.features(idx,sections,amended,t)
        rows.append(dict(date=t.date().isoformat(),issued=r["issued"] if valid else "",valid=valid,
                         product=r["product"] if valid else "",previous_issued=r["previous_issued"],
                         **dict(zip(case_taf.NAMES,x))))
    return pd.DataFrame(rows),dict(clock="UTC, 10-minute margin",station=station,sources=records,
                                  audit=audit,parser_sha256=sha(Path(case_taf.__file__)))


def _market(root,offline,a,b,ticker):
    if not isinstance(ticker,str) or not re.fullmatch(r"[A-Za-z0-9^.=-]{1,18}",ticker):
        raise ValueError("Invalid ticker")
    ticker=ticker.upper()
    seconds=lambda d:int(datetime.combine(d,datetime.min.time(),tzinfo=timezone.utc).timestamp())
    # Pad the download to cover midnight boundaries, then use exchange-local dates.
    params=dict(period1=seconds(a-timedelta(days=1)),period2=seconds(b+timedelta(days=2)),interval="1d")
    url="https://query1.finance.yahoo.com/v8/finance/chart/"+quote(ticker,safe="")
    path,record=get(root/"market",url,params,"json",offline)
    response=read(path)["chart"]["result"][0]
    info=response["meta"]
    if ticker!=info["symbol"].upper():
        raise ValueError("Exchange returned a different instrument")
    tz=info["exchangeTimezoneName"]
    zone=ZoneInfo(tz)
    close="23:59"
    if tz=="America/New_York" and info["instrumentType"] in ("EQUITY","ETF"):
        close="16:00"
    elif tz=="America/New_York" and info["instrumentType"]=="INDEX":
        close="16:15"
    elif tz=="Asia/Tokyo":
        close="15:30"
    q=response["indicators"]["quote"][0]
    rows=[]
    for stamp,opening,value in zip(response["timestamp"],q["open"],q["close"],strict=True):
        day=datetime.fromtimestamp(stamp,zone).date()
        if a<=day<=b:
            valid=bool(value is not None and np.isfinite(value) and value>0)
            rows.append(dict(date=day.isoformat(),issued=day.isoformat()+"T"+close if valid else "",
                             valid=valid,open=opening,close=value))
    frame=pd.DataFrame(rows)
    if frame.empty or frame.date.duplicated().any() or not frame.date.is_monotonic_increasing:
        raise ValueError("Missing or ambiguous trading days")
    return frame,dict(clock=tz,exchange=info["exchangeName"],ticker=ticker,currency=info.get("currency"),
                      instrument=info["instrumentType"],sources=[record])


def _ili(root,offline,a,b,region="nat",lag=1):
    if not isinstance(region,str) or not re.fullmatch(r"[a-zA-Z0-9]{1,20}",region):
        raise ValueError("Invalid Delphi region")
    if type(lag)!=int or not 1<=lag<=8:
        raise ValueError("Invalid release lag")
    params=dict(regions=region.lower(),epiweeks=f"{a.year-1}01-{b.year}53",lag=lag)
    endpoint="https://api.delphi.cmu.edu/epidata/fluview/"
    path,record=get(root/"ili",endpoint,params,"json",offline)
    frame=pd.DataFrame(read(path)["epidata"]).dropna(subset=["release_date"])
    if not (frame.lag==lag).all() or not (frame.region==region.lower()).all():
        raise ValueError("Unexpected Delphi region or lag")
    frame=frame[frame.release_date.between(a.isoformat(),b.isoformat())].sort_values(["release_date","epiweek"])
    if frame.empty:
        raise ValueError("No release in the requested interval")
    frame=frame.assign(issued=frame.release_date,date=frame.release_date,valid=frame.wili.notna())
    return frame.reset_index(drop=True),dict(clock="US release date, use only strictly earlier releases",
                                             region=region,lag=lag,sources=[record])


def fetch(name,params,root=ROOT,offline=False):
    t=monotonic()
    params=dict(params)
    a,b=_calendar(params.pop("start"),params.pop("end"))
    source={"mos":_mos,"taf":_taf,"market":_market,"ili":_ili}[name]
    frame,record=source(Path(root),offline,a,b,**params)
    record.update(tool=name,start=str(a),end=str(b),rows=len(frame),valid=int(frame.valid.sum()),
                  params=params,seconds=monotonic()-t,code=sha(Path(__file__)),
                  cache_code=sha(Path(__file__).with_name("paper_tools_cache.py")))
    return frame,record
