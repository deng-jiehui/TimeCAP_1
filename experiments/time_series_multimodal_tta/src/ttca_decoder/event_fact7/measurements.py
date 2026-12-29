"""Event transformations for timestamped public observations. No train or evaluation labels."""
from fact_base import *
from bisect import bisect_right
from newsroom import INCIDENT
from extra_feeds import AIR,HISTORICAL
from editions import weekly
from releases import mortality,PERCENT
import csv

SURFACE="Hourly precipitation transition"
MARGIN="Weekly epidemic margin"
STATIONS=HISTORICAL/"inputs/air"
INDICATORS=(SURFACE,MARGIN)
SIGNS=["reporting sites","starting","stopping","wet before","wet now","mean site precipitation inches now"]


def rain(value):
    if value=="T":return (1,None)
    try:x=float(value)
    except ValueError:return None
    if not np.isfinite(x) or x<0:return None
    return (int(x>0.),x)


def reports(port,latest):
    path=STATIONS/(port+"_surface.csv.gz")
    tag=read(STATIONS/(port+"_surface.json"))
    assert sha(path)==tag["sha256"]
    known={}
    prior=0
    with gzip.open(path,"rt") as f:
        for row in csv.DictReader(f):
            when=dated(row["valid"])
            if when>latest:break
            assert when>=prior and row["station"]==port[1:]
            prior=when
            report=rain(row["p01i"])
            if report is None:continue
            value=(report,row["p01i"],row["wxcodes"])
            if when in known and known[when]!=value:known[when]=None
            else:known[when]=value
    return [(k,*v) for k,v in known.items() if v is not None],tag["url"]


def transition(series,cut):
    # This is a recent observation, never a forecast valid beyond the cutoff.
    right=bisect_right(series,cut-1800,key=lambda r:r[0])
    if right<2:return
    x,y=series[right-2:right]
    if cut-y[0]>2*CLOCK or not 45*60<=y[0]-x[0]<=75*60:return
    return x,y


def summary(t,z,audit):
    readings={port:reports(port,max(z["times"])) for port in AIR[t]}
    for i,cut in enumerate(z["times"]):
        sources,updates,details,links=[],[],[],[]
        for port,(seq,url) in readings.items():
            v=transition(seq,cut)
            if not v:continue
            a,b=v
            updates.append((a[1][0],b[1][0],b[1][1]))
            sources.append(b[0])
            links.append(url)
            details.append(port+" "+", ".join(stamp(tm)+" one-hour precipitation "+x+" inches; condition "+w
                                              for tm,_,x,w in v))
        if not updates:continue
        start=sum(a<b for a,b,_ in updates)
        stop=sum(a>b for a,b,_ in updates)
        if not start+stop:continue
        before=sum(a for a,b,_ in updates)
        now=sum(b for a,b,_ in updates)
        numeric=[v for _,_,v in updates if v is not None]
        totals=[len(updates),start,stop,before,now,np.mean(numeric) if len(numeric)==len(updates) else np.nan]
        title=PLACES[t]+" airport stations observed precipitation onset or cessation during latest reported hour"
        short=(title+". "+readouts(SIGNS,totals)+". T is trace, M is unavailable. Local observation only. ")
        body=short+"\n"+"\n".join(details)
        audit[t+"_station_transition"]+=1
        yield i,card(SURFACE,"observation_change",max(sources)+1800,links[0],title,body,body,
                     totals,scope=PLACES[t],evidence=tuple(links))


def alert_margin(day,source):
    value=mortality(source,day)
    if not value:return
    reference,num=value
    text=re.sub(r"\s+","",source["body"].lower())
    matches=[]
    for m in PERCENT.finditer(text):
        if "nchs" not in text[max(m.start()-180,0):m.start()]:continue
        a=re.match(r"thispercentage(?:is|was)(below|above|at)theepidemicthresholdof(\d+(?:\.\d+)?)%forweek(\d+)",
                   text[m.end():m.end()+160])
        w=re.search(r"\(week(\d+)\)",m.group())
        if not a or not w or int(w[1])!=int(a[3]):continue
        limit=float(a[2])
        if not 0<limit<100 or (a[1]=="below" and num>limit) or (a[1]=="above" and num<limit):continue
        matches.append((reference,num,limit))
    if len(set(matches))==1:return matches[0]


@lru_cache(maxsize=1)
def weekly_info():
    # Keep all individually verified releases even when two editions arrive between consecutive decisions.
    clips,papers=[],[]
    limit=max(view(t)["times"][-1] for t in TASKS if t.startswith("health"))
    for day,ts,url,raw,key in sorted(weekly()):
        if ts>limit:continue
        m=alert_margin(day,dict(body=raw))
        if m:
            ref,value,threshold=m
            clips.append((ref,ts,url,np.array([value,threshold,value-threshold]),raw,key))
        match=re.search(r"novel influenza a virus(?: infections?)?\s*:\s*(?!no (?:new|human|additional))"
                        r"[^.]{0,150}?(?:human infection|variant virus infection)",raw,re.I)
        if match:
            title="US CDC new human infection with a novel influenza virus reported for week ending "+day
            papers.append(card(INCIDENT,"news",ts,url,title,raw,raw[match.start():match.start()+1050],evidence=(key,day)))
    counts=[]
    for ref,ts,url,values_,text,sig in clips:
        prev=[old for old in clips if dated(old[0])+7*DAY==dated(ref) and old[1]<ts]
        if not prev:continue
        old=max(prev,key=lambda row:row[1])
        if values_[-1]==old[3][-1]:continue
        headline="US weekly pneumonia and influenza mortality gap to surveillance threshold changed"
        display=(headline+" from "+old[0]+" to "+ref+". "+
            readouts(["reported share percent","epidemic threshold percent","margin percentage points"],values_,old[3])+
            ". The surveillance threshold is not the forecast question's threshold.")
        counts.append(card(MARGIN,"surveillance_change",ts,url,headline,old[4]+"\n"+text,display,values_,values_-old[3],
                           evidence=(old[2],url,old[5],sig)))
    return sorted(counts,key=lambda d:d["ts"]),papers,len(clips)


def surveillance(t,z,audit):
    seq,notices,n=weekly_info()
    if "pairs" not in audit:audit.update({"reported_margins":n,"pairs":len(seq),"notices":len(notices)})
    for i,cut in enumerate(z["times"]):
        j=bisect_right(seq,cut,key=lambda v:v["ts"])
        if j and 0<=cut-seq[j-1]["ts"]<14*DAY:yield i,seq[j-1]
        for d in notices:
            if 0<=cut-d["ts"]<14*DAY:yield i,d
