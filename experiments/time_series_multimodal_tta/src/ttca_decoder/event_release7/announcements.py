"""Parse public updates into one before/after evidence contract. Never load predictive labels."""
from frame import *
from published import later_weeks
from releases import sources,mortality,assay
from extra_feeds import AIR,FIELDS,parse_airport,quarter
from bisect import bisect_right
from collections import defaultdict
from records import readouts
from functools import lru_cache

EXTENSIONS=("Reported mortality share","Clinical specimen counts","Airport forecast revision")


def changes():
    editions=weekly_reports()
    book={v["uid"]:v for v in editions.values()}
    updates=sources()
    for day,d in later_weeks().items():
        book[d["uid"]]=d
        a=assay(d)
        m=mortality(d,day)
        for field,document in ((EXTENSIONS[0],m),(EXTENSIONS[1],(day,a) if a else None)):
            if not document:continue
            date,v=document
            updates.append(dict(date=date,series=field,source=d["uid"],available=d["ts"],
                value=values(v),method="dated",url=d["url"],extra=""))
    return book,updates


@lru_cache(maxsize=1)
def revisions():
    bank,reports=changes()
    groups=defaultdict(list)
    for p in reports:groups[p["series"]].append(p)
    timeline=[]
    for name,group in groups.items():
        series=sorted(group,key=lambda x:(x["available"],x["date"]))
        for k,current in enumerate(series):
            ts=current["available"]
            before=[d for d in series[:k] if d["available"]<ts and dated(d["date"])+7*DAY==dated(current["date"])]
            if not before:continue
            earlier=before[-1]
            a,b=np.array(earlier["value"]),np.array(current["value"])
            if np.array_equal(a,b):continue
            labels=("tested","positive","percent positive") if len(b)==3 else ("death share percent",)
            title=("CDC US influenza clinical laboratory specimen positivity change" if len(b)==3 else
                   "CDC US pneumonia and influenza mortality share change")
            desc=(title+". Observed weeks ending "+earlier["date"]+" and "+current["date"]+
                  ". Released by "+stamp(ts)+". "+readouts(labels,b,a))
            body="\n".join(bank[x["source"]]["body"]+"\n"+x["extra"] for x in (earlier,current))
            timeline.append(card(name,"surveillance_change",ts,current["url"],title,body,desc,b,b-a,
                      evidence=[earlier["url"],current["url"],earlier["date"],current["date"]]))
    return sorted(timeline,key=lambda d:d["ts"])


def clinical(z):
    for i,ts in enumerate(z["times"]):
        if ts<=0:continue
        available={}
        for item in revisions():
            if 0<ts-item["ts"]<=14*DAY:available[item["source"]]=item
        for d in available.values():yield i,d


def airports(t,z):
    # A new standard issuance can revise a rain outlook even without a formal amendment flag.
    # Only compare matching six-hour intervals present in BOTH released products.
    timeline={k:parse_airport(k,int(z["times"][-1])) for k in AIR[t]}
    for i,cut in enumerate(z["times"]):
        if cut<=0:continue
        at=datetime.fromtimestamp(int(cut),timezone.utc).replace(tzinfo=None)
        hits=[]
        for port,products in timeline.items():
            j=bisect_right(products,cut-1200,key=lambda x:x[0])-1
            if j<1:continue
            ts,amended,now,url=products[j]
            prev,_,old,before=products[j-1]
            if amended or ts<=cut-12*CLOCK or prev<=cut-DAY:continue
            a,b=quarter(now,at),quarter(old,at)
            same=(a[:,-1]>0)&(b[:,-1]>0)
            slots=np.flatnonzero(same)
            if not len(slots) or not np.any(a[same,:7]!=b[same,:7]):continue
            docs=[]
            for when,segments in ((prev,old),(ts,now)):
                lines="\n".join(f"{left} to {right} {kind} {raw}" for left,right,kind,raw in sorted(segments))
                docs.append(port+" "+stamp(when)+"\n"+lines)
            hits.append((ts,port,url,before,a[same],b[same],"\n".join(docs),slots.tolist()))
        if not hits:continue
        hits.sort()
        newer=np.vstack([d[4] for d in hits])
        earlier=np.vstack([d[5] for d in hits])
        title=f"{PLACES[t]} airport forecast revision in rain, shower or storm outlook"
        desc=(title+". "+", ".join(d[1]+" slots "+str(d[7]) for d in hits)+
              ". Same 6h periods relative to "+stamp(int(cut))+". "+
              readouts(FIELDS,newer.mean(0),earlier.mean(0)))
        yield i,card(EXTENSIONS[2],"forecast_change",hits[-1][0]+1200,hits[-1][2],title,
           "\n".join(d[6] for d in hits),desc,newer.mean(0),(newer-earlier).mean(0),
           begin=cut,until=z["end"][i],scope=PLACES[t],evidence=[v for d in hits for v in d[2:4]])
