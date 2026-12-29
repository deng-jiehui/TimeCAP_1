"""Adapters for original dated NWS products and non-routine station reports."""
from records import *
from download import AIR,PILS,payload,path,items
from zipfile import ZipFile
from io import BytesIO,StringIO
from bisect import bisect_right
from collections import Counter
import csv

POINTS={"OKX":"JFK AIRPORT","HGX":"HOUSTON INTERCONTINENTAL AIRPORT","MTR":"SAN FRANCISCO AIRPORT"}
LOCALS={"EST":-5,"EDT":-4,"CST":-6,"CDT":-5,"PST":-8,"PDT":-7}
DESCRIPTORS=("PoP12h_early_pct","PoP12h_late_pct","QPF_early_in","QPF_late_in","rain_coverage",
    "rain_peak","thunder_peak","snow_peak","cloud_fraction","RH_pct","peak_RH_pct","low_temp_F","wind_speed")
CLOUD={"CL":0.,"FW":.1875,"SC":.375,"B1":.625,"B2":.8125,"OV":1.}
WET={"":0.,"S":.2,"C":.4,"L":.65,"D":.9,"O":.9,"A":.9,"W":.7,"NM":.65,"SC":.4,"IS":.2,"P":.5,"PA":.5}


def number(v):
    try:return float(v)
    except (TypeError,ValueError):return np.nan


def issue(name,body):
    m=re.fullmatch(r"([A-Z]+)_(\d{12})\.txt",name)
    if not m:return
    ts=int(datetime.strptime(m[2],"%Y%m%d%H%M").replace(tzinfo=timezone.utc).timestamp())
    header=re.search(r"(?m)^[A-Z]{4}\d\d K[A-Z]{3} (\d{6})",body[:200])
    if not header or header[1]!=m[2][-6:]:return
    return ts


def parse_point(text,issued):
    # Align each *printed* UTC column to its own printed local calendar date.
    records=text.splitlines()
    row=next((j for j,s in enumerate(records) if s.startswith("UTC 3HRLY")),None)
    if not row or row<2:return
    found=re.search(r"\b(\d\d/\d\d/\d\d)\b",records[row-2])
    tz=records[row-1][:3]
    if not found or tz not in LOCALS:return
    start=int(datetime.strptime(found[1],"%m/%d/%y").replace(tzinfo=timezone.utc).timestamp())
    columns=[(m.end(),int(m[0])) for m in re.finditer(r"\d\d",records[row])]
    if not columns:return
    lh=number(records[row-1][columns[0][0]-2:columns[0][0]])
    if not (0<=lh<24):return
    begin=start+(int(lh)-LOCALS[tz])*CLOCK
    if not -12*CLOCK<=begin-issued<=6*CLOCK:return
    lines={}
    for r in records[row+1:]:
        if r.startswith("DATE"):break
        if r.strip():lines[r[:13].strip()]=r
    if "POP 12HR" not in lines or "RH" not in lines:return
    slots,pop={},{}
    for j,(col,hour) in enumerate(columns):
        ts=begin+j*3*CLOCK
        if ts//CLOCK%24!=hour:return
        def at(key,size=3):
            return lines.get(key,"")[col-size:col].strip()
        def weather(names):
            return max(WET.get(at(k),0.) for k in names)
        slots[ts]=[weather(("RAIN","RAIN SHWRS","DRIZZLE","FRZG RAIN")),weather(("TSTMS",)),
                weather(("SNOW","SNOWSHWRS","SLEET")),CLOUD.get(at("CLOUDS"),np.nan),
                number(at("RH")),number(at("TEMP")),number(at("WIND SPD"))]
        if at("POP 12HR"):
            v=number(at("POP 12HR"))
            q=at("QPF 12HR",10)
            if not 0<=v<=100:return
            # Preserve range midpoint as a derived field. Missing amount remains missing.
            amount=np.mean([number(x) for x in q.replace("T","0.001").split("-")])
            pop[ts]=(v,amount if 0<=amount<=25 else np.nan)
    return slots,pop


def forecast(point,cut,end):
    hours=range(cut,end,3*CLOCK)
    a,b=point
    endings=[cut+12*CLOCK,end]
    if end!=cut+DAY or any(x not in a for x in hours) or any(x not in b for x in endings):return
    points=np.array([a[k] for k in hours])
    rain,thunder,snow,cloud,rh,temp,wind=points.T
    if not (np.isfinite(rh).all() and np.isfinite(temp).all()):return
    return np.r_[np.array([b[k] for k in endings]).T.ravel(),rain.mean(),rain.max(),thunder.max(),
             snow.max(),np.mean(cloud),rh.mean(),rh.max(),temp.min(),wind.mean()]


@lru_cache(maxsize=1)
def wire():
    channel=defaultdict(dict)
    bad=set()
    audit=Counter()
    for key,_,_,_ in items("air"):
        if key.startswith("speci") or not path(key).with_suffix(".json").exists():continue
        raw,note=payload(key)
        with ZipFile(BytesIO(raw)) as z:
            for ref in z.infolist():
                body=z.read(ref).decode("latin1").replace("\r","")
                name=ref.filename
                ts=issue(name,body)
                if not ts:
                    audit["bad_clock"]+=1
                    continue
                office=name[3:6]
                if office not in POINTS:continue
                group=name[:6]
                point=None
                if group.startswith("PFM"):
                    sections=[k.strip() for k in body.split("$$") if POINTS[office] in k]
                    point=parse_point(sections[0],ts) if len(sections)==1 else None
                    if not point:
                        audit["bad_point"]+=1
                        continue
                    body=sections[0]
                if ts in channel[group] and channel[group][ts][1]!=body:
                    bad.add((group,ts))
                    continue
                channel[group][ts]=(ts,body,note["url"]+"#"+name,point)
    for group,ts in bad:channel[group].pop(ts)
    audit["conflicts"]=len(bad)
    print(utc(),"bulletins",dict(audit),{k:len(v) for k,v in channel.items()},flush=True)
    return {k:sorted(v.values()) for k,v in channel.items()}


def recent(seq,cut,oldest):
    # At least thirty minutes between the authenticated issue and the forecast cutoff.
    t=bisect_right(seq,cut-1800,key=lambda r:r[0])
    for j in range(t-1,-1,-1):
        if seq[j][0]<cut-oldest:break
        yield seq[j]


def changes(t,cut,end):
    office=PILS[t][0][-3:]
    place=PLACES[t]
    seq=wire().get("PFM"+office,())
    loc=POINTS[office].title()
    reports=[]
    for ts,text,url,point in recent(seq,cut,36*CLOCK):
        forecasted=forecast(point,cut,end)
        if forecasted is None:continue
        if not reports and cut-ts>15*CLOCK:break
        if reports and reports[0][0]-ts<6*CLOCK:continue
        reports.append((ts,text,url,forecasted))
        if len(reports)==2:break
    if len(reports)==2:
        (ts,text,url,x),(prev,old,oldurl,y)=reports
        delta=x-y
        moved=bool((np.abs(delta[:8])>1.e-6).any())
        kind="revision" if moved else "scheduled"
        title=f"{place} {loc} NWS point forecast "+("revision" if moved else "release")
        blurb=f"{title}. Same valid window. {stamp(prev)} to {stamp(ts)}. "+readouts(DESCRIPTORS,x,y)
        yield card("Point matrix",kind,ts+1800,url,title,
              f"{stamp(prev)}\n"+old+f"\n{stamp(ts)}\n"+text,blurb,x,delta,
              begin=cut,until=end,scope=place,evidence=(oldurl,url))
    for product in ("SPS","MWS","WCN","FFS","SVS"):
        # Keep only messages explicitly citing the target zone. Treat as recent reports, never as
        # an active warning without a separately authenticated lifecycle.
        for ts,text,url,_ in recent(wire().get(product+office,()),cut,6*CLOCK):
            if not re.search(r"\b"+PILS[t][1]+r"\b",text):continue
            name=f"{place} NWS {product} recent special bulletin"
            yield card(product,"bulletin",ts+1800,url,name,text,surface(text)[:1300],scope=place)
            break


@lru_cache(maxsize=None)
def special(t):
    docs=[]
    for port in AIR[t]:
        raw,note=payload("speci_"+port)
        for row in csv.DictReader(StringIO(raw.decode("utf8"))):
            ts=dated(row["valid"])
            report=row["metar"]
            if row["station"]!=port[1:] or port not in report[:17]:continue
            rawclock=re.search(r"\b(\d{6})Z\b",report)
            if not rawclock or rawclock[1]!=datetime.fromtimestamp(ts,timezone.utc).strftime("%d%H%M"):continue
            codes=row["wxcodes"]
            data=[float(bool(re.search("RA|TS|DZ",codes))),float(bool(re.search("SN|PL|GR",codes))),
                number(row["vsby"]),number(row["tmpf"])-number(row["dwpf"]),number(row["sknt"]),
                float(row["skyc1"] in ("BKN","OVC","VV")),number(row["skyl1"])]
            docs.append((ts,port,report,note["url"],data))
    return sorted(docs)


def speci(t,cut):
    docs=special(t)
    a=bisect_right(docs,cut-12*CLOCK,key=lambda x:x[0])
    b=bisect_right(docs,cut-1200,key=lambda x:x[0])
    group=docs[a:b]
    if not group:return
    data=np.array([x[-1] for x in group])
    age=(cut-group[-1][0])/CLOCK
    nh=len(set(v[1] for v in group))
    summary=scaled_summary(data)
    value=np.r_[len(group),nh,age,summary,data[-1]]
    station=group[-1][1]
    text="\n".join(stamp(ts)+" "+msg for ts,_,msg,_,_ in group)
    title=f"{PLACES[t]} {station} SPECI unscheduled airport weather observations"
    desc=(f"{title}. Last 12h, {len(group)} reports from {nh} stations. Most recent {age:.1f} hours ago. "
          f"Rain, storms or drizzle codes in {int(data[:,0].sum())} reports, snow or ice in {int(data[:,1].sum())}. "
          f"Last report: {group[-1][2]}")
    yield card("Special observations","incident",group[-1][0]+1200,group[-1][3],title,text,
               desc,value,scope=PLACES[t],evidence=sorted({x[3] for x in group}))


def air(t,z):
    for i,(ts,end) in enumerate(zip(z["times"],z["end"],strict=True)):
        if t in AIR and ts:
            for item in (*changes(t,int(ts),int(end)),*speci(t,int(ts))):yield i,item
