"""Read the archived N0R palette as a measurement array, never as a future rain label."""
from records import *
from radar_fetch import RECEIPT,FOLDER,MINUTES,times
from PIL import Image
from extra_feeds import additions
from stream_base import load
from build_bank import NOTE
from collect_bodies import save
from collections import Counter
from argparse import ArgumentParser
import gzip

PLUS=OUT/"supplement"
CENTRES={"New York City":(40.714272,-74.005966),"San Francisco":(37.774929,-122.419418),
         "Houston":(29.763281,-95.363274)}
GEOMETRY="https://gist.github.com/Sheela2930/bf427bc526f792dbb9381383b840f89d"
GUIDE="https://mesonet.agron.iastate.edu/docs/nexrad_mosaic/"
# Multi-scale descriptors of the upstream field, not thresholds used to classify a forecast.
RADII=(25,75,150)
DBZ=(5,20,35,50)
SOURCES=("changes","radar")
EDITION=PLUS/"complete.json"


@lru_cache(maxsize=3)
def domain(place):
    lat,lon=CENTRES[place]
    xx=round(100*(lon+126))
    yy=round(100*(50-lat))
    radius=206
    left,right,top,bottom=xx-radius,xx+radius+1,yy-radius,yy+radius+1
    assert left>=0 and right<=6000 and top>=0 and bottom<=2600
    dy=(50-np.arange(top,bottom)[:,None]*.01-lat)*111.2
    dx=(-126+np.arange(left,right)[None,:]*.01-lon)*111.2*np.cos(np.deg2rad(lat))
    r=np.sqrt(dy*dy+dx*dx)
    sectors=(r<=150,(r<=150)&(dx<0),(r<=150)&(dx>=0))
    return (slice(top,bottom),slice(left,right)),r,sectors


def describe(image,place):
    bounds,r,regions=domain(place)
    raster=image[bounds].astype("int16")
    # The official N0R palette: 0 = no data, 1 = -30 dBZ, ... , 22 = 75 dBZ.
    # Fractions use a fixed geographic footprint. Non-detections are not a negative weather label.
    assert int(raster.max())<=22
    field=(raster-7)*5
    values=[]
    for radius in RADII:
        local=field[r<=radius]
        values.extend([(local>=v).mean() for v in DBZ])
        values.append(max(0.,float(local.max())))
    for subset in regions:
        cells=field[subset]
        values.extend([np.maximum(cells,0.).mean(),np.maximum(cells-20.,0.).mean()])
    for v in DBZ:
        # Continuous proximity, zero outside the footprint or when no cell is detected.
        inside=(field>=v)&regions[0]
        values.append(150.-r[inside].min() if inside.any() else 0.)
    return np.array(values)


def radar_row(place,cut,readings):
    earlier,current=sorted(readings,key=lambda r:r[0])
    ts,ref,x=current
    prev,ref0,b=earlier
    assert cut-ts==MINUTES[0]*60 and ts-prev==(MINUTES[1]-MINUTES[0])*60
    if max(x[10],b[10],x[11],b[11],x[12],b[12])==0 and max(x[15],b[15])==0:return
    if np.array_equal(x,b):return
    title=f"{place} regional radar echo movement and precipitation intensity update"
    parts=[]
    for i,km in enumerate(RADII):
        pos=i*5
        parts.append(f"{km} km detected area >=20 dBZ {100*b[pos+1]:.2f}% to {100*x[pos+1]:.2f}%, "
                     f">=35 dBZ {100*b[pos+2]:.2f}% to {100*x[pos+2]:.2f}%, "
                     f"peak positive echo {b[pos+4]:.0f} to {x[pos+4]:.0f} dBZ")
    display=(title+f". Observed from {stamp(prev)} to {stamp(ts)}. "+". ".join(parts)+
             ". Absence of echoes can reflect coverage. Neither a surface rain report nor a future forecast.")
    body=display+" Geographic center: "+str(CENTRES[place])+". Earlier and later measured features: "+json.dumps([values(b),values(x)])
    return card("Regional radar change","radar_change",ts+1200,ref["url"],title,body,display,x,x-b,
                scope=place,evidence=[ref0["url"],ref0["sha256"],ref["sha256"],GUIDE,GEOMETRY])


def extract(cut):
    frames=defaultdict(list)
    for minutes in MINUTES:
        ts=cut-minutes*60
        file=FOLDER/(str(ts)+".png")
        if not file.exists():return {}
        note=read(file.with_suffix(".png.json"))
        assert note["sha256"]==sha(file) and note["ts"]==ts
        if note["status"]!="ok":return {}
        assert ts-1800<=note["modified"]<=ts+1200<=cut
        with Image.open(file) as img:
            assert img.size==(6000,2600) and img.mode=="P"
            field=np.asarray(img)
            for place in CENTRES:frames[place].append((ts,note,describe(field,place)))
    return {k:d for k,v in frames.items() if (d:=radar_row(k,cut,v)) is not None}


def code(name):
    return {n:sha(HERE/(n+".py")) for n in ("observed","extra_feeds","radar_fetch")}


def assemble(name):
    if (PLUS/(name+".json")).exists():return
    start=monotonic()
    data={t:[[] for _ in load(t)["ids"]] for t in TASKS}
    if name=="radar":
        rec=read(RECEIPT)
        assert rec["n"]==len(times())*len(MINUTES) and rec["base"]==sha(SCREEN)
        for k,r in rec["files"].items():
            if r["status"]=="ok":assert r["receipt"]==sha(FOLDER/(k+".json"))
        for i,ts in enumerate(times()):
            obs=extract(ts)
            for t,place in PLACES.items():
                if place in obs:data[t][i].append(obs[place])
            if i%40==0:print(utc(),"radar decoded",i+1,flush=True)
    elif name=="changes":
        for t in TASKS:
            z=load(t)
            for i,item in additions(t,z):data[t][i].append(item)
    else:raise KeyError(name)
    summary={}
    for t,views in data.items():
        check(views,t,load(t))
        summary[t]=dict(Counter(d["kind"] for docs in views for d in docs))
    dest=POOLS/("additional_"+name+"_"+digest(data)+".json.gz")
    raw=json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(",",":")).encode()
    save(dest,gzip.compress(raw,mtime=0))
    publish(PLUS/(name+".json"),dict(data=sha(dest),file=dest.name,index=sha(NOTE),code=code(name),counts=summary,
             raw=sha(RECEIPT) if name=="radar" else None,seconds=monotonic()-start,utc=utc()))
    print(name,summary,flush=True)
    if all((PLUS/(s+".json")).exists() for s in SOURCES):
        publish(EDITION,dict(prior=sha(NOTE),sources={s:sha(PLUS/(s+".json")) for s in SOURCES}))


@lru_cache(maxsize=2)
def documents(name):
    note=read(PLUS/(name+".json"))
    file=POOLS/note["file"]
    assert note["index"]==sha(NOTE) and note["code"]==code(name) and sha(file)==note["data"]
    with gzip.open(file,"rt",encoding="utf8") as f:return json.load(f)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("source",choices=SOURCES+("check",))
    a=p.parse_args()
    if a.source=="check":
        for cut in times()[:5]:
            parsed=extract(cut)
            print(datetime.fromtimestamp(cut,timezone.utc),{k:np.round(v["level"][5:10],3).tolist() for k,v in parsed.items()})
    else:assemble(a.source)
