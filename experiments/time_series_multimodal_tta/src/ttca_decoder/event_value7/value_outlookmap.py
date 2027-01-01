"""Time-stamped public categorical outlooks with their actual validity periods and issue times."""
from value_data import (OUT,CACHE,SETUP,TASKS,DAY,SEED,Path,read,sha,utc,digest,publish,table,
       ArgumentParser,monotonic,defaultdict,Counter,lru_cache,np,data)
from value_convective import (REFERENCE,SERVICE,STORE,FIRST,CLOSE,pieces,file,names,verify,url,
                  datetime,timezone,timedelta,BytesIO,ZipFile)
from value_mosaic import SITES,REGIONS,locations
import value_convective,value_mosaic,sys
if (CACHE/'map_deps').is_dir():sys.path.insert(0,str(CACHE/'map_deps'))
import shapefile,shapely
from shapely.geometry import shape

AREA=OUT/'field_guide'
ROOT=AREA/'outlook'
MARK=ROOT/'index.json'
MINUTE=60
H=3600
GRID=(-.25,0.,.25)
TYPES=('TSTM','MRGL','SLGT','ENH','MDT','HIGH')
HEADINGS=('ISSUE','EXPIRE','PRODISS','TYPE','DAY','THRESHOLD','CATEGORY','CYCLE')
NAME='SPC public convective outlook'
FEATURES=('thunder','area','risk','exposure')
DELAY=H


def clock(text):return int(datetime.strptime(text,'%Y%m%d%H%M').replace(tzinfo=timezone.utc).timestamp())


def sites():
    return shapely.points([(lon+dx,lat+dy)for lat,lon in SITES.values()for dy in GRID for dx in GRID])


def adapt(poly,locations_):
    g=shape(poly.__geo_interface__)
    if g.is_empty:raise ValueError('empty polygon')
    if not g.is_valid:g=shapely.make_valid(g)
    if not g.is_valid:raise ValueError('invalid polygon')
    return np.asarray(shapely.covers(g,locations_),bool).reshape(len(SITES),-1)


def describe(risk):
    n=risk.shape[-1]
    assert n==len(GRID)**2 and n%2
    return dict(thunder=int(risk[n//2]>0),area=float(np.mean(risk>0)),risk=int(risk[n//2]),
                exposure=float(np.mean(risk)))


def decode(a,b):
    src=file(a,b);log=read(src.with_suffix('.json'));raw=src.read_bytes()
    assert log['sha256']==verify(raw,a,b)and log['url']==url(a,b)
    points=sites();blocks={};counts=Counter();rows=[]
    with ZipFile(BytesIO(raw))as z:
        stream={ext:BytesIO(z.read(names(a,b)+ext))for ext in ('shp','dbf','shx')}
        with shapefile.Reader(**stream)as reader:
            assert tuple(d[0]for d in reader.fields[1:])==HEADINGS and reader.shapeType==5
            for i,r in enumerate(reader.iterRecords()):
                assert r.TYPE=='C'and int(r.DAY)in (1,2)
                issued=clock(r.PRODISS);lo=clock(r.ISSUE);hi=clock(r.EXPIRE)
                if not (hi>lo and hi>issued and 0<hi-issued<=3*DAY):
                    counts['time_excluded']+=1;continue
                key=(issued,lo,hi,int(r.DAY))
                if r.CATEGORY!='CATEGORICAL':
                    counts['other']+=1;continue
                if r.THRESHOLD not in TYPES:
                    counts['unknown_'+r.THRESHOLD]+=1;continue
                if key not in blocks:
                    blocks[key]=dict(points=np.zeros((len(SITES),len(GRID)**2),int),idx=[],tags=set())
                group=blocks[key]
                if group.get('invalid'):continue
                try:m=adapt(reader.shape(i),points)
                except (AttributeError,ValueError,shapely.errors.GEOSException):
                    group['invalid']=True;counts['invalid']+=1;continue
                level=TYPES.index(r.THRESHOLD)+1
                group['points']=np.maximum(group['points'],m.astype(int)*level)
                group['idx'].append(i);group['tags'].add(r.THRESHOLD)
                counts[r.THRESHOLD]+=1
    for (when,lo,hi,day),d in sorted(blocks.items()):
        # An omitted product is not a report of zero activity.
        if d.get('invalid')or TYPES[0]not in d['tags']:
            counts['no_general']+=1;continue
        values={city:describe(q)for city,q in zip(SITES,d['points'],strict=True)}
        archive=src.name
        rows.append(dict(day=day,start=lo,end=hi,issued=when,available=when+DELAY,
           archive=archive,url=log['url'],layers=d['idx'],risks=sorted(d['tags']),measurements=values))
    return rows,dict(counts)


def config():
    return dict(program=sha(Path(__file__)),files=[sha(Path(m.__file__))for m in
             (value_convective,value_mosaic)],grid=list(GRID),risk=list(TYPES),wgs84=digest(SITES),
             pyshp=shapefile.__version__,shapely=shapely.__version__,ref=REFERENCE,delay=DELAY,seed=SEED)


def target(a,b):return ROOT/(file(a,b).stem+'.json')


def convert(a,b):
    f=file(a,b);out=target(a,b)
    cfg=dict(cfg=config(),raw=sha(f),source=sha(f.with_suffix('.json')))
    if not out.is_file():
        tic=monotonic();rows,diag=decode(a,b)
        publish(out,dict(cfg=cfg,rows=rows,diagnostic=diag,hash=digest(rows),utc=utc(),seconds=monotonic()-tic))
    d=read(out)
    assert d['cfg']==cfg and digest(d['rows'])==d['hash']
    return d['rows'],d['diagnostic']


def build(partial):
    if MARK.is_file():
        library();return
    assert not (OUT/'frozen.json').exists()
    tic=monotonic()
    files={}
    for a,b in pieces():
        if not file(a,b).with_suffix('.json').exists()and partial:break
        records,counts=convert(a,b)
        files[target(a,b).name]=sha(target(a,b))
        print(utc(),a,b,len(records),counts,round(monotonic()-tic,2))
    if len(files)==len(list(pieces())):
        publish(MARK,dict(cfg=config(),index=files,utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def library():
    d=read(MARK)
    assert d['cfg']==config()
    blocks={}
    for a,b in pieces():
        src=target(a,b)
        assert sha(src)==d['index'][src.name]
        for item in convert(a,b)[0]:
            k=tuple(item[v]for v in ('available','start','end','day'))
            if k in blocks:assert blocks[k]['measurements']==item['measurements']
            else:blocks[k]=item
    return tuple(blocks[k]for k in sorted(blocks))


def active(items,cut,start,stop):
    # Do not consult future entries even to determine whether a current article was superseded.
    selected={}
    for d in items:
        if d['available']>=cut:break
        if d['start']>=stop or d['end']<=start:continue
        if d['available']>=d['end']:continue
        j=d['day'];prior=selected.get(j)
        if prior is None or d['available']>=prior['available']:selected[j]=d
    assert all(q['issued']<q['available']<cut for q in selected.values())
    return selected


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--partial',action='store_true')
    build(p.parse_args().partial)
