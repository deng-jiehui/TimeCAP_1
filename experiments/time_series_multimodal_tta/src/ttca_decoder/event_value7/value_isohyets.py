"""Recover local quantitative precipitation evidence and editions from signed WPC text.

The coordinates are encoded as north latitude and west longitude, each in tenths of degrees.
A line entering or leaving the published map is never closed by drawing a synthetic chord across it.
"""
from value_publicationtime import (SEED,SEEDS,TASKS,OUT,CACHE,SETUP,DAY,AIR,H,FMT,UTC,ADDRESS,date,datetime,
    timedelta,ArgumentParser,sha,sha256,read,Path,publish,digest,utc,table,save,np,data,lru_cache,Counter,
    defaultdict,requests,io,re,zipfile,monotonic,sleep,SITES,REGIONS,locations,QUANT,PRODUCTS,CACHE_,
    ARCHIVE,OUTPUT,MARK,BEFORE,MINUTE,file,validated,raw,
    LAG,Issue,seconds,clean,issue,late,receipt,verify,records)
from value_rainwire import batches,scan
from value_corridor import STATIONS,sites
from value_bulletin import GROUPS
from value_data import save_npz
import value_publicationtime,value_corridor,value_rainwire,gzip,json

SOURCE='https://www.wpc.ncep.noaa.gov/qpf/about_qpf.shtml'
LABEL='official quantitative precipitation forecast discussion'
ISLAND=OUTPUT/'outlines'
DEPOT=CACHE_/'outlines'
SIGNED=ISLAND/'complete.json'
VALID=re.compile(r'(?m)^\s*VALID\s+([A-Z]{3})\s+(\d{1,2})/(\d{4})\s+UTC\s+THRU\s+([A-Z]{3})\s+(\d{1,2})/(\d{4})\s+UTC')
LINE=re.compile(r'(?m)^[ \t]*24HR QP VT (\d\d/\d\dZ)[ \t]*$')
THRESHOLD=re.compile(r'(?m)^[ \t]*([0-9]*\.[0-9]+)[ \t]+')
LEVELS=(.01,.25,.50,1.,1.50)
SIGNALS=('inside','distance_km')
MINIMUM=1.e-6


def forecast_date(label,origin):
    start=datetime.fromtimestamp(origin,UTC)
    text=' '.join(label)
    near=[]
    for year in (start.year-1,start.year,start.year+1):
        try:d=datetime.strptime(text+' '+str(year),'%b %d %H%M %Y').replace(tzinfo=UTC)
        except ValueError:continue
        if abs(seconds(d)-origin)<=5*DAY:near.append(seconds(d))
    if len(near)!=1:raise ValueError('invalid day')
    return near[0]


def sections(text,sent):
    times=VALID.findall(text)
    if len(times)!=1:raise ValueError('unverified dates')
    left,right=forecast_date(times[0][:3],sent),forecast_date(times[0][3:],sent)
    if right<=left or (right-left)%DAY or right-left>3*DAY:raise ValueError('bad period')
    parts=LINE.split(text)
    if len(parts)//2!=(right-left)//DAY:raise ValueError('incomplete')
    rr=[]
    for j,(short,content)in enumerate(zip(parts[1::2],parts[2::2],strict=True)):
        end=left+(j+1)*DAY
        if short!=datetime.fromtimestamp(end,UTC).strftime('%d/%HZ'):raise ValueError('wrong valid time')
        rr.append((end,content.split('$$')[0].strip()))
    return rr


def lonlat(tokens):
    if len(tokens)<2 or any(len(x)!=6 or not x.isdigit()for x in tokens):raise ValueError('coordinates')
    a=np.array(tokens,int)
    w=a%1000
    x=-(w+1000*(w<500))/10.
    y=a//1000/10.
    if not ((y>0)&(y<80)&(x<=-50)&(x>=-150)).all():raise ValueError('domain')
    return np.stack([x,y],axis=-1)


def parse(content):
    boxes=defaultdict(list)
    segments=THRESHOLD.split(content)
    if segments[0]:raise ValueError('unclassified line')
    for label,segment in zip(segments[1::2],segments[2::2],strict=True):
        v=float(label)
        if not 0.<v<100.:raise ValueError('threshold')
        boxes[v].append(lonlat(segment.split()))
    if not boxes.get(LEVELS[0]):raise ValueError('empty base')
    return boxes


def line_data(strokes):
    if not strokes:return None
    a=np.concatenate([line[:-1]for line in strokes])
    b=np.concatenate([line[1:]for line in strokes])
    good=np.any(a!=b,axis=1)
    if not good.any():raise ValueError('degenerate')
    return a[good],b[good]


def nearest(a,b,targets):
    # Local equirectangular distance to the closest reported segment, an approximation.
    scale=111.*np.stack([np.cos(np.radians(targets[:,1])),np.ones(len(targets))],axis=-1)
    origin=(a[None]-targets[:,None])*scale[:,None]
    delta=(b-a)[None]*scale[:,None]
    position=-(origin*delta).sum(-1)/(delta**2).sum(-1)
    points=origin+np.clip(position,0.,1.)[:,:,None]*delta
    return np.sqrt(np.min((points**2).sum(-1),axis=1))


def side(a,b,targets):
    # An ordinary closed clockwise contour has the larger threshold on its right.
    # Take the nearest crossing along each of four rays. Opposite answers are not trusted.
    votes=[]
    for u,v in ((0,1),(1,0)):
        ref=targets[:,u,None];cross=targets[:,v,None]
        rise=b[:,v]-a[:,v]
        enters=(a[:,v]>cross)!=(b[:,v]>cross)
        length=a[:,u]+(cross-a[:,v])*(b[:,u]-a[:,u])/np.where(rise==0.,1.,rise)-ref
        for direction in (-1,1):
            ahead=length*direction
            d=np.where(enters&(ahead>0.),ahead,np.inf)
            idx=d.argmin(1)
            # In (east, north) a ray pointing east hitting a southbound edge is inside.
            answer=(rise[idx]*direction*(1 if u==0 else -1)<0.).astype(int)
            votes.append(np.where(np.isfinite(d.min(1)),answer,-1))
    votes=np.array(votes)
    high=(votes==1).any(0);low=(votes==0).any(0)
    return np.where(high&low,np.nan,high.astype(float))


def inside(lines,targets):
    data_=line_data(lines)
    if data_ is None:return np.stack([np.zeros(len(targets)),np.full(len(targets),np.nan)],axis=1)
    a,b=data_;km=nearest(a,b,targets)
    location=side(a,b,targets)
    location[km<MINIMUM]=np.nan
    return np.stack([location,km],axis=-1)


def calculate(boxes,coordinates):
    # Save threshold conflicts explicitly, do not interpolate precipitation between isohyets.
    output=np.stack([inside(boxes.get(x,[]),coordinates)for x in LEVELS],axis=1)
    higher=output[:,:,0]
    reject=np.any(np.maximum.accumulate(np.nan_to_num(1.-higher,nan=0.),axis=1)*higher>0.,axis=1)
    higher[reject]=np.nan
    return output


@lru_cache(1)
def geography():
    names=[];loc=[];cities=[];points={}
    sites()  # verify every original IEM location file
    for network,meta in read(STATIONS)['metadata'].items():
        binding,rows=value_corridor.catalogue(network,True)
        assert binding==meta
        for k,r in rows.items():
            if k in points:assert points[k]==r
            points[k]=r
    for region,city in REGIONS.items():
        for key,lat,lon in [(city,*SITES[city])]+[(k,points[k[1:]]['lat'],points[k[1:]]['lon'])
                                                 for k in GROUPS[region]]:
            cities.append(city);names.append(key);loc.append([lon,lat])
    assert len(names)==len(set(names))
    return names,cities,np.array(loc)


def archives():
    for args in batches():
        if args[0]==QUANT:yield args


def config():
    return dict(module=sha(Path(__file__)),components=[sha(Path(m.__file__))for m in
        (value_publicationtime,value_rainwire,value_corridor)],stations=sha(STATIONS),inputs=sha(SETUP),
        legend=SOURCE,seed=SEED,seeds=list(SEEDS),data=list(LEVELS),columns=list(SIGNALS),delay=LAG,
        day=DAY,coordinates=geography()[2].tolist(),where=geography()[0],cities=geography()[1])


def unpack(args):
    src=file(*args);entry=read(src.with_suffix('.json'))['entry']
    assert sha(src)==entry['sha']and entry['product']==QUANT
    for j,_,t,buf in scan(src.read_bytes(),*args):yield j,t,buf


def extract(args,memo):
    f=file(*args)
    records_=[];values=[];counts=Counter();seen=set()
    for j,ts,buf in unpack(args):
        try:
            r=issue(QUANT,f.name,j,ts,buf)
            if r.sha in seen:counts['duplicate']+=1;continue
            seen.add(r.sha)
            days=sections(r.text,r.sent)
        except ValueError as exc:counts[str(exc)]+=1;continue
        for end,page in days:
            if end%DAY:counts['wrong cycle']+=1;continue
            if not end-DAY-2*DAY<=r.at<end-DAY:counts['after or too early']+=1;continue
            try:
                code=sha256(page.encode()).hexdigest()
                if code not in memo:
                    memo[code]=calculate(parse(page),geography()[2])
            except ValueError as exc:counts[str(exc)]+=1;continue
            d=receipt(r)|dict(start=end-DAY,end=end,page=code,final='FINAL DAY 1'in r.text[:600])
            records_.append(d);values.append(memo[code])
            counts['verified window']+=1
    return records_,np.array(values),dict(counts)


def location(args):
    k=file(*args).stem
    return ISLAND/(k+'.json'),DEPOT/(k+'.npz')


def staged(args,cfg):
    f,p=location(args);source=file(*args)
    record=read(f)
    assert record['config']==cfg and record['input']==sha(source)and record['file']==sha(p)
    assert record['hash']==digest(record['records'])
    return record


def process(args,cfg):
    tic=monotonic();f,p=location(args)
    if f.exists():staged(args,cfg);return
    ls,x,counts=extract(args,{})
    assert ls and x.shape==(len(ls),len(geography()[0]),len(LEVELS),2)
    if p.exists():
        with np.load(p,allow_pickle=False)as data_:np.testing.assert_array_equal(data_['x'],x)
    else:save_npz(p,x=x)
    publish(f,dict(config=cfg,input=sha(file(*args)),records=ls,hash=digest(ls),file=sha(p),
           counts=counts,seconds=monotonic()-tic,utc=utc()))
    print(utc(),f.name,counts,flush=True)


def run(partial=False):
    tic=monotonic();cfg=config()
    if SIGNED.exists():matrix();return
    flags={}
    for args in archives():
        if partial and not file(*args).with_suffix('.json').exists():continue
        process(args,cfg)
        f,_=location(args);flags[f.name]=sha(f)
    print(utc(),len(flags),geography()[0],flush=True)
    if len(flags)<len(list(archives())):return
    publish(SIGNED,dict(spec=cfg,hashes=flags,utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def matrix():
    m=read(SIGNED);cfg=config();assert m['spec']==cfg
    rows=[];blocks=[]
    for args in archives():
        f,p=location(args);assert m['hashes'][f.name]==sha(f)
        r=staged(args,cfg)
        rows+=r['records']
        with np.load(p,allow_pickle=False)as q:blocks.append(q['x'])
    return rows,np.concatenate(blocks)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--partial',action='store_true');run(p.parse_args().partial)
