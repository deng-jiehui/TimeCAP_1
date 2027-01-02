"""Recover all published station blocks, original amount ranges and snapshot descriptions from each issue.

Reuses the verified raw PFM receipts. No outcome, case assignment or probability is needed for parsing.
"""
from value_data import (SEED,SEEDS,SETUP,TASKS,np,OUT,CACHE,Path,read,sha,publish,table,utc,
      monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,data)
from value_matrix import (MANIFEST,VERSION,PIL,members,parts,timestamp,signature,table as pfm)
from value_sources import save
from datetime import datetime,timezone,timedelta
from hashlib import sha256
import gzip,json,re,value_matrix

ROOT=OUT/'archive'/'stations'
DEPOT=CACHE/'editions'/'stations'
INDEX=ROOT/'complete.json'
HOUR=3600
H=timedelta(hours=1)
BUFFER=1800
DELAY=HOUR
GUIDE='https://www.weather.gov/media/notification/dir/PFM_Specifications.pdf'
POSITION=re.compile(r'^(\d+\.\d+)N\s+(\d+\.\d+)W\b')
NAME='UTC 3HRLY'
SCALE=('POP 12HR','QPF 12HR','SNOW 12HR')
KINDS=tuple(dict.fromkeys([*pfm.LIQUID,*pfm.FROZEN,'FRZG RAIN','FRZG DRZL','FRZNG DRZL']))
LABELS=('TEMP','DEWPT','RH','WIND SPD','CLOUDS')+KINDS
LEVELS={**pfm.RAIN,'PA':1,'EC':4}


def amount(value):
    if not re.fullmatch(r'(?:\d*\.)?\d+(?:-(?:\d*\.)?\d+)?',value):return None
    a=value.split('-')
    x,y=float(a[0]),float(a[-1])
    if not 0.<=x<=y<=100.:return None
    return (x,y)


def timing(t,doc):
    code=next((pfm.CODE.match(x)for x in doc[:7]if pfm.CODE.match(x)),None)
    if code is None:raise ValueError('WMO')
    nearest=t.replace(hour=int(code[2]),minute=int(code[3]))
    candidates=[nearest+d*24*H for d in (-1,0,1)]
    times=[u for u in candidates if u.day==int(code[1])]
    posted=[pfm.printed(x)for x in doc[:9]if pfm.STAMP.match(' '.join(x.split()))]
    if len(times)!=1 or len(posted)!=1:raise ValueError('PFM office time')
    clocks=[t,*times,*posted]
    if max(clocks)-min(clocks)>2*H:raise ValueError('office spread')
    return clocks


def intervals(fields,axis):
    periods=defaultdict(dict)
    for key in SCALE:
        row=fields.get(key,'')
        for m in re.finditer(r'\S+',row):
            if m.end()%3:raise ValueError('period alignment')
            i=m.end()//3-1
            if i>=len(axis):continue
            token=m.group()
            x=amount(token)
            if x is None:continue
            if key==SCALE[0]and (x[0]!=x[1]or x[0]>100.):continue
            if key==SCALE[1]and x[1]>25.:continue
            periods[axis[i]][key]=token
    return [(int(end)-12*HOUR,int(end),v)for end,v in sorted(periods.items())if SCALE[1]in v]


def section(doc,i,office):
    if i<7 or not doc[i-2].startswith('DATE'):raise ValueError('header')
    match=POSITION.match(doc[i-5])
    if not match:raise ValueError('coordinates')
    x,y=float(match[1]),-float(match[2])
    if not (20.<x<55. and -130.<y<-65.):raise ValueError('position')
    times=office+[pfm.printed(doc[i-4])]
    if max(times)-min(times)>2*H:raise ValueError('station spread')
    issued=max(times)
    stop=next((j for j in range(i+1,len(doc))if doc[j].startswith(('DATE','$$','UTC'))),None)
    if stop is None or stop-i>60:raise ValueError('station length')
    lines=doc[i-6:stop]
    # Check printed local/UTC clocks and offsets against both issuing agency timestamps.
    axis,_=pfm.axes(lines,issued)
    axis=[timestamp(q)for q in axis]
    fields={}
    for row in doc[i+1:stop]:
        key=row[:13].strip()
        if key not in LABELS+SCALE:continue
        if key in fields:raise ValueError('duplicate')
        fields[key]=row[13:].ljust(len(axis)*3)
    periods=intervals(fields,axis)
    if not periods:raise ValueError('no amount')
    snapshots=[]
    for j,t in enumerate(axis):
        entries={k:v[3*j:3*j+3].strip()for k,v in fields.items()if k in LABELS}
        if not re.fullmatch(r'-?\d+',entries['TEMP']):continue
        snapshots.append((t,{k:v for k,v in entries.items()if v}))
    name=doc[i-6].strip()
    if not snapshots or not name:raise ValueError('no point')
    body='\n'.join(lines)
    return dict(station=name,location=[x,y],issued=timestamp(issued),available=timestamp(issued)+BUFFER,
        body=body,hash=signature(body),periods=periods,points=snapshots)


def split(t,raw,stats):
    doc=raw.decode('latin1').replace('\r','').upper().splitlines()
    try:office=timing(t,doc)
    except ValueError as e:
        stats['batch '+str(e)]+=1
        return
    for i,x in enumerate(doc):
        if not x.startswith(NAME):continue
        stats['blocks']+=1
        try:yield section(doc,i,office)
        except (ValueError,IndexError,KeyError)as e:stats['drop '+str(e)]+=1


def sources():
    manifest=read(MANIFEST)['files']
    for path,lo,hi in parts():
        for product in sorted(set(PIL.values())):
            key=f'{product}_{lo}_{hi}'
            a=path/(key+'.zip');f=path/(key+'.json')
            assert sha(f)==manifest[key]and sha(a)==read(f)['sha256']
            yield key,product,a,read(f)['url'],lo,hi


def spec():
    return dict(code=sha(Path(__file__)),catalog=sha(MANIFEST),metadata=sha(SETUP),buffer=BUFFER,extra=DELAY,
        sources=[sha(Path(m.__file__))for m in (pfm,value_matrix)],fields=list(LABELS+SCALE),
        seed=SEED,seeds=list(SEEDS),manual=GUIDE)


def storage(key):return DEPOT/(key+'.json.gz')


def receipt(key):return ROOT/(key+'.json')


def ingest(entry,version,until):
    key,product,raw,url,a,b=entry
    file=receipt(key);local=storage(key)
    if not file.exists():
        rows=[];stats=Counter();places=set()
        for i,(t,source)in enumerate(members(raw.read_bytes(),product,a,b)):
            stats['issues']+=1;hash_=sha256(source).hexdigest()
            for v in split(t,source,stats):
                if v['available']>=until:stats['beyond']+=1;continue
                stats['retained']+=1
                places.add(v['station'])
                rows.append(v|dict(url=url+'#'+str(i),raw=hash_,product=product,received=timestamp(t)))
        packed=json.dumps(rows,ensure_ascii=True,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
        save(local,gzip.compress(packed,compresslevel=4,mtime=0))
        publish(file,dict(version=version,raw=sha(raw),data=sha(local),url=url,product=product,
              counts=dict(stats),sites=sorted(places),until=until))
    d=read(file)
    assert d['version']==version and d['raw']==sha(raw)and d['data']==sha(local)and d['until']==until
    return d


def run():
    tic=monotonic();cfg=spec()
    if INDEX.exists():verified();return
    # Upper limit on public source availability. No labels or task-dependent list of stations.
    until=max(int(max(data(t)['times']))for t in PIL)
    counts=defaultdict(Counter);locations=defaultdict(set);files={}
    for entry in sources():
        key,tag=entry[:2];x=ingest(entry,digest(cfg),until)
        counts[tag].update(x['counts']);locations[tag].update(x['sites']);files[key]=sha(receipt(key))
        if len(files)%12==0:print(utc(),len(files),key,x['counts'].get('retained'),round(monotonic()-tic,1),flush=True)
    totals=[dict(product=k,stations=len(locations[k]),issues=c['issues'],blocks=c['blocks'],
            available=c['retained'],future=c['beyond'])for k,c in counts.items()]
    publish(INDEX,dict(spec=cfg,files=files,cut=until,summary=table(INDEX.with_suffix('.csv'),totals),
        details={k:dict(v)for k,v in counts.items()},seconds=monotonic()-tic,utc=utc()))
    print(utc(),totals,round(monotonic()-tic,1),flush=True)


@lru_cache(1)
def verified():
    a=read(INDEX)
    assert a['spec']==spec()and a['summary']==sha(INDEX.with_suffix('.csv'))
    return a


def catalog(product):
    for key,mark in verified()['files'].items():
        if not key.startswith(product+'_'):continue
        f=receipt(key);path=storage(key)
        assert sha(f)==mark and sha(path)==read(f)['data']
        rows=json.loads(gzip.decompress(path.read_bytes()))
        for v in rows:
            assert v['product']==product and signature(v['body'])==v['hash']
            assert v['received']<=v['issued']and v['available']==v['issued']+BUFFER
            yield v


if __name__=='__main__':ArgumentParser().parse_args();run()
