"""Decode public AFM issues before any outcome or query scoring. Keep boundaries and original bytes separate."""
from value_zonebook import (SEED,SEEDS,SETUP,TASKS,np,OUT,CACHE,Path,read,sha,publish,table,utc,
   monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,data,save,HEADERS,OFFICES,BASE,
   PRIVATE,NOTE,NOTICE,SIZE,coverage,requested,name,entries,all_parts,verified,gzip,re,sha256,datetime,
   timedelta,timezone)
from value_pointshelf import (SCALE,KINDS,LABELS,LEVELS,HOUR,BUFFER,DELAY,NAME,timing,intervals,
   amount,timestamp,signature,pfm)
import value_zonebook,value_pointshelf,json

CURRENT=BASE/'editions'
DONE=CURRENT/'complete.json'
STORAGE=PRIVATE/'editions'
ZONE=re.compile(r'^([A-Z]{2}Z[0-9]{3})-\d{6}-$')
DOCUMENT='AREA FORECAST MATRICES'
FAMILY='AFM'
BOUND=2*HOUR


def distinct(code,office):
    return code==HEADERS[office][0]


def block(doc,i,header,office):
    start=next((j for j in range(i-1,max(-1,i-18),-1)if ZONE.fullmatch(doc[j].strip())),None)
    if start is None or i-start<5:raise ValueError('ambiguous region')
    region=ZONE.fullmatch(doc[start].strip())[1]
    location=doc[start+1].strip().rstrip('-')
    if not location or not doc[i-2].startswith('DATE'):raise ValueError('date header')
    clocks=header+[pfm.printed(doc[i-4])]
    if (max(clocks)-min(clocks)).total_seconds()>BOUND:raise ValueError('publication conflict')
    last=max(clocks)
    stop=next((j for j in range(i+1,len(doc))if doc[j].startswith(('DATE','$$','UTC'))),None)
    if stop is None or stop-i>60:raise ValueError('schedule size')
    lines=doc[start:stop]
    axis,_=pfm.axes(lines,last)
    times=[timestamp(v)for v in axis]
    fields={}
    for r in doc[i+1:stop]:
        key=r[:13].strip()
        if key in LABELS+SCALE:
            if key in fields:raise ValueError('two rows per item')
            fields[key]=r[13:].ljust(len(times)*3)
    amounts=intervals(fields,times)
    if not amounts:raise ValueError('no period')
    points=[]
    for j,t in enumerate(times):
        h={k:v[3*j:3*j+3].strip()for k,v in fields.items()if k in LABELS}
        if not re.fullmatch(r'-?\d+',h.get('TEMP','')):continue
        points.append((t,{k:v for k,v in h.items()if v}))
    if not points:raise ValueError('no detail')
    body='\n'.join(lines)
    return dict(code=region,station=location,central=distinct(region,office),issued=timestamp(last),
      available=timestamp(last)+BUFFER,body=body,hash=signature(body),periods=amounts,points=points)


def parse(office,t,v,c):
    doc=v.decode('latin1').replace('\r','').upper().splitlines()
    head=' '.join('\n'.join(doc[:10]).split())
    if DOCUMENT not in head or FAMILY+office not in head or not re.search('FOUS.. K'+office+' ',head):
        c['header']+=1
        return
    try:off=timing(t,doc)
    except (ValueError,IndexError,KeyError)as e:
        c['issue '+str(e)]+=1
        return
    known=set()
    for i,r in enumerate(doc):
        if not r.startswith(NAME):continue
        c['sections']+=1
        try:b=block(doc,i,off,office)
        except (ValueError,KeyError,IndexError)as e:
            c['rejected '+str(e)]+=1
            continue
        if b['code']in known:raise ValueError('duplicate zone '+b['code'])
        known.add(b['code'])
        yield b


def ready(office,a,b):
    path=name(office,a,b);m=path.with_suffix('.json')
    v=read(m)['spec']
    assert v['url']==requested(office,a,b)and sha(path)==v['sha']
    payload=gzip.decompress(path.read_bytes())
    assert v['original']==sha256(payload).hexdigest()
    return payload,v


def extract(office,a,b):
    payload,meta=ready(office,a,b)
    records=[];c=Counter();sites=defaultdict(set)
    stop=int(datetime.combine(coverage()[1],datetime.min.time(),tzinfo=timezone.utc).timestamp())
    for j,(fname,t,raw)in enumerate(entries(payload,office,a,b)):
        c['issues']+=1
        key=sha256(raw).hexdigest()
        for v in parse(office,t,raw,c):
            if v['available']>=stop:
                c['outside']+=1;continue
            c['included']+=1;c['central']+=int(v['central'])
            sites[v['code']].add(v['station'])
            records.append(v|dict(product=FAMILY+office,url=meta['url']+'#'+str(j),
                  file=fname,raw=key,received=timestamp(t)))
    assert c['issues']==meta['files']
    desc={k:sorted(v)for k,v in sites.items()}
    return records,dict(c),desc


def config():
    return dict(seed=SEED,code=sha(Path(__file__)),lag=BUFFER,bound=BOUND,source=NOTICE,
       pairs={k:list(v)for k,v in HEADERS.items()},labels=list(LABELS),scales=list(SCALE),
       deps=[sha(Path(v.__file__))for v in (value_zonebook,value_pointshelf,pfm)])


def where(office,a,b):
    tag=name(office,a,b).stem
    return CURRENT/(tag+'.json'),STORAGE/(tag+'.json.gz')


def ingest(office,a,b,cfg):
    receipt,dest=where(office,a,b)
    identity=sha(name(office,a,b).with_suffix('.json'))
    if not receipt.exists():
        start=monotonic()
        items,counts,regions=extract(office,a,b)
        raw=json.dumps(items,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False)
        save(dest,gzip.compress(raw.encode('ascii'),mtime=0,compresslevel=3))
        publish(receipt,dict(source=identity,code=digest(cfg),counts=counts,regions=regions,
                item=sha(dest),seconds=monotonic()-start,utc=utc()))
    r=read(receipt)
    assert r['code']==digest(cfg)and r['item']==sha(dest)and r['source']==identity
    return r


def audit():
    for o,a,b in all_parts():
        if a!=coverage()[0]:break
        records,c,s=extract(o,a,b)
        print(o,len(records),len(s),s.get(HEADERS[o][0]),c,flush=True)


def build(arrived=False):
    start=monotonic();cfg=config();files={}
    if not arrived:verified()
    stats={k:Counter()for k in OFFICES};places={k:set()for k in OFFICES}
    for o,a,b in all_parts():
        if not name(o,a,b).with_suffix('.json').exists():
            if arrived:break
            raise FileNotFoundError(name(o,a,b))
        receipt,dest=where(o,a,b)
        report=ingest(o,a,b,cfg);files[receipt.name]=sha(receipt)
        stats[o].update(report['counts']);places[o].update(report['regions'])
        if len(files)%15==0:print(utc(),len(files),b,round(monotonic()-start,1),flush=True)
    totals=[dict(office=o,**{k:stats[o][k]for k in ('issues','sections','included','central')},
             regions=len(places[o]))for o in OFFICES]
    print(utc(),len(files),totals,flush=True)
    if arrived:return
    if not DONE.exists():
        publish(DONE,dict(cfg=cfg,files=files,sources=sha(NOTE),coverage=table(DONE.with_suffix('.csv'),totals),
                stats={k:dict(v)for k,v in stats.items()},seconds=monotonic()-start,utc=utc()))
    a=read(DONE)
    assert a['cfg']==cfg and a['files']==files and a['sources']==sha(NOTE)
    assert a['coverage']==sha(DONE.with_suffix('.csv'))


def catalog(office):
    meta=read(DONE)
    assert meta['cfg']==config()and meta['sources']==sha(NOTE)
    for o,a,b in all_parts():
        if o!=office:continue
        proof,dest=where(o,a,b)
        assert meta['files'][proof.name]==sha(proof)and read(proof)['item']==sha(dest)
        for v in json.loads(gzip.decompress(dest.read_bytes())):
            assert signature(v['body'])==v['hash']and v['product']==FAMILY+o
            assert v['received']<=v['issued']and v['available']==v['issued']+BUFFER
            yield v


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('mode',choices=['audit','arrived','build'])
    mode=p.parse_args().mode
    if mode=='audit':audit()
    else:build(mode=='arrived')
