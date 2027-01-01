"""Additional publications in the common one-passage archive. No target labels or retrieval rewards here."""
from value_publications import (PUBLIC,CACHE,OUT,PARTS,TASKS,Path,np,utc,monotonic,SEED,sha,read,
                digest,publish,save,table,lru_cache,ArgumentParser,Counter,defaultdict,signature,
                permitted as earlier,MARK as BASE,listing,short,REGIONS,stamp,locations,json,gzip,
                split,limit,vector_text,META,storage,vi,NUMBER,INDEX as VECTORS,DAY)
from value_footprint import (SITES,NAME as QPF,observed,names as mapfile,WORDING)
from value_weeklyclaims import REPORT as CLINICAL
from value_economy import LOCKED as ECONOMIC,CATALOG
from value_publisher import MARK as PUBLISHER,CATALOG as ORIGINALS
from value_calendar import BUNDLE as LABOR,RECEIPT as ANNOUNCEMENTS
from value_windowfeed import get,index,DRIFT
from value_brief import brief,overlaps
from value_archive import split_body
from datetime import datetime,timezone
import value_publications,value_literal,value_brief,value_footprint,value_economy

ROOT=PUBLIC/'as_released'
MARK=ROOT/'complete.json'
BOOK=CACHE/'releases-v3.json.gz'
TAG='editions_v3'
INDEX=META/(TAG+'.json')
POLICY=dict(max_passage=1500,calls=1,bulletin='observed before issue or explicitly announced',
    old='use calendar text, never a later report',qpf='only for exact printed validity')


def series(r,region):
    z=get(r['task'],'transport',DRIFT)
    if z is None:return
    j=r['i']
    time=int(z['times'][j,1])
    if not (0<time<r['cut']):return
    names=z['terms'].tolist()
    x=z['values'][j,1]
    if not np.isfinite(x).all():return
    assert time==r['cut']-600
    uid=REGIONS[region]+' regional radar rain motion and near-term precipitation estimates'
    url='https://iem.weather.im/archive/data/'
    marks=[datetime.fromtimestamp(r['cut']-offset*60,timezone.utc).strftime('%Y/%m/%d/GIS/uscomp/n0r_%Y%m%d%H%M.png')
                 for offset in (150,30)]
    text=('N0R radar observations ending '+stamp(r['cut']-1800)+'. Two-hour motion extrapolation, '
       'half intervals, echo strength discounted by tracking quality. Not observed future rain. '+
       '. '.join(k+': '+short(v)for k,v in zip(names,x))+'.')
    card=listing('IEM N0R','echo',uid,text,time,url+marks[1],names,x,DRIFT,region)
    card.pop('uid')
    card.update(other=url+marks[0])
    yield dict(card,uid=digest(card))


def areal(r,region):
    delta=r['start']-r['cut']
    assert delta in (0,DAY)
    h=1+delta//DAY
    product=observed('daily'if h==1 else 'deferred').get((r['start'],h))
    if not product:return
    start,end=product['validity']
    if not (r['start']==start and r['end']==end):return
    assert product['ts']<r['cut']
    city=REGIONS[region]
    j=list(SITES).index(city)
    x=product['values'][j]
    title=city+' regional rainfall and snow water equivalent outlook, 24-hour QPF'
    label=('Forecast, not rain observations. Area fractions include liquid and frozen precipitation. '
           'Issued '+stamp(product['issued'])+'. Valid '+stamp(start)+' to '+stamp(end)+' UTC. ')
    msg=label+'. '.join(k+': '+short(v)for k,v in zip(WORDING,x))+'.'
    yield listing('NOAA Weather Prediction Center','areal',title,msg,product['ts'],product['url'],
         WORDING,x,QPF,region,(start,end))


@lru_cache(1)
def wires():
    assert read(ECONOMIC)['sha']==sha(CATALOG)and read(ANNOUNCEMENTS)['hash']==sha(LABOR)
    values=json.loads(gzip.decompress(CATALOG.read_bytes()))
    assert read(PUBLISHER)['sha']==sha(ORIGINALS)
    originals=json.loads(gzip.decompress(ORIGINALS.read_bytes()))
    assert not set(values)&set(originals)
    values.update(originals)
    later=json.loads(gzip.decompress(LABOR.read_bytes()))
    full={};dated={}
    for key,d in sorted({**values,**later}.items()):
        if d['issuer']not in ('BLS','BEA','FOMC'):continue
        assert d['content']==signature(d['body'])
        stream='economic'
        story=dict(d,origin='published statement',stream=stream,uid=key,ranges=list(split_body(d['body'])))
        full[key]=story
        if d['issuer']=='BEA'and d['spans']:
            dated[key]=dict(d,uid=key,stream='announced')
    return full,dated


def prepared(r):
    regional=set(locations(r['task']))&set(REGIONS)
    if regional:
        region,=regional
        yield from series(r,region)
        yield from areal(r,region)
    time=limit(r)
    full,schedule=wires()
    for d in full.values():
        if max(time,r['cut']-14*DAY)<=d['ts']<r['cut']:yield d
    for d in schedule.values():
        if d['ts']>=r['cut']:continue
        # Quote the prior announcement itself, even when that original was issued several weeks ago.
        if any(overlaps(r,s)for s in d['spans']):
            candidate=brief(r,d)
            if candidate:yield candidate


def spec():
    return dict(prior=sha(BASE),radar=sha(index('transport')),clinical=sha(CLINICAL),economic=sha(ECONOMIC),
           calendar=sha(ANNOUNCEMENTS),publication=sha(PUBLISHER),cartography=[sha(mapfile(k))for k in ('daily','deferred')],
           docs=[sha(Path(m.__file__)) for m in (value_literal,value_brief,value_footprint,value_economy)],
           code=sha(Path(__file__)),limits=POLICY,seed=SEED)


def validate(r,doc):
    assert 0<doc['ts']<r['cut']<=r['start']<r['end']
    assert doc['content']==signature(doc['body'])
    if doc.get('origin')=='published statement':
        assert doc['stream']=='economic' and doc['ts']>=limit(r)
        assert doc['uid'] in wires()[0] and doc['content']==wires()[0][doc['uid']]['content']
    else:assert earlier(r,doc)
    if doc['stream']in ('areal','echo')and doc.get('origin')==NUMBER:
        assert doc['region']in locations(r['task']) and len(doc['ranges'])==1
        if doc['stream']=='areal':
            assert tuple(doc['validity'])==(r['start'],r['end'])
            # Same literal token test as existing compact reports. No raw raster values to the reader.
            value_literal.literal(dict(doc,stream='echo'))
        else:value_literal.literal(doc)
    return True


def build():
    begin=monotonic()
    cfg=spec()
    if MARK.exists():
        assert read(MARK)['spec']==cfg and read(MARK)['file']==sha(BOOK)
        return
    assert not (OUT/'frozen.json').exists()
    old=value_publications.database()
    extra={};items={};frequencies=defaultdict(Counter)
    for uid,r in old['views'].items():
        known={old['docs'][key]['content'] for key in r['items']}
        include=[]
        for d in prepared(r):
            key=d['uid']
            if d['content']in known:continue
            assert key not in old['docs']
            assert validate(r,d)and all(0<=lo<hi<=len(d['body'])and hi-lo<=1500 for lo,hi in d['ranges'])
            assert d==extra.setdefault(key,d)
            known.add(d['content'])
            include.append(key)
            frequencies[r['task'],r['part']][d['stream']]+=1
        items[uid]=include
    save(BOOK,gzip.compress(json.dumps(dict(docs=extra,items=items),sort_keys=True,allow_nan=False).encode(),mtime=0))
    sizes=[dict(task=t,stage=part,source=key,exposures=n)for (t,part),count in frequencies.items()for key,n in count.items()]
    counts=Counter(d['stream'] for d in extra.values())
    print(utc(),len(items),len(old['docs']),len(extra),dict(counts))
    publish(MARK,dict(spec=cfg,file=sha(BOOK),summary=table(ROOT/'coverage.csv',sizes),
              additions=dict(counts),n=len(items),utc=utc(),seconds=monotonic()-begin))


@lru_cache(1)
def supplement():
    f=read(MARK)
    assert f['spec']==spec() and f['file']==sha(BOOK)
    return json.loads(gzip.decompress(BOOK.read_bytes()))


@lru_cache(1)
def database():
    extra=supplement()
    main=value_publications.database()
    all_={**main['docs'],**extra['docs']}
    assert len(all_)==len(main['docs'])+len(extra['docs'])
    views={}
    for uid,r in main['views'].items():
        records=extra['items'][uid]
        for key in records:validate(r,all_[key])
        views[uid]=dict(r,items=[*r['items'],*records])
    return dict(docs=all_,views=views)


def additions():
    for d in supplement()['docs'].values():
        for j in range(len(d['ranges'])):yield vector_text(d,j)


def settings():return dict(archive=sha(MARK),base=sha(VECTORS),code=sha(Path(__file__)))


def embed(physical):
    assert physical in (0,1)
    with storage():vi.ingest(TAG,additions(),physical,settings())


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=('build','embed'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.action=='build':build()
    else:embed(a.physical)
