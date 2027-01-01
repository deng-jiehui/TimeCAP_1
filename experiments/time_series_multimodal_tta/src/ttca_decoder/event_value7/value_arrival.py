"""A read-only extension by relative lead time. An adjacent forecast is never relabelled as a later one."""
from value_bundles import (TASKS,SPEC,SEED,SEEDS,SETUP,OUT,CACHE,DAY,data,save_npz,read,sha,Path,utc,
    publish,table,monotonic,digest,json,gzip,defaultdict,Counter,ArgumentParser,np,lru_cache,NOTE,
    frames,library,reprint,parse,signature,save,GUIDANCE,WEATHER,PUBLIC,QUOTE,SCHEMAS,CYCLES,manifest)
from value_sequences import guidance,target
from copy import deepcopy
import value_bundles,value_sequences,value_bulletin

ROOT=OUT/'discovery'/'arrival'
MARK=ROOT/'additional.json'
ARCHIVE=CACHE/'sequence'/'relative.json.gz'


def bounds(phase,start,end,clock):
    assert clock<=start<end
    if phase=='from_now':return int(clock),int(clock+end-start)
    if phase=='nominal':return int(start),int(end)
    raise ValueError(phase)


def settings():
    return dict(program=sha(Path(__file__)),parents=[sha(Path(m.__file__))for m in
           (value_bundles,value_sequences,value_bulletin)],issued=[sha(manifest(c))for c in CYCLES],
           previous=sha(NOTE),clock=sha(SETUP),seed=SEED,limit=1500)


def append(t,store,by_id):
    z=data(t);catalogue=library()
    areas=target(dict(task=t))
    events=Counter()
    for i,uid in enumerate(z['ids']):
        if z['source'][i]=='support':continue
        at=int(z['times'][i])
        a,b=bounds('from_now',z['start'][i],z['end'][i],at)
        prior=[catalogue['entries'][k]for k in catalogue['offers'].get(uid,())
                  if catalogue['entries'][k]['channel']==GUIDANCE]
        if a==z['start'][i]:
            events['original']+=len(prior)
            continue
        if not areas:continue
        assert not prior and int(z['start'][i])==b and b-a==DAY
        events['earlier_window']+=1
        keys=[]
        for region in areas:
            for d in guidance(region,at,a,b):
                assert d['ts']<at and tuple(d['validity'])==(a,b)
                q=reprint(d)
                assert d['ts']==q['ts'] and q['url']==d['url']
                q.update(interval=[a,b],role='preceding interval',cites=d['references'])
                key=digest(q)
                assert store.setdefault(key,q)==q
                keys.append(key)
        if keys:
            events['returned']+=1
            events['receipts']+=len(keys)
            by_id[str(uid)]=keys
    return dict(task=t,**{k:events[k] for k in ('original','earlier_window','returned','receipts')})


def build():
    tick=monotonic();cfg=settings()
    if MARK.is_file():
        archive()
        return
    assert not (OUT/'frozen.json').is_file()
    store={};by_id={}
    receipts=[]
    for t in TASKS:
        receipts.append(append(t,store,by_id))
        print(utc(),receipts[-1],round(monotonic()-tick,1))
    summary=dict(added=len(store),ids=len(by_id))
    doc=json.dumps(dict(entries=store,offers=by_id),sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    if ARCHIVE.is_file():assert gzip.decompress(ARCHIVE.read_bytes())==doc
    else:save(ARCHIVE,gzip.compress(doc,compresslevel=5,mtime=0))
    publish(MARK,dict(cfg=cfg,archive=sha(ARCHIVE),rows=table(MARK.with_suffix('.csv'),receipts),
                  summary=summary,utc=utc(),seconds=monotonic()-tick))


@lru_cache(1)
def archive():
    meta=read(MARK)
    assert meta['cfg']==settings() and meta['archive']==sha(ARCHIVE)
    return json.loads(gzip.decompress(ARCHIVE.read_bytes()))


@lru_cache(14)
def reports(t,phase):
    old=frames(t)
    if phase=='nominal':return old
    assert phase=='from_now'
    z=data(t);added=archive();updated={}
    by_id=added['offers']
    for i,uid in enumerate(z['ids']):
        for key in by_id.get(uid,()):
            r=added['entries'][key]
            assert r['hash']==signature(r['body']) and key==digest(r)
            assert r['ts']<z['times'][i] and r['interval']==[z['times'][i],z['start'][i]]
            group=(r['channel'],r['issuer'],r['title'])
            assert group in old
            if group not in updated:updated[group]=deepcopy(old[group])
            x=updated[group]
            assert x['time'][i]==0 and not x['keys'][i]
            fields=parse(r['body'])
            assert set(fields)==set(x['x'])and len(key)==64
            x['keys'][i]=key
            assert x['keys'][i]==key
            x['time'][i]=r['ts'];x['inside'][i,:]=True
            for k,a in fields.items():x['x'][k][i,:]=a
    return old|updated


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()
    for t in TASKS:reports(t,'from_now')
