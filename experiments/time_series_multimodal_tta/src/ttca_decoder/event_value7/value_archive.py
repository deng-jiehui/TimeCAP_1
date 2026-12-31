"""As-of snapshot shared by all competitors. No labels, relevance shortcuts, or policy scores."""
from value_data import (OUT,CACHE,SETUP,TASKS,PARTS,DAY,targets,data,old,Path,sha,read,table,
       Counter,defaultdict,digest,publish,monotonic,utc,lru_cache)
from replay_archive import (sources,signature,split_body,file_at,locations,scope,allowed,RAW as PRIOR)
from value_sources import save
import value_local as local
from bisect import bisect_right
import json,gzip,os
from fcntl import LOCK_EX,LOCK_NB,flock

BUNDLE=CACHE/'archive.json.gz'
MARK=OUT/'archive/complete.json'
ADDITIONS=('flu','flu_extra','flu_print','flu_web','monetary')
EXTRA={'CDC':'flu','BOJ':'monetary'}
LATEST={'zone','taf'}
LIFETIME=14*DAY


def attachments():
    yield from json.loads(gzip.decompress(local.BUNDLE.read_bytes())).values()
    for label in ADDITIONS:
        path=CACHE/'editions'/(label+'.json.gz')
        meta=read(path.with_suffix('.manifest'))
        assert meta['digest']==sha(path)
        for d in json.loads(gzip.decompress(path.read_bytes())).values():
            d['stream']=EXTRA[d['issuer']]
            yield dict(d,uid=digest([d['ts'],d['content'],d['url']]))


def location(doc):
    if 'region' in doc:return frozenset((doc['region'],))
    return scope(doc)


def life(doc):
    return 12*3600 if doc['stream'] in LATEST else file_at(doc)


def admit(r,d):
    # Administrative expiration and supersession are checked at decision time only.
    ts=r['cut']
    if not 0<ts-d['ts']<=life(d):return False
    if d.get('expires',ts+1)<=ts or d.get('next',ts)<ts:return False
    if not allowed(locations(r['task']),location(d)):return False
    if d['stream']=='zone':
        if not any(a['start']<r['end'] and a['end']>r['start'] for a in d['spans']):return False
    return True


def parents():
    return dict(inputs=sha(SETUP),local=sha(local.MARK),original=sha(PRIOR),additional={
        k:sha(CACHE/'editions'/(k+'.json.manifest')) for k in ADDITIONS},source=sha(Path(__file__)))


def build():
    if MARK.exists():
        rec=read(MARK)
        assert rec['parents']==parents() and rec['hash']==sha(BUNDLE)
        print(rec['counts'])
        return
    assert read(local.MARK)['hash']==sha(local.BUNDLE)
    start=monotonic()
    views={};docs={};windows=defaultdict(list);skips=Counter()
    for stage in PARTS:
        for t,i in targets(stage):
            z=data(t);uid=str(z['ids'][i])
            assert uid not in views
            cut=int(z['times'][i])
            views[uid]=dict(id=uid,i=i,task=t,part=stage,cut=cut,start=int(z['start'][i]),
                             end=int(z['end'][i]),items=[])
            windows[t].append((cut,uid))
    for lst in windows.values():lst.sort()
    def insert(doc,kind):
        ts=doc['ts']
        horizon=life(doc)
        ok=location(doc)
        q=doc['uid']
        for t,calendar in windows.items():
            if ts+horizon<calendar[0][0] or ts>=calendar[-1][0]:continue
            if not allowed(locations(t),ok):continue
            left=bisect_right(calendar,ts,key=lambda x:x[0])
            right=bisect_right(calendar,ts+horizon,key=lambda x:x[0])
            for r in range(left,right):
                view=views[calendar[r][1]]
                if not admit(view,doc):
                    skips[doc['stream']]+=1
                    continue
                if q not in docs:
                    assert doc['content']==signature(doc['body'])
                    spans=list(split_body(doc['body']))
                    assert spans[0][0]==0 and spans[-1][1]==len(doc['body'])
                    docs[q]=dict(doc,origin=kind,ranges=spans)
                else:assert docs[q]['content']==doc['content'] and docs[q]['ts']==ts
                view['items'].append(q)
    for d in sources():insert(d,'prior')
    print(utc(),'prior',len(docs))
    for d in attachments():insert(d,'added')
    used=set();summary=defaultdict(Counter)
    for record in views.values():
        keys=sorted(record['items'],key=lambda q:(-docs[q]['ts'],q))
        values=[];seen=set()
        for q in keys:
            h=docs[q]['content']
            if h in seen:continue
            seen.add(h)
            used.add(q)
            values.append(q)
        record['items']=values
        info=summary[record['part'],record['task']]
        info['n']+=1
        info['candidates']+=len(values)
        info['nonempty']+=int(bool(values))
        info['added']+=int(any(docs[k]['origin']=='added' for k in values))
        info['prior']+=int(any(docs[k]['origin']=='prior' for k in values))
        for stream in ('zone','taf','monetary','flu','statement','news','discussion'):
            info[stream]+=int(any(docs[k]['stream']==stream for k in values))
    docs={k:d for k,d in docs.items()if k in used}
    stats=[dict(stage=part,task=t,**summary[part,t])for part in PARTS for t in TASKS]
    counts=dict(records=len(views),docs=len(docs),passages=sum(len(d['ranges'])for d in docs.values()),
         streams=dict(Counter(d['stream']for d in docs.values())),skipped=dict(skips))
    print(utc(),counts)
    raw=json.dumps(dict(views=views,docs=docs),sort_keys=True,ensure_ascii=False).encode()
    save(BUNDLE,gzip.compress(raw,compresslevel=3,mtime=0))
    report=MARK.parent/'coverage.csv'
    if not report.exists():table(report,stats)
    publish(MARK,dict(counts=counts,parents=parents(),coverage=sha(report),
            hash=sha(BUNDLE),utc=utc(),seconds=monotonic()-start))


@lru_cache(None)
def archive():
    m=read(MARK)
    assert sha(BUNDLE)==m['hash']
    db=json.loads(gzip.decompress(BUNDLE.read_bytes()))
    assert len(db['views'])==m['counts']['records'] and len(db['docs'])==m['counts']['docs']
    return db


if __name__=='__main__':
    with (CACHE/'archive.lock').open('a+') as fp:
        flock(fp,LOCK_EX|LOCK_NB)
        build()
