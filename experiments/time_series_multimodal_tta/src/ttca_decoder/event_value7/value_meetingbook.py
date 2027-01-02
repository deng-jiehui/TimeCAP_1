"""Append only missing passage vectors. Seven-day access retains per-clock publisher restrictions."""
from value_meetinggap import (np,Path,read,sha,SEED,SEEDS,TASKS,PATH,SHELF,INDEX,publish,table,utc,
     digest,ArgumentParser,monotonic,lru_cache,Counter,DAY,LIFE,TRAIN,info,FOUNDATION,original,eligible,
     attached,visible,SHORT,LONG,index,PROOF,INTAKE,SIGN)
from value_linebook import relevant,vi,storage,META,canonical,vectors as vector_library,text
from value_daylookup import (LATER,eligible as allowed,fetch,LIMIT_CHARS,article)
from value_meetingverify import corpus
import value_meetinggap,value_meetingverify,value_linebook,value_daylookup

MARK=PATH/'active.json'
NAME='meeting_text_passages'
VECTORS=META/(NAME+'.json')
PHASES=(FOUNDATION,LATER)


@lru_cache(1)
def offsets():
    return np.r_[0,np.cumsum([len(row['spans'])for row in corpus()])]


def covers(item_ids,limits):
    a=np.asarray(item_ids,int)
    if not a.size:return np.empty(0,int)
    order=limits[a];sizes=limits[a+1]-order
    result=np.arange(sizes.sum())+np.repeat(order-(sizes.cumsum()-sizes),sizes)
    return result.astype(int)


def expansions(t,s):
    z=info(t,s)
    out=[]
    for i,cut in enumerate(z['times']):
        if t not in allowed():
            out.append(dict(extra=[],short=[],long=[]));continue
        old=original(t,s,i)
        use=eligible(t,s,i,cut,LONG)
        narrow=max(DAY,int(z['end'][i]-z['start'][i]))
        assert narrow<=LIFE
        assert set(old.tolist())<=set(use.tolist())
        keep=set(old.tolist())
        extra=[int(x)for x in use if x not in keep]
        recent=attached(cut,narrow,corpus())
        extended=visible(corpus(),cut)
        assert set(recent)<=set(extended)
        assert np.all(index()['issued'][extra]<cut)
        assert all(corpus()[j]['published']<cut for j in extended)
        out.append(dict(extra=extra,short=recent, long=extended))
    return dict(ids=z['ids'].tolist(),slots=out)


def spec():
    return dict(source=sha(Path(__file__)),index=sha(INDEX),publishers=[sha(f)for f in (PROOF,INTAKE,SIGN)],
           dependencies=[sha(Path(m.__file__))for m in (value_meetinggap,value_meetingverify,
           value_linebook,value_daylookup)],periods=list(PHASES),seed=SEED,seeds=list(SEEDS),window=LIFE)


def register():
    tic=monotonic();cfg=spec()
    if not MARK.exists():
        d={};totals=[];extra=set();papers=set();h=index()
        for s in PHASES:
            d[s]={}
            for t in TASKS:
                a=expansions(t,s);d[s][t]=a;r=a['slots']
                for g in r:
                    papers.update(g['long'])
                    extra.update(g['extra'])
                totals.append(dict(period=s,task=t,n=len(r),**{k:sum(bool(x[k])for x in r)
                              for k in ('extra','short','long')}))
                print(utc(),dict(totals[-1]),flush=True)
        j=covers(sorted(extra),h['first'])
        known=set(relevant(TRAIN)[0].tolist())
        missing={}
        for i in j:
            k=int(h['key'][i])
            if k not in known:missing.setdefault(k,int(i))
        assert all(h['first'][k+1]>h['first'][k]for k in extra)
        added=covers(sorted(papers),offsets())
        publish(MARK,dict(cfg=cfg,rows=d,table=table(MARK.with_suffix('.csv'),totals),
            proof=digest(d),older=sorted(missing.values()),extra=len(extra),older_parts=len(j),papers=len(papers),
            spans=added.tolist(),seconds=monotonic()-tic,utc=utc()))
    return record()


@lru_cache(1)
def record():
    h=read(MARK)
    assert h['cfg']==spec()and h['table']==sha(MARK.with_suffix('.csv'))and h['proof']==digest(h['rows'])
    return h


def segment(i):
    h=offsets()
    assert 0<=i<h[-1]
    k=int(np.searchsorted(h,i,side='right')-1)
    g=corpus()[k]
    a,b=g['spans'][int(i-h[k])]
    return g,a,b


def body(i):
    g,a,b=segment(i)
    return canonical(g['body'][a:b])


def deliver(i):
    g,a,b=segment(i)
    text_=g['body']
    assert 0<=a<b<=len(text_)and b-a<=LIMIT_CHARS
    start=max(0,min(a-(LIMIT_CHARS-b+a)//2,len(text_)-LIMIT_CHARS))
    stop=min(len(text_),start+LIMIT_CHARS)
    assert start<=a<b<=stop
    return dict(ts=g['published'],issuer=g['issuer'],headline=g['title'],excerpt=text_[start:stop])


def inputs():
    h=record()
    for j in h['spans']:yield body(j)
    for j in h['older']:yield text(j)


def configuration():return dict(seed=SEED,model=vi.EMB.name,snapshot=sha(MARK),source=sha(Path(__file__)))


def encode(physical):
    assert physical in (0,1)
    # Physical RTX 3090 0/1 under CUDA_VISIBLE_DEVICES=2/3. The model loader checks card type and UUID.
    with storage():vi.ingest(NAME,inputs(),physical,configuration())


@lru_cache(1)
def matrices():
    d=record();v=fetch(NAME,inputs(),configuration())
    ref,m=vector_library(TRAIN)
    ext=[v[vi.signature(text(j))]for j in d['older']]
    if ext:
        ref=ref.copy();ref[index()['key'][d['older']]]=np.arange(len(ext))+len(m)
        m=np.concatenate([m,np.stack(ext)])
    x=np.stack([v[vi.signature(body(j))]for j in d['spans']])
    lookup=np.full(offsets()[-1],-1,int)
    lookup[d['spans']]=np.arange(len(x))
    return ref,m,lookup,x


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('prepare','encode'))
    p.add_argument('--physical',type=int,choices=[0,1])
    r=p.parse_args()
    assert (r.command=='encode')==(r.physical is not None)
    if r.command=='prepare':
        d=register()
        print({k:d[k]for k in ('papers','extra','older_parts')},len(d['spans']),len(d['older']),flush=True)
    else:encode(r.physical)
