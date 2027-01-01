"""Time-qualified literal retrieval and same words without a validity preference."""
from value_exceptional import (OUT,SEED,SEEDS,DAY,Path,TASKS,CACHE,SETUP,SPEC,read,utc,sha,digest,publish,
       table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,save_npz,data,stats,vote,training,
       signature,history,limit,controls,state,posterior,previous,ROOT,PRIVATE,LABEL,H,WIDTH,marker,
       normalized,open_archive,closing,re,frequency,CONTRACT,current,fixed,eligible,details,
       INDEX,PATTERN,BLIND,FRESHNESS,visible,elapsed,evidence,HOME,DEST,TREATMENTS,EVENTS,K,MAX_WORDS,
       LOOP,cases,pair,parse,write,request,w,REVISION,SYSTEM,LIMIT,verify,TYPED,ROOT_,LEX,NOTE,MIX,
       DUTY,LITERAL,menu,local)
from value_literalindex import (VIEWS,COUNT,BITS,COLUMNS,fastsearch,postings,marker_,material,load)
import value_exceptional,value_literalindex

TIGHT='targeted'
UNRESTRICTED='broad'
RANGE=(TIGHT,UNRESTRICTED)


def ordered(t,z,kind,scope):
    meta=details(kind);rows=[]
    for ids,cut in zip(local(t,z,kind,scope==UNRESTRICTED),z['times'],strict=True):
        assert np.all(meta['ts'][ids]<cut)
        rank=np.lexsort((ids,meta['part'][ids],-meta['ts'][ids]))
        rows.append(ids[rank])
    return rows


def scan(t,kind,scope,index,items):
    u=data(t);ix=np.flatnonzero(u['source']!='support')
    z=dict(ids=u['ids'][ix],ix=ix,times=u['times'][ix])
    r=ordered(t,z,kind,scope)
    time=details(kind)['ts']
    n,m=len(ix),len(items)
    best=np.full((len(VIEWS),n,m),-1,np.int32)
    words=np.zeros_like(best,dtype=np.uint8);titles=np.zeros((n,m),np.uint8)
    prev={}
    if any(len(q)for q in r):
        for j,row in enumerate(items):
            query=tuple(row['terms'])
            if not query:continue
            if query in prev:
                for a in (best,words,titles):a[...,j]=a[...,prev[query]]
                continue
            prev[query]=j
            hits=np.zeros((len(COLUMNS),len(time)),np.uint8)
            for f,text in enumerate(query):
                for row_,ids in enumerate(index[text]):hits[row_,ids]|=BITS[f]
            for i,view in enumerate(VIEWS):
                best[i,:,j],words[i,:,j]=fastsearch(r,time,hits[int(view=='heading')],view)
            titles[:,j]=hits[1,best[0,:,j].clip(min=0)]
    stamp=time[np.maximum(best,0)]
    assert np.all(stamp<z['times'][None,:,None])
    assert np.array_equal(best>=0,words>0)and np.array_equal(best<0,stamp==0)
    return dict(ids=z['ids'],ix=ix,idx=best,bits=words,heading=titles,stamp=stamp,row_count=np.array(list(map(len,r))))


def build(name,scope,kind=LABEL,source=menu,info=NOTE):
    cfg=dict(code=sha(Path(__file__)),database=sha(marker(kind)),scope=scope,material=kind,terms=sha(info),
         alignment=list(TYPED),seed=SEED,views=list(VIEWS),clock=sha(SETUP),
         helpers=[sha(Path(m.__file__))for m in (value_exceptional,value_literalindex)])
    tic=monotonic();f=marker_(name)
    if f.exists():
        assert read(f)['cfg']==cfg
        for t in TASKS:load(t,name)
        return
    assert not (OUT/'frozen.json').is_file()
    pending=[t for t in TASKS if not(f.parent/(t+'.json')).exists()]
    terms={x for t in pending for d in source(t)for x in d['terms']}
    index=postings(kind,terms)
    all_={};rows=[]
    for t in TASKS:
        q=f.parent/(t+'.json');p=q.with_suffix('.npz');items=source(t)
        if not q.exists():
            start=monotonic();d=scan(t,kind,scope,index,items)
            counts=(d['idx'][0]>=0).sum(0)
            stats_=[dict(task=t,j=j,method=r['method'],purpose=r['goal'],first=r['first'],second=r['second'],
                status=r['flag'],matches=int(counts[j]),terms=', '.join(r['terms']))for j,r in enumerate(items)]
            if not p.exists():save_npz(p,**d)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k,v in d.items():np.testing.assert_array_equal(src[k],v)
            publish(q,dict(cfg=cfg,hash=sha(p),menu=items,rows=stats_,seconds=monotonic()-start,utc=utc()))
        meta=read(q)
        assert meta['cfg']==cfg and meta['menu']==items and meta['hash']==sha(p)
        all_[t]=sha(q);rows+=meta['rows']
    publish(f,dict(cfg=cfg,files=all_,table=table(f.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))
    print(utc(),name,len(rows),round(monotonic()-tic,2))


if __name__=='__main__':
    p=ArgumentParser()
    a=p.parse_args()
    for n in RANGE:
        build(n,n)
