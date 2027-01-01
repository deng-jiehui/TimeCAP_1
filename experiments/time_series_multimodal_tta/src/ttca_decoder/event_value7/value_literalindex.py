"""One literal OR request admits one fresh, time-verified passage. No global ranking statistics."""
from value_literals import (OUT,SEED,SEEDS,DAY,Path,TASKS,CACHE,SETUP,SPEC,read,utc,sha,digest,publish,
       table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,save_npz,data,stats,vote,training,
       signature,history,limit,controls,state,posterior,previous,ROOT,PRIVATE,LABEL,H,WIDTH,marker,
       normalized,open_archive,closing,re,frequency,CONTRACT,current,fixed,eligible,details,
       INDEX,PATTERN,BLIND,FRESHNESS,visible,elapsed,evidence,HOME,DEST,TREATMENTS,EVENTS,K,MAX_WORDS,
       LOOP,cases,pair,parse,written)
from value_leads import STOP
import value_dispatches,value_literals,value_leads

AUTO=('statistical','consistent','popular','question')
ALL=(*TREATMENTS,*AUTO)
COLUMNS=('body','title')
VIEWS=('rank','recent','heading')
STORAGE=HOME/'postings'
BITS=2**np.arange(K,dtype=np.uint8)
COUNT=np.array([i.bit_count()for i in range(2**K)],np.uint8)


def automatic(t,a,b,goal,v):
    base=evidence()[t]['out']
    if v=='question':
        txt=SPEC[t]['classes'][b]+' '+SPEC[t]['question']
        words=[q for q in re.findall(PATTERN,txt.lower())if q not in STOP]
        terms=tuple(dict.fromkeys(words))[:K]
    else:
        rows=base['incidence'if v=='popular'else 'settled'][str(b)]
        if v=='consistent':rows=sorted(rows,key=lambda r:not r['consistent'])
        at=list(EVENTS).index(goal)*K
        terms=tuple(r['text']for r in rows[at:at+K])
    return ('search',terms)if terms else ('empty',())


@lru_cache(7)
def menu(t):
    all_=[]
    for a,b in cases(t):
        for goal in EVENTS:
            k=pair(a,b)+'/'+goal
            for method in ALL:
                status,terms=(parse(written()[t][k][method])if method in TREATMENTS else automatic(t,a,b,goal,method))
                all_.append(dict(first=a,second=b,goal=goal,method=method,flag=status,terms=list(terms)))
    return all_


def lookup(db,phrase,column):
    if column not in COLUMNS or not re.fullmatch('[a-z]{1,24}(?: [a-z]{1,24}){0,3}',phrase):
        raise ValueError('search must be a literal phrase')
    request=column+' : "'+phrase+'"'
    result=db.execute('SELECT rowid FROM articles WHERE articles MATCH ? ORDER BY rowid',(request,))
    return np.fromiter((v[0]for v in result),dtype=np.int32)


def postings(kind,terms):
    # The inverted list only accelerates the exact string test. No frequency from a later day is used.
    with closing(open_archive(kind))as db:
        return {key:tuple(lookup(db,key,c)for c in COLUMNS)for key in sorted(terms)}


def choose(rows,clock,bits,newest):
    # rows are ordered by publication time, with document hash/order and passage offsets as tie-breakers.
    count=COUNT[bits]
    if newest:count=(count!=0).astype(int)
    i=int(count.argmax())
    return (int(rows[i]),int(bits[i]))if count[i]and clock[i]>0 else (-1,0)


def fastsearch(groups,clock,signals,presentation):
    # All groups have been intersected with eligible article IDs before local ranking.
    ptr=np.cumsum([0]+[len(g)for g in groups])
    rows=np.concatenate(groups)
    which=np.repeat(np.arange(len(groups)),np.diff(ptr))
    assert rows.size and np.all(clock[rows]>0)
    keep=signals[rows]
    scores=COUNT[keep]if presentation!='recent'else (keep>0).astype(np.uint8)
    best=np.zeros(len(groups),np.uint8)
    np.maximum.at(best,which,scores)
    position=np.full(len(groups),len(rows),np.int64)
    idx=np.flatnonzero((scores>0)&(scores==best[which]))
    np.minimum.at(position,which[idx],idx)
    actual=np.minimum(position,len(rows)-1)
    return np.where(best>0,rows[actual],-1),np.where(best>0,keep[actual],0).astype(np.uint8)


def options(t,kind):
    u=data(t);take=np.flatnonzero(u['source']!='support')
    z={k:u[k][take]for k in ('ids','times','start','end')};z['ix']=take
    m=details(kind)
    selected=list(visible(t,z,kind))
    groups=[]
    for rows,cut in zip(selected,z['times'],strict=True):
        assert np.all(m['ts'][rows]<cut)
        order=np.lexsort((rows,m['part'][rows],-m['ts'][rows]))
        groups.append(rows[order])
    return z,groups


def scan(t,kind,index,items):
    z,r=options(t,kind)
    n=len(r);p=len(items);v=len(VIEWS)
    x=np.full((v,n,p),-1,np.int32)
    h=np.zeros((v,n,p),np.uint8);titles=np.zeros((n,p),np.uint8)
    time=details(kind)['ts']
    if any(len(q)for q in r):
        previous_={}
        for j,k in enumerate(items):
            q=tuple(k['terms'])
            if not q:continue
            if q in previous_:
                p_=previous_[q]
                for a in (x,h,titles):a[...,j]=a[...,p_]
                continue
            previous_[q]=j
            hits=np.zeros((len(COLUMNS),len(time)),np.uint8)
            for f,word in enumerate(q):
                for row,match in enumerate(index[word]):
                    hits[row,match]|=BITS[f]
            for i,view in enumerate(VIEWS):
                x[i,:,j],h[i,:,j]=fastsearch(r,time,hits[int(view=='heading')],view)
            titles[:,j]=hits[1,x[0,:,j].clip(min=0)]
    stamp=time[np.maximum(x,0)]
    assert np.all(stamp<z['times'][None,:,None])
    assert np.array_equal(x>=0,h>0)and np.array_equal(x<0,stamp==0)
    out=dict(ids=z['ids'],ix=z['ix'],idx=x,bits=h,heading=titles,stamp=stamp,
             row_count=np.array(list(map(len,r))))
    return out


def marker_(name):return STORAGE/name/'complete.json'


def setup(kind):
    return dict(code=sha(Path(__file__)),seed=SEED,queries=sha(DEST),database=sha(marker(kind)),
        names=list(ALL),choices=list(VIEWS),terms=K,time=FRESHNESS,kind=kind,
        dependencies=[sha(Path(m.__file__))for m in (value_dispatches,value_literals,value_leads)])


def build(name=LABEL,source=menu,kind=LABEL,spec=None):
    f=marker_(name);tic=monotonic()
    if spec is None:spec=setup(kind)
    if f.exists():
        assert read(f)['cfg']==spec
        for t in TASKS:load(t,name)
        return
    assert not (OUT/'frozen.json').is_file()
    files={}
    missing=[t for t in TASKS if not (f.parent/(t+'.json')).exists()]
    terms={q for t in missing for r in source(t)for q in r['terms']}
    index=postings(kind,terms)
    stats_=[]
    for t in TASKS:
        q=f.parent/(t+'.json');p=q.with_suffix('.npz')
        items=source(t)
        if not q.exists():
            start=monotonic()
            d=scan(t,kind,index,items)
            counts=np.sum(d['idx'][0]>=0,axis=0)
            rows=[dict(task=t,j=j,source=r['method'],purpose=r['goal'],first=r['first'],second=r['second'],
                     status=r['flag'],matches=int(counts[j]),terms=', '.join(r['terms']))for j,r in enumerate(items)]
            if not p.exists():save_npz(p,**d)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k,u in d.items():np.testing.assert_array_equal(src[k],u)
            publish(q,dict(cfg=spec,menu=items,hash=sha(p),rows=rows,seconds=monotonic()-start,utc=utc()))
        meta=read(q)
        assert meta['cfg']==spec and meta['menu']==items and sha(p)==meta['hash']
        files[t]=sha(q)
        stats_+=meta['rows']
        print(utc(),t,len(items),round(monotonic()-tic,1))
    publish(f,dict(cfg=spec,files=files,table=table(f.with_suffix('.csv'),stats_),seconds=monotonic()-tic,utc=utc()))


@lru_cache(32)
def load(t,name=LABEL):
    f=marker_(name);q=f.parent/(t+'.json');p=q.with_suffix('.npz')
    a=read(f);m=read(q)
    assert a['cfg']==m['cfg']and sha(q)==a['files'][t]and m['hash']==sha(p)
    if name==LABEL:assert a['cfg']==setup(name)
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    z=data(t);ix=d['ix']
    np.testing.assert_array_equal(z['ids'][ix],d['ids'])
    assert np.all(d['stamp']<z['times'][ix][None,:,None])
    return d,m['menu']


def material(t,index,name=LABEL):
    d,m=load(t,name)
    at=np.searchsorted(d['ix'],index)
    np.testing.assert_array_equal(d['ix'][at],index)
    return dict(idx=d['idx'][:,at],bits=d['bits'][:,at],stamp=d['stamp'][:,at],
                heading=d['heading'][at],row_count=d['row_count'][at]),m


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()
