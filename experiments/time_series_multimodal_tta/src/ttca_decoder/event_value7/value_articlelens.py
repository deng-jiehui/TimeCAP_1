"""Unit-level co-mentions and a negative control that preserves both posting-list margins."""
from value_articleunits import (np,Path,SEED,SEEDS,OUT,TASKS,ArgumentParser,read,sha,publish,table,utc,
    monotonic,write_file,CLOSE,mark,result,pick,strict,train,new_prior,forecast,INVENTORY,side,REFERENCE,
    NAMES,PROVIDERS,desk,observed,BASES,OPEN,market,mandate,requested,FULL,SAME,SAME_SEM,SAME_STAT,
    BROAD,FORCE,NO_AUTO,REDACT,NOBROADCAST,ROOT,MEAN,PRIMARY,PRIOR,freeze,review_calibration,
    pairs,evaluate,past,ORIGINAL,trade,receipt,WIRE,REGIMES,ALLOWED,DATA,LABEL,load,files,vocabulary,
    PUBLISHED,TALK,HOME,HALF,readback,DAY,archive,portions,verify,catalog,HOURS,
    csr_matrix,lru_cache,defaultdict,Counter)
from value_articlerole import finish,MARK
from value_clippingtrade import partition,select
from value_clippingdesk import counts
from value_clippingstudy import sliced,read_signal
from value_duelread import collect
import value_articlerole,value_articleunits,value_clippingstudy

STRATA=(1,2,4,8,16,32,64)
ANY='mention'
TWO='two'
WHOLE='all_words'
JOINT='joint'
MAIN='head'
REST='other'
SHIFT='rotate'
EXPECTED='expected'
IDF='specific'
SCORE='extra'
MASS='mass'
EACH='distributed'
KEYS=(ANY,TWO,WHOLE,MAIN,REST,JOINT,IDF,SHIFT,EXPECTED,SCORE,MASS,EACH)
NUMERIC=(EXPECTED,SCORE)
CHECK=LABEL/'diagnosis_units.json'


def spread(seq,first,end):
    return np.searchsorted(seq,end)-np.searchsorted(seq,first)


def intersect(group,seq):
    if len(group)==0:return seq[:0]
    i=np.searchsorted(group,seq)
    return seq[(i<len(group))&(group[i.clip(max=len(group)-1)]==seq)]


def randomized(first,end,original,other,strata):
    # Derange the first role by half a stratum; retain both marginal counts exactly.
    # Singleton strata are fixed. The bins proxy length with indexed vocabulary breadth.
    exp=np.zeros(len(first));control=np.zeros(len(first),int);var=exp.copy()
    for group in strata:
        if not len(group):continue
        a=intersect(group,original)
        if not len(a):continue
        b=intersect(group,other)
        if not len(b):continue
        n=spread(group,first,end);h=spread(a,first,end);v=spread(b,first,end)
        m=h*v/np.maximum(n,1)
        exp+=m
        var+=m*(n-h)*(n-v)/np.maximum(n,1)/np.maximum(n-1,1)
        use=np.flatnonzero((h>0)&(v>0))
        if not len(use):continue
        lo=first[use]
        start=np.searchsorted(a,lo);offset=np.searchsorted(group,lo)
        counts=h[use];total=counts.sum()
        pos=np.repeat(np.arange(len(use)),counts)
        source=a[np.arange(total)+np.repeat(start-(counts.cumsum()-counts),counts)]
        local=np.searchsorted(group,source)-offset[pos]
        extent=n[use][pos]
        assert np.all((local>=0)&(local<extent))
        target=group[offset[pos]+(local+extent//2)%extent]
        assert np.all((first[use][pos]<=target)&(target<end[use][pos]))
        ix=np.searchsorted(b,target)
        hits=(ix<len(b))&(b[ix.clip(max=len(b)-1)]==target)
        control[use]+=np.bincount(pos[hits],minlength=len(use))
    return exp,var,control


def relation(postings,head,specific,first,end,strata):
    assert len(postings)>0 and np.all(first<=end)
    seq,multiplicity=np.unique(np.concatenate(postings),return_counts=True)
    def gate(i):
        a=postings[i]
        x=np.searchsorted(seq,a)
        return a,a[multiplicity[x]>1]
    any_=spread(seq,first,end)
    all_=spread(seq[multiplicity==len(postings)],first,end)
    two=spread(seq[multiplicity>=2],first,end)
    total=sum(spread(q,first,end)for q in postings)
    exact=sum(spread(q,first,end)>0 for q in postings)==len(postings)
    _,rare=gate(specific)
    base={ANY:any_,TWO:two,WHOLE:all_,MASS:total,EACH:exact.astype(int),IDF:spread(rare,first,end)}
    if head<0:
        return base|{k:np.zeros(len(first),float if k in NUMERIC else int)
                for k in (MAIN,REST,JOINT,SHIFT,EXPECTED,SCORE)}
    a,hits=gate(head)
    b=np.union1d(np.setdiff1d(seq,a,assume_unique=True),hits)
    joint=spread(hits,first,end)
    expected,var,rot=randomized(first,end,a,b,strata)
    limit=np.minimum(spread(a,first,end),spread(b,first,end))
    assert np.all((joint<=two)&(joint<=limit)&(rot<=limit)&(expected<=limit+1.e-8))
    score=(joint-expected)/np.sqrt(1.+var)
    return base|{MAIN:spread(a,first,end),REST:spread(b,first,end),
            JOINT:joint,SHIFT:rot,EXPECTED:expected,SCORE:score}


@lru_cache(4)
def matrix(k):
    d=load(k);x=d['x']
    length=np.diff(x.indptr)
    rows=np.searchsorted(STRATA,length,side='right')
    # Empty cells cannot carry any term, hence the 0 stratum never contributes.
    bins=[np.flatnonzero(rows==j)for j in range(1,len(STRATA)+1)]
    return x.tocsc(),bins


def records(r,terms,head,specific,buy):
    k=r['kind'];d=load(k);x,strata=matrix(k)
    out={key:np.zeros(buy.shape,float if key in NUMERIC else int)for key in KEYS}
    for j,words in enumerate(terms):
        loc=np.flatnonzero(buy[:,j]&r['visible'])
        if not len(loc):continue
        pos=r['rows'][loc];l=d['first'][pos];u=d['end'][pos]
        np.testing.assert_equal(u-l,r['documents'][loc])
        lo=l.min();hi=u.max()
        def interval(a):
            return a[np.searchsorted(a,lo):np.searchsorted(a,hi)]
        def get(w):
            m=d['col'][w]
            return interval(x.indices[x.indptr[m]:x.indptr[m+1]])
        raw=[get(w)for w in words]
        v=relation(raw,head[j],specific[j],l,u,[interval(a)for a in strata])
        for a,b in v.items():out[a][loc,j]=b
    return out


def roles(t):
    words=market(t)[1];v=finish()[t]
    assert words==[r['words']for r in v]
    return [line.index(r['head'])if r['head']else -1 for line,r in zip(words,v)]


@lru_cache(8)
def uncommon(t):
    terms=market(t)[1]
    if not terms:return []
    keys=sorted({w for q in terms for w in q})
    past=train(t);j=partition(past)[0]
    z=select(past,j);sums=np.zeros(len(keys),int)
    for r in desk(z):
        sums+=(counts(r,keys)>0).sum(0)
    hist=dict(zip(keys,sums))
    return [min(range(len(q)),key=lambda i:(hist[q[i]]==0,hist[q[i]],q[i]))for q in terms]


def extract(t,z,indices,buy,sources=PROVIDERS):
    available=market(t)[1];heads=roles(t);rare=uncommon(t)
    terms=[available[i]for i in indices]
    first=[heads[i]for i in indices];second=[rare[i]for i in indices]
    rows=desk(z,REFERENCE,sources)
    def trace():
        for i,r in enumerate(rows):
            a=records(r,terms,first,second,buy)
            if i==0:
                x={k:np.zeros((*buy.shape,len(rows)),v.dtype)for k,v in a.items()}
            for k,v in a.items():x[k][:,:,i]=v
        return x
    x=trace()
    def take(key):return np.column_stack([r[key]for r in rows])*buy.any(1)[:,None]
    doc=take('documents')
    assert (x[ANY]<=doc[:,None,:]).all()
    assert not np.any(x[ANY][~buy])
    assert (x[WHOLE]<=x[ANY]).all()and np.all(x[JOINT]<=x[TWO])
    assert np.all(take('at')<z['times'][:,None])
    return x|dict(doc=doc,available=take('at'),size=take('size'),buy=buy,heads=first,rare=second,
                  terms=terms,source=[r['kind']for r in rows],by=[str(r['provider'])for r in rows])


def diagnose():
    now=monotonic()
    cfg=dict(code=sha(Path(__file__)),receipt=sha(mandate(CLOSE)),roles=sha(MARK),columns=list(REGIMES),
        files=[sha(files(k)[0])for k in ALLOWED],blocks=list(STRATA),stage=CLOSE,seed=SEED,
        deps=[sha(Path(a.__file__))for a in (value_articlerole,value_articleunits,trade,receipt)])
    if CHECK.exists():
        assert read(CHECK)['cfg']==cfg and sha(CHECK.with_suffix('.csv'))==read(CHECK)['table']
        return
    rows=[];records_={}
    for t in TASKS:
        z=new_prior(t,CLOSE)
        q=requested(t,CLOSE);np.testing.assert_equal(z['ids'],q['ids'])
        orders={k:v for k,v in zip(OPEN,q['questions'])if k in REGIMES}
        ix,buy,mapping=collect(orders,len(z['ids']))
        if not ix:continue
        d=extract(t,z,ix,buy,PROVIDERS+(WIRE,))
        for k,v in mapping.items():
            for i in np.flatnonzero(v>=0):
                j=v[i];w=d['terms'][j]
                line=dict(task=t,arm=k,uid=str(z['ids'][i]),position=int(orders[k][i]),
                          terms=' '.join(w),selected_word=w[d['heads'][j]]if d['heads'][j]>=0 else '',
                          idf=w[d['rare'][j]],n=len(w))
                for h,src in enumerate(d['by']):
                    if not d['doc'][i,h]:continue
                    rows.append(line|dict(source=src,documents=int(d['doc'][i,h]),
                          latest=int(d['available'][i,h]),cut=int(z['times'][i]))|
                        {k_:float(d[k_][i,j,h])if k_ in NUMERIC else int(d[k_][i,j,h]) for k_ in KEYS})
        records_[t]=int(buy.sum())
        print(utc(),t,len(ix),buy.sum(),len(rows),round(monotonic()-now,2),flush=True)
    publish(CHECK,dict(cfg=cfg,rows=len(rows),purchases=records_,table=table(CHECK.with_suffix('.csv'),rows),
            utc=utc(),seconds=monotonic()-now))


if __name__=='__main__':diagnose()
