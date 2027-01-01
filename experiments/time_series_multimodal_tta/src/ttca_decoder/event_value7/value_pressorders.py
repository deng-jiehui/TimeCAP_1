"""Commit query, source, reader and time for every comparison before indexing new headlines."""
from value_presspolicy import (HOME,CONFIG,MAIN,HYPOTHESES,AUTO,ATLAS,HEAD,BODY,WHEN,ASK,NEWEST,LEARN,POOL,
        FACT,FLIP,HIDE,UPDATED,BLIND,REVERSE,CUE,TASKS,SEED,SEEDS,sha,Path,read,digest,utc,np,
        ArgumentParser,monotonic,publish,Counter,lru_cache,table,prior,bids,select,PURCHASE,FIX,possible,
        PRIOR,PRIMARY,CLOUD,ROUTES,base,PHASES,CLOSE)
from value_linebatch import metadata
from value_bodypolicy import assign
import value_presspolicy,value_bodypolicy

ROOT=HOME/'orders'
PORTFOLIO='adaptive'
SPECIALIST='agent'
STANDARD='automatic'
UNLIMITED='all_articles'
MATCH='service'
ADDITIONS='alternative'
SAME='same'
TRY='always'
WAYS=(PORTFOLIO,SPECIALIST,STANDARD,UNLIMITED,MATCH,ADDITIONS,SAME,TRY)
REFERENCE=PRIMARY+'_'+PORTFOLIO
CONTROLS=(PRIMARY,PRIOR,PRIMARY+'_'+STANDARD,PRIMARY+'_'+MATCH,PRIMARY+'_'+ADDITIONS,PRIMARY+'_'+UNLIMITED)
LOCKED=(FACT,FACT+CUE,UPDATED,MAIN)
TESTS=(FACT,FACT+CUE,UPDATED,MAIN,HIDE,HIDE+CUE,FLIP,FLIP+CUE,BLIND,BLIND+CUE,REVERSE,REVERSE+CUE,ASK,NEWEST,LEARN,POOL)
COMPARE=PORTFOLIO
ASSIGNED='assigned'
SHARED='common'


def choose_same(rows,request,variants,score,backup):
    out=np.full_like(request,-1)
    proposed={}
    for j,r in enumerate(rows):
        if r['arm']in variants:proposed.setdefault(r['section'],[]).append(j)
    for i in np.flatnonzero(request>=0):
        ids=proposed.get(rows[request[i]]['section'],[])
        if ids:
            rank=score[i,ids]
            out[i]=ids[int(np.argmax(rank if rank.max()>0 else backup[i,ids]))]
    return out


def sell(rows,allowed,score,raw):
    ids=lambda names:[j for j,r in enumerate(rows)if r['arm']in names]
    robot,required=assign(ids(AUTO),allowed,score,raw)
    own,forced=assign(ids(HYPOTHESES),allowed,score,raw)
    joint=assign(ids(AUTO+HYPOTHESES),allowed,score,raw)[0]
    full=assign(ids((POOL,)),allowed,score,raw)[0]
    assert np.all((joint==robot)|(joint==own))
    # Same forecast/dates as the joint policy, same source and reader as well.
    service=choose_same(rows,joint,AUTO,score,raw)
    alternative=np.where(joint>=0,required,-1)
    same=choose_same(rows,own,AUTO,score,raw)
    for a,b in ((service,joint),(alternative,joint),(same,own)):np.testing.assert_array_equal(a>=0,b>=0)
    ops=dict(zip(WAYS,(joint,own,robot,full,service,alternative,same,forced)))
    # The automatic policy is free to select sources without access to an agent proposal.
    for name,calendar in (('joint',joint),('robot',robot)):
        swaps={k:choose_same(rows,calendar,(k,),score,raw)for k in TESTS}
        ready=np.logical_and.reduce([v>=0 for v in swaps.values()])
        for key,indices in swaps.items():
            ops[name+'_'+SHARED+'_'+key]=np.where(ready,indices,-1)
            if key in LOCKED:
                ops[name+'_'+ASSIGNED+'_'+key]=indices
    return ops


def reserve(t,s,r):
    z=base(t,s,r);rows,_,h=prior(t);p=z['p'].mean(0)
    if h:
        assert max(h['ix'])>=0
        assert max(base(t,'fit',PRIOR)['end'][h['ix']])<min(z['times'])
    return sell(rows,possible(z),bids(h,p,PURCHASE),bids(h,p,FIX))


def note(s):return ROOT/s/'complete.json'


def spec(s):
    return dict(stage=s,training=sha(CONFIG),script=sha(Path(__file__)),preexisting=metadata(s),seed=SEED,
        seeds=list(SEEDS),reference=REFERENCE,comparisons=list(CONTROLS),factor=list(LOCKED),
        algorithms=[sha(Path(m.__file__))for m in (value_presspolicy,value_bodypolicy)])


def run(s):
    tic=monotonic();f=note(s);cfg=spec(s)
    if f.exists():assert read(f)['spec']==cfg;return
    ledger={};summary=[]
    for t in TASKS:
        rows,_,_=prior(t);ledger[t]={}
        for r in ROUTES:
            z=base(t,s,r)
            ops=reserve(t,s,r)
            ledger[t][r]=dict(ids=digest(z['ids'].tolist()),choices={k:v.tolist()for k,v in ops.items()})
            for k,v in ops.items():
                active=Counter(rows[j]['arm']for j in v if j>=0)
                summary.append(dict(task=t,prior=r,arm=k,n=len(v),requested=int((v>=0).sum()),
                       proposal=sum(n for key,n in active.items()if key in ATLAS),
                       benchmark=sum(n for key,n in active.items()if key in AUTO)))
        print(utc(),s,t,len(rows),round(monotonic()-tic,2),flush=True)
    publish(f,dict(spec=cfg,orders=ledger,table=table(f.with_suffix('.csv'),summary),
           utc=utc(),seconds=monotonic()-tic))


@lru_cache(2)
def checked(s):
    f=note(s);x=read(f)
    assert x['spec']==spec(s)and x['table']==sha(f.with_suffix('.csv'))
    return x['orders']


def orders(t,s,r):
    x=checked(s)[t][r];z=base(t,s,r)
    assert x['ids']==digest(z['ids'].tolist())
    return {k:np.asarray(v,int)for k,v in x['choices'].items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES);run(p.parse_args().phase)
