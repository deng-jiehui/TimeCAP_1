"""Bind the same release schedule to all ablations before opening current issues."""
from value_dailyvoice import (HOME,EARLY,TRAIN,CLOSE,SEED,SEEDS,TASKS,SETUP,DAY,monotonic,utc,
    Path,sha,digest,np,publish,save_npz,table,ArgumentParser,lru_cache,read,informative,state,
    Counter,defaultdict,DIM,PLANNED,TODAY,SCHEDULED,CAUSES,receipt,catalog,volume,final,AUTO,RAW,
    WAYS,ids,counts,admission,decisions,assign,catalogue,ALONE,PREFERRED,ROBOT,take,possible,bids,
    LEARN,FIX,ROUTES,PRIOR,PRIMARY,CLOUD,base,metadata,PHASES,OFFER,BOOK,POLICY,CONTENT,HEADER,
    READ,offers,paid,orders,reserve,CELLS,TARGETS,stored,evaluate_reader,MAXIMUM)
from value_meaningterms import READY
import value_dailyvoice,value_bodyorders
FOCUS=(PREFERRED,ALONE,ROBOT,'matched','paired','forced','robot','opportunity')
EQUATE={PREFERRED:'paired',ALONE:'matched','forced':'robot',ROBOT:'volume'}
OLD='relearned'


def allocate(rows,p,valid,h):
    price=bids(h,p,LEARN);raw=bids(h,p,FIX)
    collection=catalogue(rows)
    paired={k:assign(columns,valid,price,raw)for k,columns in collection.items()}
    keep={key:answer for key,(answer,_)in paired.items()}
    own,forced=paired[ALONE];machine,automatic=paired[ROBOT]
    both=keep[PREFERRED]
    assert np.all((both==own)|(both==machine))
    keep.update(matched=np.where(own>=0,automatic,-1),paired=np.where(both>=0,automatic,-1),
                volume=np.where(machine>=0,forced,-1),forced=forced,robot=automatic,opportunity=automatic)
    for a,b in EQUATE.items():np.testing.assert_array_equal(keep[a]>=0,keep[b]>=0)
    return keep


def choose(t,z):
    rows=final()[t];valid=possible(z);p=z['p'].mean(0)
    arms={}
    for s in (SCHEDULED,TODAY):
        history=stored(t,s)
        if history:assert max(history['mature'])<min(z['times'])
        requests=allocate(rows,p,valid,history)
        if s==SCHEDULED:arms.update(reserve(rows,requests))
        else:arms.update({name+'_'+OLD:requests[name]for name in FOCUS})
    return arms


def spec(s):
    return dict(stage=s,algorithm=sha(Path(__file__)),training=sha(POLICY),prior=metadata(s),groups=CELLS,
           script=sha(Path(value_dailyvoice.__file__)),substitutions=sha(Path(value_bodyorders.__file__)),
           target=PRIMARY+'_'+PREFERRED,reference=[PRIMARY,PRIMARY+'_machine',PRIMARY+'_paired',PRIOR],
           seed=SEED,seeds=list(SEEDS))


def run(s):
    tic=monotonic();f=orders(s);cfg=spec(s)
    if f.exists():assert read(f)['spec']==cfg;return
    orders_={};stats=[]
    for t in TASKS:
        rows=final()[t];orders_[t]={}
        for prefix in ROUTES:
            z=base(t,s,prefix);arms=choose(t,z)
            for k,q in arms.items():
                active=q>=0
                assert (q>=-1).all() and len(q)==len(z['ids'])
                assert all(rows[j]['status']==READY for j in q[active])
                grouped=Counter(rows[j]['author']for j in q[active])
                assert t in informative() or not active.any()
                stats.append(dict(task=t,prior=prefix,arm=k,n=len(q),requested=int(active.sum()),
                      agent=sum(v for a,v in grouped.items()if a in WAYS),
                      machine=sum(v for a,v in grouped.items()if a in AUTO)))
            orders_[t][prefix]=dict(ids=digest(z['ids'].tolist()),requests={k:q.tolist()for k,q in arms.items()})
        print(utc(),t,len(arms),round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,orders=orders_,stats=table(f.with_suffix('.csv'),stats),
           utc=utc(),seconds=monotonic()-tic))


@lru_cache(2)
def sealed(s):
    f=orders(s);x=read(f)
    assert x['spec']==spec(s)and x['stats']==sha(f.with_suffix('.csv'))
    return x['orders']


def plans(t,s,k):
    z=base(t,s,k);a=sealed(s)[t][k]
    assert a['ids']==digest(z['ids'].tolist())
    return {name:np.asarray(q,int)for name,q in a['requests'].items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);run(p.parse_args().stage)
