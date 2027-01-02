"""Value a proposed change of class separately from calibration on unaltered decisions.
The ledger is fixed entirely in the fitting prefix. Costs are evaluated before a current response.
"""
from value_singleorders import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,write_file,eligible,prior,combine,TRAIN,CLOSE,EARLY,SPEC,digest,
    subset_,pay,evaluate_actions,amounts,price,MAXIMUM,RIDGE,TOL,ENOUGH,accepted,AREA,QUERIES,EFFORT,
    HIDE,HIDDEN,COLD,MIXED,FLIP,VOID,OLD,BARE,FREE,AGENDA,PAIRWISE,BOARD,PRICES,LEDGER,PILOT,STABLE,WIDE,
    CHOICE,OBJECT,REVERSE,WORD,NEAR,PASSED,RANK,COVER,SKIP,FIRST,CROSS,POOL,profile,training,
    PRIMARY,PRIOR,CLOUD,BENCH,COMP,ALWAYS,REDACT,DELAY,starting,state,possible,strict,absent,mark,freeze,
    metadata,review_calibration,evaluate,reserve,probe,seen,result,pick,TRIAL as BASE,DIR,REQUIRED,
    BEST,CONSERVE,FIXED,ASK,ADJUST,ACTUAL,ACTUAL_PEER,manifest,prebook,paid)
from value_singleorders import candidate_groups
from value_replyorder import moved
from value_trials import posterior
from value_pairs import BLOCKS
from value_data import vote
import value_singleorders,value_singlefield,value_topicvalue,value_replyorder,value_trials

BOOK=AREA/'boundary'
TICKET=BOOK/'fit.json'
SPAN=BLOCKS[0]
CHECKS=('attempt','matched','other','gain_fixed','gain_changed','f_all','f_pair','f_robust',
        'changes','fix','harm','pair_fixes','pair_harms','past_gain','earlier','stable')


def inside(old,new,a,b):
    return ((old==a)&(new==b))|((old==b)&(new==a))


def without(values,s):
    # All contiguous windows are stress tests, not independent replications.
    n,m=values.shape
    prefix=np.vstack([np.zeros((1,m)),np.cumsum(values,axis=0)])
    h=min(n,s)
    return prefix[-1]-(prefix[h:]-prefix[:n+1-h])


def f_deltas(y,old,new,k,span):
    # Exact macro-F1 differences, reverting actions in one consecutive time interval at a time.
    assert old.ndim==1 and new.ndim==2 and len(y)==len(new)==len(old)
    n,m=new.shape;u=np.empty((1+max(n-span,0)+1,m))
    u.fill(0.)
    for i in range(k):
        ref=(old==i).astype(int);target=y==i
        tp=int((ref*target).sum());den=target.sum()+ref.sum()
        delta=(new==i).astype(int)-ref[:,None]
        correct=delta*target[:,None]
        d=np.vstack([delta.sum(0),without(delta,span)])+den
        t=np.vstack([correct.sum(0),without(correct,span)])+tp
        u+=(2./k)*(t/np.maximum(d,1)-tp/max(den,1))
    return u


def diagnostic(z,new,ids,gain,span):
    n,m=gain.shape;k=z['p'].shape[-1]
    a=np.asarray([r['a']for r in ids])
    b=np.asarray([r['b']for r in ids])
    old=z['pred'];y=z['y']
    assert new.shape==(*old.shape,m) and len(a)==m
    valid=inside(old[:,:,None],new,a,b)
    changed=old[:,:,None]!=new
    all_f=np.mean([f_deltas(y,c,d,k,n)[0]for c,d in zip(old,new)],axis=0)
    flips=changed.any(0)
    # A full receipt is admitted only when no affected seed moves through a third class.
    exact=~np.any(changed&~valid,axis=0)
    pair=np.where(exact[None],new,old[:,:,None])
    changes=np.mean([f_deltas(y,c,d,k,span)for c,d in zip(old,pair)],axis=0)
    assert np.all(changes[:,~(flips&exact).any(0)]==0.)
    ref=vote(old,k)[:,None]
    correct=ref==y[:,None];guess=vote(new,k);ok=guess==y[:,None]
    # Require both a realized probability gain where the decision changed and an observed F1 benefit.
    prob=(gain*(flips&exact)).sum(0)
    keep=(changes[0]>TOL)&(prob>TOL)
    steady=keep&(changes[1:].min(0)>TOL)
    return dict(attempt=flips.sum(0),matched=(flips&exact).sum(0),other=(~exact).sum(0),
        gain_fixed=np.where(~flips,gain,0.).sum(0),gain_changed=np.where(flips,gain,0.).sum(0),
        f_all=all_f,f_pair=changes[0],f_robust=changes[1:].min(0),changes=(ref!=guess).sum(0),
        fix=(ok&~correct).sum(0),harm=(~ok&correct).sum(0),pair_fixes=(ok&~correct&exact).sum(0),
        pair_harms=(~ok&correct&exact).sum(0),past_gain=prob,earlier=keep,stable=steady)


def ledger(t):
    h=training(t);z=subset_(combine(t),h['index'])
    d=accepted(z,h)
    p=z['p'][:,:,None,:]
    raw=moved(p,h['shift'][None])
    q=p+d['scale'][None,:,:,None]*(raw-p)
    pred=(z['off'][:,:,None]+z['slope'][:,:,None]*q).argmax(-1)
    assert np.array_equal((pred!=z['pred'][:,:,None]).any(0),d['changed'])
    items=profile()[t]['ids']
    r=diagnostic(z,pred,items,d['gain'],SPAN)
    assert set(r)==set(CHECKS)
    assert np.max(z['end'])<prior(t,CLOSE)['times'].min()
    values=r|dict(active=d['active'].sum(0),through=np.full(len(items),int(z['end'].max())))
    rows=[dict(task=t,code=i,**row,**{k:v[i].item()for k,v in values.items()})for i,row in enumerate(items)]
    return values,rows


def cfg():
    return dict(code=sha(Path(__file__)),source=sha(LEDGER),order=sha(PRICES),span=SPAN,
        seed=SEED,seeds=list(SEEDS),tol=TOL,modules=[sha(Path(m.__file__))for m in
            (value_singleorders,value_singlefield,value_topicvalue,value_replyorder,value_trials)])


@lru_cache(1)
def lock():
    tic=monotonic();spec=cfg()
    if not TICKET.exists():
        files={};rows=[]
        for t in TASKS:
            if t not in eligible():continue
            f=BOOK/(t+'.json');p=f.with_suffix('.npz')
            if not f.exists():
                values,data=ledger(t)
                write_file(p,values);publish(f,dict(cfg=spec,rows=data,archive=sha(p)))
            r=read(f);assert r['cfg']==spec and r['archive']==sha(p)
            files[t]=sha(f);rows.extend(r['rows'])
            for pol in (EFFORT,WIDE):
                opts=profile()[t]['options'][pol]
                print(t,pol,len(opts),*(sum(r['rows'][i][k]for i in opts)
                      for k in ('earlier','stable','attempt','other')),flush=True)
        publish(TICKET,dict(cfg=spec,files=files,table=table(TICKET.with_suffix('.csv'),rows),
            seconds=monotonic()-tic,utc=utc()))
    r=read(TICKET)
    assert r['cfg']==spec and sha(TICKET.with_suffix('.csv'))==r['table']
    return r


@lru_cache(7)
def load(t):
    f=BOOK/(t+'.json');p=f.with_suffix('.npz')
    assert lock()['files'][t]==sha(f)and read(f)['archive']==sha(p)
    with np.load(p,allow_pickle=False)as z:return dict(z)


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),lock()['seconds'])
