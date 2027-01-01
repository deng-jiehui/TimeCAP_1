"""Separate changes triggered by today's evidence from changes caused by earlier actions.

No outcomes in the replay. Start all strategies with the same history. Evaluate each alternative
on one and the same entering state before updating either of the two rolling histories.
"""
from value_data import (OUT,TASKS,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,old,limits)
from value_entrant import informative
from value_assimilate import history,state,posterior
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_backcast import absent
from value_repoll import benchmark
from value_actionloss import CLOSE
from value_purchasestudy import TRIAL as STUDY
from value_invoice import TRIAL as PAIR,FACTOR
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_pairs import reference as interval,save_summary
from value_panel import batch
from value_memoryscale import METHODS,normalize,load as check_panel
import value_trials,value_pairs,value_memoryscale,gain
from numba import njit
from hashlib import sha256

WHERE=OUT/'diagnosis'/'carryover'
WINDOW=63
BASE=0
ISSUED=1
FULL=2
POLICIES=('always','material','fixed','majority','unanimous','limited')
TIME='review'


@njit
def linear(p,dec,x,w):
    """Streaming product and its first marked moment at the exact quadrature nodes."""
    n,k=p.shape
    off=np.empty(k);slope=np.empty(k)
    for j in range(k):
        count=0
        for i in range(n):count+=int(dec[i]==j)
        b=0.;a=0.
        for r in range(len(x)):
            point=x[r];phi=1.;moment=0.
            for i in range(n):
                mass=p[i,j];scale=1.+(point-1.)*mass
                moment=moment*scale+(mass*phi if dec[i]==j else 0.)
                phi*=scale
            weight=2./k*w[r]*point**count
            change=(point-1.)*moment
            b+=weight*change
            a+=weight*(point*(phi+change)-change)
        off[j]=b;slope[j]=a
    return off,slope


@njit
def protect(s0,s1,before,after,mode):
    # True abstention changes neither the prior nor the future probability history.
    if mode==0:return 1.
    flags=0
    for j in range(3):flags+=int(before[j]!=after[j])
    if mode==1:return 1. if flags>0 else 0.
    if mode==2:return 1. if before[0]!=after[0] else 0.
    if mode==3 or mode==4:
        # A second independent history must actually move to the same destination.
        destination=-1
        for j in range(3):
            if before[j]==after[j]:continue
            if destination<0:destination=after[j]
            if after[j]!=destination:return 0.
        return 1. if flags>=mode-1 else 0.
    if flags==0:return 0.
    # Minimal step that preserves ALL candidate decisions including states already on target.
    need=0.
    for j in range(3):
        c=after[j]
        for i in range(s0.shape[1]):
            loss=s0[j,i]-s0[j,c];gain_=s1[j,c]-s1[j,i]
            if loss>0.:need=max(need,loss/(loss+gain_))
    return min(1.,need+1.e-8)


@njit
def path(warm,raw,current,candidate,off,slope,mode,x,w):
    n,k=raw.shape;h=len(warm)
    issued=np.empty((3,n+h),np.int64)
    priors=np.empty((2,n+h,k))
    for i in range(h):
        issued[:,i]=np.argmax(warm[i])
        priors[0,i]=warm[i];priors[1,i]=warm[i]
    priors[0,h:]=raw
    before=np.empty((3,n),np.int64);after=np.empty_like(before)
    mix=np.zeros(n)
    s0=np.empty((3,k));s1=np.empty_like(s0)
    for i in range(n):
        j=i+h;a=max(0,j-WINDOW)
        for b in range(3):
            if b==BASE:
                o=off[i];sl=slope[i]
            else:
                o,sl=linear(priors[b-1,a:j],issued[b,a:j],x,w)
            s0[b]=o+sl*current[i];s1[b]=o+sl*candidate[i]
            before[b,i]=np.argmax(s0[b]);after[b,i]=np.argmax(s1[b])
        step=protect(s0,s1,before[:,i],after[:,i],mode)
        if step==1.:
            priors[1,j]=candidate[i]
        elif step==0.:
            priors[1,j]=current[i]
        else:priors[1,j]=current[i]+step*(candidate[i]-current[i])
        target=before[:,i]if step==0. else after[:,i]
        for b in range(3):
            v=np.argmax(s0[b]+step*(s1[b]-s0[b]))
            if v!=target[b]:
                assert step>0. and step<1.
                step=1.
                priors[1,j]=candidate[i]
        issued[:,j]=target
        mix[i]=step
    return priors[1,h:],issued[:,h:],before,after,mix


@lru_cache(14)
def starting(t,s):
    z=batch(t,s)
    if s==CLOSE:
        earlier=old.data(t,'replay')
        np.testing.assert_array_equal(z['ids'],earlier['ids'])
        np.testing.assert_array_equal(z['p'],earlier['p'])
        warm=earlier['warm']
    else:
        assert s==TIME
        a,b,_=limits(t)
        assert z['ix'][0]==b
        warm=data(t)['p'][:,max(a,b-WINDOW-1):b].mean(0)
    assert len(warm)>0
    return warm[-WINDOW:]


def forecast(t,s,q,p,policy='always'):
    """p is the current offer and q the strong fallback. Eligibility decided upstream."""
    z=batch(t,s)
    assert q.shape==p.shape==z['p'].shape
    warm=starting(t,s)
    x,w=gain.quadrature(WINDOW)
    run=[path(warm,raw,a,b,off,slope,POLICIES.index(policy),x,w)
         for raw,a,b,off,slope in zip(normalize(z['p']),q,p,z['off'],z['slope'],strict=True)]
    post,all_,before,after,fraction=[np.stack(v,axis=1 if i in (1,2,3)else 0)
        for i,v in enumerate(zip(*run,strict=True))]
    np.testing.assert_array_equal(posterior(z,post),all_[BASE])
    np.testing.assert_array_equal(posterior(z,q),before[BASE])
    np.testing.assert_array_equal(posterior(z,p),after[BASE])
    return dict(p=post,issued=all_,before=before,after=after,fraction=fraction)


def spec():
    return dict(code=sha(Path(__file__)),window=WINDOW,stage=CLOSE,seeds=list(SEEDS),seed=SEED,
                roll=sha(value_memoryscale.SNAP),gain=sha(Path(gain.__file__)),policies=list(POLICIES))


def audit():
    begin=monotonic();flag=WHERE/'changes.json';cfg=spec()
    if flag.exists():
        assert read(flag)['spec']==cfg
        return
    assert not(OUT/'frozen.json').exists()
    rows=[];report=defaultdict(Counter)
    for t in TASKS:
        d=check_panel(t)
        ref=d['arms'].tolist().index(PRIMARY);agent=d['arms'].tolist().index(INCUMBENT)
        q=d['p'][ref];p=d['p'][agent]
        if t not in informative():
            np.testing.assert_array_equal(q,p)
            continue
        note=WHERE/(t+'.json');f=note.with_suffix('.npz')
        if not note.exists():
            v=forecast(t,CLOSE,q,p)
            for b,k in enumerate(METHODS):
                np.testing.assert_array_equal(v['issued'][b],d[k][agent])
            publish(note,dict(spec=cfg,hash=save_npz(f,**v)))
        assert read(note)==dict(spec=cfg,hash=sha(f))
        with np.load(f,allow_pickle=False)as src:v=dict(src)
        y=training(t)[d['ix']]
        for b,k in enumerate(METHODS):
            base=d[k][ref];pre=v['before'][b];issued=v['issued'][b]
            moved=issued!=base;changed=pre!=issued
            assert (not b)==(k=='fixed')
            if b==0:np.testing.assert_array_equal(pre,base)
            for kind,mask,a,r in [('total',moved,base,issued),('direct',changed,pre,issued),
                 ('history',pre!=base,base,pre),('only_history',moved&~changed,base,issued),
                 ('only_current',moved&(pre==base),base,issued),('cancel',changed&~moved,pre,issued)]:
                counts=dict(changes=int(mask.sum()),fixes=int((mask&(r==y)).sum()),
                            harms=int((mask&(a==y)).sum()),rows=len(y)*len(SEEDS))
                rows.append(dict(task=t,decoder=k,cause=kind,**counts))
                report[k,kind].update(counts)
    for (k,kind),r in report.items():
        print(k,kind,*[r[g]for g in ('changes','fixes','harms')])
    publish(flag,dict(spec=cfg,table=table(flag.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-begin))


if __name__=='__main__':ArgumentParser().parse_args();audit()
