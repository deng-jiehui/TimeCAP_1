"""Learn which incoming evidence may overturn a prior using settled actions on earlier dates."""
from value_data import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,np,monotonic,utc,
        ArgumentParser,lru_cache,Counter)
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_assimilate import state
from value_firmness import PRIMARY,PRIOR,origin
from value_actionloss import TRAIN,CLOSE,PHASES,EPSILON
from value_lexprice import ledger as ability,TRAINED
from value_backcast import moved
from value_purchases import weights
from value_livepair import exposure,FREE,EVEN
from value_tworeceipts import (TRIAL as TRACK,DIRECT,PROGRAM,COUNTER,PERSON,PEER,VERBS,
      NAMES,CLOSES,accept,take,paid,responses,VISIBLE)
from itertools import chain
import value_tworeceipts,value_purchases,value_livepair,value_lexprice

TRIAL='transferguard'
WORK=OUT/'diagnosis'/TRIAL
NEUTRAL='raw'
JOINT='joint'
REPAIR='repair'
DEFEND='defend'
HARD='rare'
SHUFFLE='shift'
RULES=(JOINT,REPAIR,DEFEND,HARD,SHUFFLE,NEUTRAL)
ACTORS=((PROGRAM,PERSON),(COUNTER,PEER))


def historic(z,h,cut):
    # Three seeds are three fitted classifiers, not independent pieces of evidence.
    ix=h['example']
    np.testing.assert_array_equal(h['episodes'],np.arange(len(h['episodes'])))
    np.testing.assert_array_equal(z['end'][ix],h['settled'])
    np.testing.assert_array_equal(z['times'][ix],h['clock'])
    assert np.all(h['through']<h['clock'])and np.all(h['settled']<cut)
    before=z['p'][:,ix,None,:];p=moved(before,h['delta'][None])
    u=z['off'][:,ix,None,:];w=z['slope'][:,ix,None,:]
    a=u+w*before;b=u+w*p
    old=a.argmax(-1);new=b.argmax(-1)
    np.testing.assert_array_equal(old[:,:,0],z['pred'][:,ix])
    assert np.all(h['truth'][ix]>=0)or not h['delta'].size
    y=h['truth'][ix];target=y[None,:,None]
    net=(new==target).astype(float)-(old==target).astype(float)
    np.testing.assert_allclose(h['net'],net.mean(0))
    return dict(gap=b-a,prior=old[:,:,0],issued=new,truth=y,prob=h['prob'],active=h['active'])


def evidence(h,seed,idx,b,c,coarse):
    # Only days with the same initial decision in the same seed contribute.
    # Count the direction of movement before it becomes large enough to change a class.
    available=h['prior'][seed]==b
    if coarse:
        yes=h['issued'][seed,:,idx]==c
    else:
        step=h['gap'][seed,:,idx]
        yes=(step[:,c]-step[:,b])>EPSILON
    return available,available&yes


def rates(w,at_risk,signal,y,b,c):
    """Estimate rates of a vote for c given a chance to repair vs damage b.
    Shrink each toward the same marginal signal rate by the mass of one date.
    Missing class support supplies no reason to overturn the prior.
    """
    assert not (signal&~at_risk).any()
    opportunity=at_risk&(y==c);damage=at_risk&(y==b)
    total=w*(opportunity|damage)
    if not opportunity.any()or not damage.any():return (1.,1.,1.)
    pool=float(total@signal/total.sum())
    def estimate(mask):
        ww=w*mask
        return (ww@signal+pool)/(ww.sum()+1.)
    return estimate(opportunity),estimate(damage),pool


def accept_vote(r,method,p,off,slope,b,c):
    assert b!=c and (off+slope*p).argmax()==b
    if method==NEUTRAL:return True
    fix,harm,pool=r
    if method==REPAIR:harm=pool
    if method==DEFEND:fix=pool
    # Pairwise Bayes update, preserving mass outside the two classes. The original
    # affine decision rule must still favor the proposed class in this comparison.
    if fix<=harm+EPSILON:return False
    den=p[c]*fix+p[b]*harm
    if den<=EPSILON:return False
    mass=(p[b]+p[c])/den
    return off[c]+slope[c]*mass*p[c]*fix>off[b]+slope[b]*mass*p[b]*harm+EPSILON


def assess(h,z,first):
    ns,n=z['pred'].shape
    approve={k:np.ones((ns,n),bool)for k in RULES}
    details=[]
    w=weights(z['p'].mean(0),h['prob'])
    truth=h['truth'];permuted=np.roll(truth,max(1,len(truth)//2))
    for seed,i in zip(*np.where(first['pred']!=z['pred'])):
        j=int(first['request'][seed,i])
        assert j>=0 and first['observed'][seed,i]
        b,c=int(z['pred'][seed,i]),int(first['pred'][seed,i])
        common=first['p'][seed,i]
        assert np.max(abs(common-z['p'][seed,i]))>0.
        risk,moved_=evidence(h,seed,j,b,c,False)
        _,flipped=evidence(h,seed,j,b,c,True)
        r=rates(w[i],risk,moved_,truth,b,c)
        hard=rates(w[i],risk,flipped,truth,b,c)
        false=rates(w[i],risk,moved_,permuted,b,c)
        row=dict(seed=int(SEEDS[seed]),index=int(i),action=j,before=b,proposal=c,
            dates=int(risk.sum()),positive=int(moved_.sum()),crossed=int(flipped.sum()),
            possible=int((risk&(truth==c)).sum()),vulnerable=int((risk&(truth==b)).sum()),
            repairs=int((flipped&(truth==c)).sum()),damage=int((flipped&(truth==b)).sum()),
            correction_rate=r[0],injury_rate=r[1],common_rate=r[2])
        for policy in RULES:
            arg=hard if policy==HARD else false if policy==SHUFFLE else r
            ok=accept_vote(arg,policy,z['p'][seed,i],z['off'][seed,i],z['slope'][seed,i],b,c)
            approve[policy][seed,i]=ok
            row[policy]=int(ok)
        details.append(row)
    return approve,details


def restrict(z,first,keep):
    result_=first|dict(p=np.where(keep[:,:,None],first['p'],z['p']),
        pred=np.where(keep,first['pred'],z['pred']),step=np.where(keep,first['step'],0.))
    strict(z,result_)
    return result_


def replay(t,s):
    z=origin(t,s,PRIMARY)
    history=historic(state(t,TRAIN),ability(t),z['times'].min())
    d,choices,_=exposure(t,s)
    v=result(TRACK[DIRECT],t,s)
    np.testing.assert_array_equal(d['ids'],v['ids'])
    out={k:choices[k]for k in (PRIOR,PRIMARY)}
    step,observed=responses(DIRECT,t,s,VISIBLE);bank=paid(DIRECT,t,VISIBLE)
    rows=[]
    for label in VERBS:
        common_dates=None
        for actor,tail in ACTORS:
            title=label+'_'+NAMES[actor];first=choices[actor+'_'+label]
            version=pick(v,title+CLOSES[tail])
            idx=version['request'][0]
            ok=version['observed'][0]
            assert not np.any(ok&~take(observed,idx))
            days=np.stack([first['asked'][0],idx>=0])
            if common_dates is None:common_dates=days
            else:np.testing.assert_array_equal(days,common_dates)
            approve,notes=assess(history,z,first)
            rows.extend([dict(task=t,delivery=label,actor=actor,**r)for r in notes])
            for rule,keep in approve.items():
                primary=restrict(z,first,keep)
                start=z|dict(p=primary['p'],pred=primary['pred'])
                full=accept(start,idx,observed&ok[:,None],step,bank)
                strict(start,full)
                if rule==NEUTRAL:
                    for k in version:np.testing.assert_array_equal(full[k],version[k])
                # Single-step and two-step results on the same dates. First-stage
                # labels and retrieval quantities are untouched in every arm.
                out[title+'_'+rule]=full
                out[title+'_only_'+rule]=primary
    return out,rows


def settings(s):
    return dict(stage=s,code=sha(Path(__file__)),earlier=sha(TRAINED),
        parent=sha(snapshot(TRACK[DIRECT],s)),seeds=list(SEEDS),seed=SEED,rules=list(RULES),
        modules=[sha(Path(m.__file__))for m in
            (value_tworeceipts,value_livepair,value_purchases,value_lexprice)])


def run(s):
    tic=monotonic()
    cfg=settings(s)
    f=WORK/s/'complete.json'
    def suite(t,s):
        out,rows=replay(t,s)
        target=f.parent/(t+'.json')
        x=dict(spec=cfg,events=rows)
        if target.exists():assert read(target)==x
        else:publish(target,x)
        return out
    freeze(TRIAL,s,cfg,suite,False)
    if not f.exists():
        docs=[read(f.parent/(t+'.json'))for t in TASKS]
        assert all(d['spec']==cfg for d in docs)
        rows=list(chain.from_iterable(d['events']for d in docs))
        publish(f,dict(spec=cfg,result=sha(snapshot(TRIAL,s)),audit=table(f.with_suffix('.csv'),rows),
               seconds=monotonic()-tic,utc=utc()))
    else:assert read(f)['spec']==cfg and read(f)['audit']==sha(f.with_suffix('.csv'))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
