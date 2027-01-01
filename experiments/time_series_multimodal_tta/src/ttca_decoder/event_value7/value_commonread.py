"""One task/stream response shared by every topic and every generation method.

An action cannot purchase a change in the prediction simply by changing its spelling. All response
parameters are estimated on the same earlier, preassigned training requests regardless of the arm.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,CACHE)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_purchasestudy import TRIAL as STUDY
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_invoice import TRIAL as PAIR,ROOTPAY,TESTS,FACTOR,STRONG
from value_topicviews import (ALL,USUAL,DESK,CROWD,DIGITS,PLAIN,load as topics,mark as searched,press,
                panel,stemming,match,open_terms)
from value_streamtext import verify as word_index,MARK as INDEX
from value_speechbank import articles,SIGN as RELEASES,signature
from value_forumposts import connection
from value_skills import logits
from scipy.special import softmax
from itertools import combinations,chain,product
from hashlib import sha256
import csv,re,json
import value_assimilate,value_trials,value_invoice,value_topicviews,value_streamtext,value_actionloss
from value_exposure import (profile,identify,context,action,EQUAL,DIRECT,CELLS,LOCK as WITNESSES)
from value_leadjudge import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,MODEL_CACHE)
import value_exposure,value_leadjudge
from datetime import datetime,timezone
from value_samecopy import (ROOT,WIDTH,load as archive,manifest,signed,survey,ANGLE,TEXT,EMBARGO,FIT)
from value_pairs import align,reference as interval,save_summary,REPS,BLOCKS,time_blocks,evaluator,CLOCK
from value_data import matrices
from value_factorials import comparisons
import value_samecopy,value_pairs,value_factorials
from value_actionloss import partitions,control
from value_pagefit import gain as regression
from value_speechbank import BLOCK as STOPWORDS
import value_pagefit

AGE='time'
WORDS='literal'
LEARNED='learned'
SEMANTIC='semantic'
FULL='force'
SOFT='weak'
RESIDUAL='residual'
BASIC=(AGE,WORDS)
NEURAL=(SEMANTIC,FULL,LEARNED,SOFT,RESIDUAL)
NAMES=(*BASIC,*NEURAL)
PENALTY=8.
SMALL=6
NEUTRAL=1
ID='reading'
PLAN=ROOT/ID


def concept(t):
    sp=SPEC[t]
    return {stemming(x)for x in re.findall('[a-z]{3,}',(' '.join([sp['question'],*sp['classes']])).lower())
           if x not in STOPWORDS}


def signed_evidence(v):
    # All two ballots in [lower, no clear evidence, higher] order. Ties do not count as evidence.
    assert v.shape[-2:]==(2,3)
    w=v.argmax(-1)
    margin=np.sort(v,axis=-1)
    gap=(margin[...,2]-margin[...,1]).min(-1)
    agree=(w[...,0]==w[...,1])&(w[...,0]!=NEUTRAL)&(gap>0.)
    return np.where(agree,(w[...,0]-NEUTRAL)*gap,0.)


def age(d,q,social):
    a=d['positions']
    if d['service']==DESK:when=int(q['time'][a[0]])
    else:when=int(social['at'][a[-1]])
    assert when<d['cutoff']
    return np.log1p(d['cutoff']-when)


def fixed_terms(words,quote,item,social):
    if item['service']==CROWD:
        a=item['positions'];v=social['vote'][a]
        return v.sum()/(3.+np.count_nonzero(v))
    tokens=re.findall('[a-z]{3,}',quote.lower())
    return np.log1p(sum(stemming(v)in words for v in tokens)/(1.+len(quote)/1000.))


@lru_cache(42)
def readings(t,s,neural):
    d=archive(s);a=d['materials'];features={}
    if neural:answers=survey(s)
    else:words=concept(t);public=press();social=word_index()
    for key,row in a.items():
        if row['task']!=t:continue
        if neural:
            if key not in answers:features[key]=np.zeros(2)
            else:
                v=answers[key]
                features[key]=np.array([signed_evidence(v),(v[:,2]-v[:,0]).mean()],float)
        else:features[key]=np.array([age(row,public,social),fixed_terms(words,d['quotes'][key],row,social)])
    return features


def slope(p,y,u):
    # Nonnegative, penalized conditional logit slope. No evidence cannot buy a bias term.
    if np.count_nonzero(u)<SMALL:return 0.
    k=p.shape[-1];axis=np.linspace(-1.,1.,k)
    values=u[:,None]*axis
    log_=logits(p)
    def gradient(a):
        prob=softmax(log_+a*values,axis=1)
        return (prob*values).sum()-values[np.arange(len(y)),y].sum()+PENALTY*a
    if gradient(0.)>=0.:return 0.
    if gradient(MAXIMUM)<=0.:return float(MAXIMUM)
    a=0.;b=MAXIMUM
    for _ in range(36):
        mid=(a+b)/2
        if gradient(mid)>0.:b=mid
        else:a=mid
    return float((a+b)/2)


def propose(mode,p,y,x,test,r):
    k=p.shape[-1]
    assert mode in NAMES and np.isfinite(x).all()and np.isfinite(r).all()
    if not len(r)or len(x)<SMALL:return np.zeros((len(r),k))
    if mode in BASIC:
        j=BASIC.index(mode)
        delta,_=infer(p,y,x[:,j:j+1],test,r[:,j:j+1])
        return delta[:,0]
    if mode==RESIDUAL:
        # Estimate a new reading relative to what the prior would typically have implied.
        # Never treat an unconfirmed statement as a directional fact.
        a=np.column_stack([x[:,0],abs(x[:,0])])
        b=np.column_stack([r[:,0],abs(r[:,0])])
        uv=np.vstack([a,b])
        good=abs(uv)>EPSILON
        z=control(p,test,uv,good)
        gain=regression(z[:len(p)],y,logits(p),PENALTY)
        move=z[len(p):]@gain
        return move/np.maximum(1.,abs(move).max(-1,keepdims=True)/MAXIMUM)
    j=1 if mode==SOFT else 0
    rate=MAXIMUM if mode==FULL else slope(p,y,x[:,j])
    return r[:,j:j+1]*np.linspace(-1.,1.,k)*rate


@lru_cache(84)
def prior_log(t,service,neural):
    z=state(t,TRAIN);sel=training_log(t)['episodes']
    assert z['end'][sel].max()<state(t,CLOSE)['times'].min()and t in informative()
    y=training(t)[z['ix'][sel]]
    p=z['p'].mean(0)[sel]
    codes=archive(TRAIN)['lines'][t].get(FIT+'_'+service,['']*len(z['ids']))
    keys=np.asarray(codes)[sel]
    ok=keys!=''
    r=readings(t,TRAIN,neural)
    x=np.array([r[k]if k else np.zeros(2)for k in keys])
    return dict(p=p,y=y,x=x,ok=ok,ids=sel,z=z)


def approval(mode,h):
    # Test the common reader on subsequent settled observations within fit. This is a
    # forward diagnostic and denial rule, not a scanner over calibration labels.
    z=h['z'];ids=h['ids']
    y=np.full(len(z['ix']),-1,int)
    y[ids]=h['y']
    if len(ids)==0:return 0.,0.,0
    brier=0.;net=0.;transactions=0
    for old_ids,new_ids in partitions(z,ids):
        a=ids.searchsorted(old_ids);b=ids.searchsorted(new_ids)
        seen=h['ok'];before=a[seen[a]];future=b[seen[b]]
        if not len(future):continue
        p=h['p'];x=h['x']
        delta=propose(mode,p[before],h['y'][before],x[before],p[future],x[future])
        step,diff=evaluate(z,ids[future],delta[:,None,:],y)
        brier+=float(step.sum());net+=float(diff.sum())
        transactions+=int((np.max(abs(delta),axis=-1)>EPSILON).sum())
    return brier,net,transactions


def solve(t,s,service,mode,index,z):
    neural=mode in NEURAL
    data_=archive(s);f=readings(t,s,neural)
    h=prior_log(t,service,neural);keep=h['ok']
    train=h['p'][keep];x=h['x'][keep];y=h['y'][keep]
    r=np.asarray([f[v]for v in index])
    d={i:j for j,i in enumerate(z['times'])}
    # Equal cutoffs can correspond to distinct targets. Pass target-specific prior by explicit index.
    assert all(data_['materials'][key]['cutoff']in d for key in index)
    gain,net,n=approval(mode,h)
    allowed=bool(gain>EPSILON and net>=-EPSILON and n>=SMALL)
    info=dict(task=t,stream=service,reader=mode,examples=len(train),used=len(r),past_changes=n,
            prior_brier=gain,prior_net=net,allowed=allowed,
            fitted_slope=slope(train,y,x[:,0])if neural else None,
            supported=int(np.count_nonzero(r[:,0]))if neural else None)
    return dict(x=x,p=train,y=y,r=r,info=info)


def calibrated(t,s,mode,z):
    by=defaultdict(set);d=archive(s);rows=d['lines'][t]
    for ticket in rows.values():
        assert len(ticket)==len(z['ix'])
        for i,key in enumerate(ticket):
            if key:
                o=d['materials'][key]
                assert o['task']==t and o['cutoff']==z['times'][i]
                by[o['service']].add((i,key))
    decision={};summary=[]
    for service,pairs in sorted(by.items()):
        items=sorted(pairs);idx=np.asarray([i for i,k in items])
        target=z['p'].mean(0)[idx]
        vals=solve(t,s,service,mode,[k for i,k in items],z)
        step=propose(mode,vals['p'],vals['y'],vals['x'],target,vals['r'])
        assert np.isfinite(step).all()and abs(step).max()<=MAXIMUM+EPSILON
        if mode in (SEMANTIC,RESIDUAL)and not vals['info']['allowed']:step[:]=0.
        summary.append(vals['info'])
        for row,shift in zip(items,step,strict=True):
            assert row not in decision
            decision[row]=shift
    return decision,summary


def action_set(t,s,z,mode):
    d=archive(s);parent=result(PAIR,t,s)
    offer,summary=calibrated(t,s,mode,z)
    seen={};output={}
    for arm in EQUAL:
        v=pick(parent,arm)
        keys=d['lines'][t][arm]
        move=np.zeros(z['p'].shape[1:])
        for i,k in enumerate(keys):
            if k:move[i]=offer[i,k]
        np.testing.assert_array_equal(v['observed'][0],[bool(k)for k in keys])
        r=delivery(z,v['request'][0],v['asked'][0],v['observed'][0],move)
        strict(z,r)
        for i,k in enumerate(keys):
            if not k:continue
            # Also enforce equality for different receipts with the very same visible prompt,
            # except for the numeric controls observing a timestamp or a recorded vote.
            group=d['materials'][k]['service']
            identity=(i,group,d['quotes'][k])if mode in NEURAL else (i,k)
            old=seen.setdefault(identity,r['p'][:,i])
            np.testing.assert_allclose(old,r['p'][:,i],rtol=0.,atol=1.e-14)
        output[arm]=r
    return output,summary


def config(s,mode):
    return dict(code=sha(Path(__file__)),episode=s,reader=mode,train=sha(manifest(TRAIN)),
        packet=sha(manifest(s)),candidates=sha(snapshot(PAIR,s)),regularization=PENALTY,min_support=SMALL,
        base=sha(SETUP),legal=sha(STAMP),seed=SEED,seeds=list(SEEDS),cap=MAXIMUM,
        responses=([sha(signed(k))for k in (TRAIN,s)]if mode in NEURAL else []),
        deps=[sha(Path(v.__file__))for v in (value_exposure,value_samecopy,value_actionloss,value_pagefit)])


def label(mode):return 'commonread_'+mode


def run(s,mode):
    tic=monotonic();cfg=config(s,mode);name=label(mode)
    def suite(t,stage):
        z=origin(t,stage,PRIMARY)
        q={k:absent(origin(t,stage,k))for k in (PRIOR,PRIMARY)}
        actions,summary=action_set(t,stage,z,mode)
        row=PLAN/mode/stage/(t+'.json');spec=dict(spec=cfg,details=summary)
        if not row.exists():publish(row,spec)
        else:assert read(row)==spec
        print(utc(),mode,t,len(actions),len(summary),round(monotonic()-tic,1),flush=True)
        return q|actions
    freeze(name,s,cfg,suite,False)
    if s==CLOSE:review_calibration(name)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PHASES)
    p.add_argument('methods',nargs='+',choices=NAMES)
    a=p.parse_args()
    for mode in a.methods:run(a.stage,mode)
