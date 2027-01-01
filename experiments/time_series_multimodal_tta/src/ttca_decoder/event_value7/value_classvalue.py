"""Learn what each possible reply is worth to the *current* macro-F1 decision.

First price the entire response set with matured training traces, including unsuccessful attempts.
Only then open the purchased item. No current observation enters the acquisition decision.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_last import receipt as records
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_partition import (load as terms,mark as inventory,inventory as sources,brief)
from value_purchasestudy import TRIAL as OLDER
from value_stipulate import TRIAL as AUTOMATIC
from value_skills import logits
from scipy.special import softmax
from itertools import product,chain
import value_assimilate,value_trials,value_last,value_partition,value_repoll,value_backcast
from value_actionloss import apply as current,returns,measure
from value_topicviews import (CROWD,DESK,DIGITS,PLAIN,HEADER_ONLY,FIND,ISSUE,ALL,
     mark as searched,load as topics,press,open_terms,USUAL)
from value_purchases import (KERNEL,ENOUGH,EQUALIZATION,weights,paired,post_value,
    plans as priced,act,schedule as policy,historical_age,AUTO,DYNAMIC,RAW,WRITTEN,COLD,FREE)
from value_releaseunit import share
from value_firmness import origin,PRIMARY,PRIOR
from value_offerdesk import best,match
from value_invoice import TRIAL as BILL
import value_actionloss,value_purchases,value_topicviews,value_releaseunit,value_invoice

RECORDS=OUT/'opportunity'
RIDGE=8.
SMALL=1.e-10
NEVER=-1
GATE='positive'
SOFT='aligned'
FREEFORM='unrestricted'
ALL_RULES=(GATE,SOFT,FREEFORM)
PER=16


def response(delta,hit):
    if delta.shape[:2]!=hit.shape:raise ValueError('One observation per episode and query required')
    usable=hit&(np.abs(delta).max(-1)>SMALL)
    return np.where(usable,delta.argmax(-1),NEVER)


def settled(t):
    a,b,e=returns(t,TRAIN);raw=training_log(t)
    n,m,k=raw['delta'].shape
    assert m==len(b)
    ids=raw['example']
    ix=np.searchsorted(raw['episodes'],ids)
    np.testing.assert_array_equal(raw['episodes'][ix],ids)
    np.testing.assert_array_equal(raw['hits'],e['hit'][ids])
    if m==0:assert t not in informative()
    y=raw['truth'][ix]
    p=raw['prob'];assert p.shape==(n,k)
    if m:assert np.all(y>=0)
    np.testing.assert_allclose(raw['pre'][ix],p)
    return dict(p=p,y=y,clock=raw['clock'],end=raw['settled'],raw=raw['delta'],
            g=raw['brier'],net=raw['net'],active=raw['active'],present=raw['hits'],
            answer=response(raw['delta'],raw['hits']),document=e['id'][ids],
            latest=e['latest'][ids],bill=e['bill'][ids],
            examples=ids),a,b


def take(h,which):return {k:v[which]for k,v in h.items()}


def frequency(h):
    # One aggregate vote per returned article or ordered panel for *each* request.
    n,m=h['present'].shape
    adj=np.zeros((n,m))
    for j in range(m):
        ok=h['present'][:,j]
        ident=np.column_stack([h[b][:,j]for b in ('document','latest','bill')])
        _,key=np.unique(ident,axis=0,return_inverse=True)
        adj[:,j]=share(key.reshape(-1).astype(str),ok[:,None])[:,0]
    return adj


def prior_variance(p):
    return p[:,:,None]*np.eye(p.shape[-1])-p[:,:,None]*p[:,None,:]


def estimate(h,z,local=True,weighted=True):
    p=h['p'];truth=h['y']
    n,m,k=h['raw'].shape
    w=weights(z['p'].mean(0),p,local)
    adj=frequency(h) if weighted else h['present'].astype(float)
    current=w@adj
    # Responses are the classes whose relative log-odds the archived reader increased the most.
    # Center within a query to remove any shift already explained by a source being present.
    one=np.eye(k)[truth];unexplained=one-p
    var=prior_variance(p)
    total=np.einsum('in,nm,nk->imk',w,adj,unexplained,optimize=True)
    result=[];odds=[];pay=[];agreement=[];support=[]
    for r in range(k):
        u=(h['answer']==r)*adj
        qty=w@u
        frac=qty/np.maximum(SMALL,current)
        desired=np.einsum('in,nm,nk->imk',w,u,unexplained,optimize=True)-frac[:,:,None]*total
        noise=np.einsum('in,nm,nkl->imkl',w,u,var,optimize=True)
        coeff=np.linalg.solve(noise+RIDGE*np.eye(k),desired[...,None])[...,0]
        coeff-=coeff.mean(-1,keepdims=True)
        coeff/=np.maximum(1.,np.max(abs(coeff),axis=-1,keepdims=True)/MAXIMUM)
        learned=np.einsum('in,nm,nmk->imk',w,u,h['raw'],optimize=True)
        same=np.sum(coeff*learned,axis=2)>SMALL
        trusted=(w@(u*h['g'])>SMALL)&((u*h['g']).sum(0)[None]>SMALL)
        eligible=u.sum(0)>=ENOUGH-SMALL
        result.append(coeff);odds.append(qty/w.sum(1,keepdims=True))
        pay.append(trusted);agreement.append(same);support.append(eligible)
    return dict(logit=np.stack(result,2),prob=np.stack(odds,2),paid=np.stack(pay,2),
        direction=np.stack(agreement,2),enough=np.stack(support,1),w=w)


def authorize(q,rule):
    valid=np.broadcast_to(q['enough'][None],q['prob'].shape).copy()
    if rule!=FREEFORM:valid&=q['direction']
    if rule==GATE:valid&=q['paid']
    return valid


def advantage(z,coeff):
    """Gain in the rolling decoder's linear score under a possible posterior.
    All answers that leave the winning class unchanged have exactly zero decision value.
    """
    gains=np.zeros(coeff.shape[:-1])
    for p,b,d,a in zip(z['p'],z['off'],z['slope'],z['pred'],strict=True):
        np.testing.assert_array_equal((b+d*p).argmax(-1),a)
        q=softmax(np.log(p.clip(min=1.e-20))[:,None,None,:]+coeff,axis=-1)
        utility=b[:,None,None,:]+d[:,None,None,:]*q
        hold=np.take_along_axis(utility,a[:,None,None,None],-1)[...,0]
        gains+=np.maximum(0.,utility.max(-1)-hold)/len(z['p'])
    gains[np.abs(coeff).max(-1)<=SMALL]=0.
    return gains


def forecast(z,h,local=True,weighted=True):
    q=estimate(h,z,local,weighted)
    q['gain']=advantage(z,q['logit'])
    for rule in ALL_RULES:
        allowed=authorize(q,rule)
        q[rule]=(q['gain']*q['prob']*allowed).sum(-1)
    return q


def apply(z,order,index,q,obs,permit=GATE,threshold=True,silence=False):
    if q['logit'].shape[1]==0:return absent(z)
    i=np.arange(len(order));req=order>=0
    seen=req&obs[i,order]
    r=index[i,order]
    ok=seen&(r>=0)&authorize(q,permit)[i,order,r]
    if threshold:ok&=q['gain'][i,order,r]>SMALL
    if silence:ok[:]=False
    step=np.where(ok[:,None],q['logit'][i,order,r],0.)
    p=z['p'].copy()
    p[:,ok]=softmax(np.log(p[:,ok].clip(min=1.e-20))+step[None,ok],axis=-1)
    def repeat(v):return np.broadcast_to(v,z['pred'].shape).copy()
    out=dict(asked=repeat(req),request=repeat(order),observed=repeat(seen),p=p,pred=posterior(z,p),
             step=np.max(abs(p-z['p']),axis=-1))
    strict(z,out)
    return out


def before(t,z,h):
    # Training only. There is no current search or current document in this stage.
    assert len(h['end'])and h['end'].max()<z['times'].min()
    snap=forecast(z,h)
    return snap


def check():
    tic=monotonic()
    for t in TASKS:
        h,cases,keys=settled(t);m=len(keys)
        if not m:continue
        z=state(t,TRAIN)
        indices=h['examples'];records=[]
        for start in range(ENOUGH,len(indices),PER):
            mask=np.flatnonzero(h['end']<h['clock'][start])
            ids=indices[start:start+PER]
            base={k:z[k][:,ids]for k in ('p','pred','off','slope')}
            base.update(times=z['times'][ids])
            old=take(h,mask)
            ctx=before(t,base,old)
            for label in ALL_RULES:
                q=best(ctx[label])[0]
                one=apply(base,q,h['answer'][start:start+PER],ctx,h['present'][start:start+PER],label)
                delta=(one['pred']!=base['pred']).any(0)
                y=h['y'][start:start+PER]
                a=vote(one['pred'],len(SPEC[t]['classes']))==y
                b=vote(base['pred'],len(SPEC[t]['classes']))==y
                records.append([label,len(ids),int(sum(q>=0)),int(delta.sum()),int((a&~b).sum()),int((b&~a).sum())])
        print(utc(),t,[(label,np.asarray([v[1:]for v in records if v[0]==label]).sum(0).tolist())
               for label in ALL_RULES],round(monotonic()-tic,1),flush=True)


if __name__=='__main__':
    ArgumentParser().parse_args()
    check()
