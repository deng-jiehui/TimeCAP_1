"""Incremental search learning from paid observations only.

No candidate outside the actual order can affect the next update. Calendar slices later than
calibration receive a frozen memory, with no labels and no within-slice updating.
"""
from value_data import limits as boundaries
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
from value_gatesample import TRIAL as COMPRESSED
from value_reachability import read_ as bound,seal as limits
from value_paidgate import AGENT as ISSUED,ENDOGENOUS,prospective,mask
from value_purchases import BETTER,POST,SEPARATE
import value_gatesample,value_paidgate,value_reachability

HOME=OUT/'observed_history'
DAYS=UNIT
ORDER='live'
STATIC='issued'
CHOICES='choice'
READ='critic'
CONDITIONAL='conditional'
POOLED='popular'
BLIND='no_topic'
FORCE='no_stop'
ACCEPT='no_veto'
FULL='continuous'
ENDOG='settled'
OLDER_ONLY='keep_past'
AUTO_MATCH='same_service'
LANG='words'
LITERAL='literal'
UNWRITTEN='no_generation'
VALID=('prob','brier','net','active','hits','delta')
OPERATORS=(ORDER,CHOICES,READ,CONDITIONAL,POOLED,BLIND,FORCE,ACCEPT,FULL,ENDOG,AUTO_MATCH,LANG,LITERAL,UNWRITTEN)
INFO=('off','slope','p','pred')
FROZEN='review'


def segment(z,ids):
    return {k:z[k][:,ids]for k in INFO}|{k:z[k][ids]for k in ('times','end','ix')}


def slices(z,block=DAYS):
    n=len(z['ix']);a=0
    while a<n:
        b=min(a+block,n)
        while b<n and z['times'][b-1]==z['times'][b]:b+=1
        yield np.arange(a,b)
        a=b


def old_rows(cache,already,cut):
    # Only orders issued strictly before this clock, after their targets have settled.
    return already[(cache['end'][already]<cut)&(cache['act'][already]>=0)]


def ledger(z):
    n=len(z['ix'])
    return dict(times=z['times'],end=z['end'],ix=z['ix'],act=np.full(n,-1,int),
                topic=np.full(n,-1,int),rated=np.zeros(n,int),last=np.zeros(n,np.int64),
                fee=np.zeros(n,int),taken=np.zeros(n,bool),receipts=np.full(n,-1,np.int64),
                estimate=np.zeros(n),post=np.zeros(n),answered=np.zeros(n,bool))


def paid(h,ids,j,k):
    """Only expose the purchased rows. Empty orders are never indexed as minus one."""
    assert np.all(j>=0) and len(ids)==len(j)
    reached=h['evidence']['hit'][ids,j]
    actual=np.array(h['moves'][ids,j],copy=True)
    ok=h['active'][ids,j]
    assert (ok<=reached).all()and actual.shape==(len(j),k)
    assert not np.any(actual[~ok])
    return actual,reached,ok


def roll(z,t,h,book,ids,actual=False):
    """Historical benefits on one observed action relative to keeping its initial prediction."""
    n=len(ids);j=book['act'][ids];k=z['p'].shape[2];m=len(h['keys'])
    if not n:return {key:h['memo'][key][:0]for key in VALID}
    shift,hit,ok=paid(h,ids,j,k)
    if actual:shift[~book['taken'][ids]]=0.
    y=np.zeros(len(z['ix']),int)
    y[ids]=training(t)[z['ix'][ids]]
    g,f=evaluate(z,ids,shift[:,None],y)
    rows=np.arange(n)
    stream=dict(prob=z['p'][:,ids].mean(0))
    for label,data_ in (('brier',g[:,0]),('net',f[:,0]),('hits',hit),('active',ok),('delta',shift)):
        x=np.zeros((n,m,*data_.shape[1:]),data_.dtype)
        x[rows,j]=data_
        stream[label]=x
    return stream


def initial(h):
    return dict(memo={k:h['memo'][k]for k in VALID},keys=h['keys'],cases=h['cases'])


def extended(orig,delta):
    return orig|dict(memo={k:np.concatenate([orig['memo'][k],delta[k]])for k in VALID})


def select(z,memory,meta,legal,rule,required=None):
    if rule in (CONDITIONAL,POOLED,AUTO_MATCH):
        kind='pooled'if rule==POOLED else 'numbers'
        return prospective(memory,meta,legal,kind,ENDOGENOUS,required=required>=0 if rule==AUTO_MATCH else None,
                    service=required if rule==AUTO_MATCH else None,mandatory=rule==AUTO_MATCH)
    if rule==UNWRITTEN and memory['keys']:
        # Remove every rewritten action before comparing topics, including its potential benefit.
        a=[r for r in memory['cases']if r['source']==ISSUE and r['method']!='automatic']
        idx=np.array([r[PLAIN]for r in a],int)
        c=np.array([r['side']for r in a],int)
        p=meta['p'][:,c]
        amounts=meta[DYNAMIC][:,idx]
        grade=amounts*np.sqrt(np.maximum(0.,p*(1.-p)))
        u=grade.argmax(1);q=idx[u];i=np.arange(len(q))
        use=legal['reachable'][i,q]&(amounts[i,u]>EPSILON)
        return np.where(use,q,-1),np.array([a[j]['item']for j in u]),amounts[i,u]
    style=COLD if rule==BLIND else DYNAMIC
    word=RAW if rule==LITERAL else WRITTEN if rule==LANG else BETTER
    choice=policy(memory,meta,policy=style,word=word,forced=rule==FORCE)
    if rule in (FULL,FORCE)or not len(memory['keys']):return choice
    a=choice[0]
    return mask(choice,(a>=0)&legal['reachable'][np.arange(len(a)),a])


def spend(z,memory,h,ids,choice,meta,gate=True):
    order,topic,g=choice;n=len(order);k=z['p'].shape[2]
    i=np.flatnonzero(order>=0);j=order[i]
    offered=np.zeros((n,k));seen=np.zeros(n,bool);bill=np.zeros(n,int);receipt=np.full(n,-1,np.int64)
    if len(i):
        offered[i],seen[i],_=paid(h,ids[i],j,k)
        bill[i]=h['evidence']['bill'][ids[i],j]
        receipt[i]=h['evidence']['id'][ids[i],j]
    support=post_value(memory,meta,order,offered)if memory['keys']else np.zeros(n)
    accepted=seen&(support>EPSILON)if gate else seen
    update=np.where(accepted[:,None],offered,0.)
    outcome=delivery(z,order,order>=0,seen,update)
    return outcome,dict(act=order,topic=topic,estimate=g,fee=bill,receipts=receipt,answered=seen,
                taken=(outcome['step']>0).any(0),post=np.where(seen,support,0.))


def history_end(t,s,rule):
    return HOME/s/(t+'_'+rule+'.json')


def meta_hash(t,s,rule):
    return dict(code=sha(Path(__file__)),task=t,period=s,kind=rule,seed=SEED,seeds=list(SEEDS),
            before=sha(payoff()),base=sha(snapshot(COMPRESSED,s)),texts=sha(searched(s)),block=DAYS,
            raw=sha(limits(s,PRIMARY)),fit=sha(STAMP),setup=sha(SETUP),
            calibration=sha(history_end(t,CLOSE,rule))if s==FROZEN else None,
            software=[sha(Path(m.__file__))for m in (value_actionloss,value_paidgate,value_purchases,value_backcast)])


def saved(t,s,rule):
    f=history_end(t,s,rule);d=read(f);file=f.with_suffix('.npz')
    assert d['spec']==meta_hash(t,s,rule)and sha(file)==d['file']
    with np.load(file,allow_pickle=False)as v:
        unpack=lambda a:{k[len(a):]:v[k]for k in v if k.startswith(a)}
        return unpack('pred_'),unpack('record_'),unpack('extension_')


def execute(t,s,z,h,legal,rule,required=None):
    f=history_end(t,s,rule)
    if f.exists():return saved(t,s,rule)
    start=monotonic();book=ledger(z);out=absent(z)
    # Do not modify the incumbent even if absent() returned references to its arrays.
    out={a:x.copy()for a,x in out.items()}
    old=initial(h);count=0
    if s==FROZEN:
        _,past,trace=saved(t,CLOSE,rule)
        assert int(past['through'][0])<z['times'].min()
    for ids in slices(z):
        at=z['times'][ids[0]]
        if s==CLOSE:
            ready=old_rows(book,np.arange(ids[0]),at)
            trace=roll(z,t,h,book,ready,rule==ENDOG)
            book['last'][ids]=int(book['end'][ready].max())if len(ready)else 0
        else:book['last'][ids]=past['through'][0]
        book['rated'][ids]=len(trace['prob'])
        assert (book['last'][ids]<at).all()
        zi=segment(z,ids)
        fresh=extended(old,trace)
        fit=old if rule==READ else fresh
        meta=priced(fit,zi)
        cap={k:legal[k][ids]for k in ('reachable',)}
        order=select(zi,fit,meta,cap,rule,required[ids]if required is not None else None)
        offer=old if rule==CHOICES else fresh
        judge=priced(offer,zi)if offer is not fit else meta
        result_,m=spend(zi,offer,h,ids,order,judge,rule!=ACCEPT)
        for a,row in result_.items():out[a][:,ids]=row
        for a,row in m.items():book[a][ids]=row
        count+=len(ids)
    assert count==len(z['ix'])
    strict(z,out)
    if s==CLOSE:
        cutoff=int(data(t)['times'][boundaries(t)[1]])
        ready=old_rows(book,np.arange(len(book['ix'])),cutoff)
        trace=roll(z,t,h,book,ready,rule==ENDOG)
        final=int(book['end'][ready].max())if len(ready)else 0
        assert final<cutoff
    else:final=int(past['through'][0])
    book['through']=np.array([final])
    receipt_=f.with_suffix('.npz')
    fields={name+'_'+k:v for name,m in (('pred',out),('record',book),('extension',trace))for k,v in m.items()}
    if receipt_.exists():
        with np.load(receipt_,allow_pickle=False)as prev:
            for k,v in fields.items():np.testing.assert_array_equal(prev[k],v)
    else:save_npz(receipt_,**fields)
    publish(f,dict(spec=meta_hash(t,s,rule),file=sha(receipt_),seconds=monotonic()-start,utc=utc()))
    return out,book,trace
