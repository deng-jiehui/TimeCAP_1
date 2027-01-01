"""Cross topic and wording at both the self-assigned and mechanically selected opportunities."""
from value_data import (OUT,TASKS,SEED,SEEDS,SETUP,sha,Path,read,publish,table,monotonic,utc,np,
       ArgumentParser,lru_cache,digest,data)
from value_trials import freeze,review_calibration,mark as snapshot,pick,result,validate,strict
from value_assimilate import state,normal,fit_step,RIDGE
from value_firmness import origin,PRIMARY,PRIOR
from value_actionloss import (TRAIN,CLOSE,PHASES,EPSILON,UNIT,MAXIMUM,control,partitions,
        REGULARIZATION,ZOOM,infer,evaluate)
from value_purchases import (plans as price,post_value)
from value_contentscope import (TRAINED,context,truncate,exposure,FREE,EVEN,acquired,delivery)
from value_lexprice import ledger
from value_again import initial
from value_switchreader import AGENTS,check
from value_backcast import absent
import value_livepair,value_contentscope,value_lexprice,value_actionloss,value_assimilate,value_again,value_purchases
from itertools import chain
from value_knownpart import (DIARY,STORAGE,RAW,KNOWN,NEW,FIT,REBUILT,BLOCKS,AT_TIME,
    PREDICTED,ARCHIVE,MATCH,CALIBRATED,COST_FREE,MODELS,TOL,field_basis,expected,limit,
    routine,propose,feedback,readback)
from value_linecredit import take
import value_knownpart,value_switchreader
from value_lexprice import prepare,observe
from value_lexbid import (TRIAL as SEEDING,MAIN,LEXICAL,COMMON,BRIDGE,proposal,decide,
     T0,T1,T2,LLM,PRF,BASE,WRITERS,METHODS,billed,matched,service_count,restricted,
     truncate as shorter)
from value_livebid import forecast,fixed
from value_liveissue import path as current_archive
from value_purchases import weights as familiarity,value as estimate,DYNAMIC
from value_lexfetch import phase as indexed
import value_livebid,value_lexbid,value_liveissue
from itertools import product
from value_extraorder import (EARN,FIXED,SHIFT,PAIRED,REFIT,WAYS,BOTH,SUBJECT,TERM,INITIAL,
    MATCHED,MANUAL,GATES,NO_STOP,SPACE,service,path as ordered,plan)
from value_livecheck import TRIAL as PREVIOUS
from value_invoice import TRIAL as WALLET
from value_purchases import act,FREE as UNLIMITED
import value_extraorder,value_invoice
from value_topicviews import DIGITS

TRIAL='extraaccount'
REQUESTS=('program','auto')
PANEL=('panel','direct','reword','origin','credits')
SUBJECTS=(BOTH,SUBJECT,TERM,MATCHED)
ACTIVE='active'
COST='billed'
NO_HOLD='override'
BLIND='hidden'
INDIVIDUAL='deployed'
COMPARATOR='statistical'
RECORD='initial'


def shared(evidence,orders,expense,bids):
    amount=matched(expense,bids)
    # A multi-bar statistic cannot be truncated and still answer the original question.
    # In the matched analysis only, withhold it from every arm if any full price differs.
    stream=service(evidence,orders[bids[0]])
    for name in bids[1:]:np.testing.assert_array_equal(stream,service(evidence,orders[name]))
    indivisible=(stream==DIGITS)&np.any([expense[k]!=amount for k in bids],axis=0)
    return np.where(indivisible,0,amount)


def equalize(orders,expense,evidence):
    out=dict(orders);base=dict(expense);used=dict(expense)
    for name in REQUESTS:
        for trial,variants in zip(PANEL,(SUBJECTS,(BOTH,MATCHED),(BOTH,MANUAL),
                   (BOTH,INITIAL),(BOTH,FIXED,SHIFT)),strict=True):
            bids=[name+'_'+k for k in variants]
            common=shared(evidence,orders,expense,bids)
            for k,ref in zip(variants,bids,strict=True):
                key=name+'_'+trial+'_'+k
                assert key not in out
                out[key]=orders[ref];base[key]=expense[ref];used[key]=common
                assert np.all(common<=base[key])
                np.testing.assert_array_equal(orders[ref]>=0,orders[name+'_'+BOTH]>=0)
    return out,base,used


def audit(z,k,idx,used,fee,h,out):
    np.testing.assert_array_equal(out['request'][0],idx)
    np.testing.assert_array_equal(out['observed'][0],used>0)
    assert not np.any((used>0)&(idx<0))
    assert np.all(used<=fee)
    assert not (out['step'][:,used==0]>0).any()
    effect=(out['step']!=0).any(0)
    return dict(arm=k,n=len(idx),called=int((idx>=0).sum()),got=int((fee>0).sum()),
        billed=int(fee.sum()),aligned=int(used.sum()),accepted=int(effect.sum()),
        misses=int(((idx>=0)&(fee==0)).sum()),removed=int(((fee>0)&(used==0)).sum()),
        retained=int(((used>0)&~effect).sum()),changes=int((out['pred']!=z['pred']).any(0).sum()),
        **service_count(h,idx,used))


def score(t,s):
    z=origin(t,s,PRIMARY)
    p=plan(t,s)
    ref,methods,fees=exposure(t,s)
    np.testing.assert_array_equal(ref['ids'],z['ids'])
    for k,label in ((INDIVIDUAL,'autonomous'),(COMPARATOR,'statistical'),(RECORD,'original')):
        p[k]=methods[label+'_'+FREE]['request'][0]
    old,latest,reachable=forecast(t,s,z)
    _,h,_,_=fixed(t,s,z,old,latest)
    prices=price(old,z)
    for group in REQUESTS:
        scope=service(h,p[group+'_'+BOTH])
        for k in (*GATES,FIXED,SHIFT):np.testing.assert_array_equal(service(h,p[group+'_'+k]),scope)
    orders,cost,used=equalize(p,billed(h,p),h)
    views=shorter(z,h,orders,cost,used)
    output={k:methods[k]for k in (PRIOR,PRIMARY)}
    cache={};reports=[]
    for k,a in orders.items():
        key=digest([a.tolist(),used[k].tolist()])
        if key not in cache:
            cache[key]=restricted(z,h,prices,a,cost[k],used[k],views)
        q=cache[key]
        output[k]=q
        strict(z,q)
        reports.append(audit(z,k,a,used[k],cost[k],h,q))
    for k,label in ((INDIVIDUAL,'autonomous'),(COMPARATOR,'statistical'),(RECORD,'original')):
        check(output[k],methods[label+'_'+FREE])
    for name in (BOTH,MATCHED):
        index=p[name]
        choice=index,np.full(len(index),-1,int),np.zeros(len(index))
        for tag,kw in [(BLIND,dict(material='none')),(NO_HOLD,dict(post=UNLIMITED))]:
            key=name+'_'+tag
            y,_=act(z,h,prices,choice,**kw)
            strict(z,y)
            if tag==BLIND:np.testing.assert_array_equal(y['p'],z['p'])
            output[key]=y
            reports.append(audit(z,key,index,used[name],cost[name],h,y))
    return output,reports


def config(s):
    return dict(script=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),
        decisions=sha(ordered(s)),comparison=sha(acquired(s)),corpus=sha(current_archive(s)),
        budget=list(PANEL),deps=[sha(Path(m.__file__))for m in (value_extraorder,
            value_invoice,value_livebid,value_purchases,value_lexbid,value_lexprice)])


def run(s):
    tic=monotonic();f=SPACE/s/'complete.json';cfg=config(s)
    def suite(t,s):
        out,rows=score(t,s);target=f.parent/(t+'.json')
        pack=dict(spec=cfg,rows=[dict(task=t,**a)for a in rows])
        if target.exists():assert read(target)==pack
        else:publish(target,pack)
        return out
    freeze(TRIAL,s,cfg,suite,False)
    if not f.exists():
        docs=[read(f.parent/(t+'.json'))for t in TASKS]
        assert all(a['spec']==cfg for a in docs)
        rows=list(chain.from_iterable(a['rows']for a in docs))
        publish(f,dict(spec=cfg,counts=table(f.with_suffix('.csv'),rows),predictions=sha(snapshot(TRIAL,s)),
            seconds=monotonic()-tic,utc=utc()))
    else:assert read(f)['spec']==cfg and read(f)['counts']==sha(f.with_suffix('.csv'))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
