"""Serve only frozen requests. Keep failed, declined, mismatched and masked rows in every panel."""
from value_duelorders import (OUT,Path,SEED,SEEDS,TASKS,np,read,sha,publish,table,utc,monotonic,
    lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,write_file,eligible,prior,
    MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,THIRD,source,MEAN,ADDED,mark,result,pick,absent,
    strict,posterior,choose,forecast,locate,ROOT,CACHE_,SEAL,venues,new_prior,train,options,view,compare,
    END,ledger,infer,BOTH,NO_TOPIC,NO_WORD,NEITHER,FACTOR,WORK,CLOSED,RESULT,completed,finish,RECOVERY,
    UPFRONT,BLOCK,TAG,repairs,revised,PILOT,WRITER,HEADER,RANK,probe,seen,TOP,ALWAYS,REDACT,pairs,
    evaluate,freeze,review_calibration,PRIMARY,PRIOR,STUDY,ORDERS,SCORES,AUTO,SAME,CONTRACT,QUANTITY,
    FORCE,UNCAPPED,RECEIVED,OTHER,LATE,LENIENT,ORIGINAL,FOLLOW,MAIN,FULL,PRE,MODES,ASSIGNED,CHECKS,
    ARMS,setup,strategies,terms,slip,rules,reserve,booked)
import value_duelorders,value_duelledger,value_contrastbase,value_countertest,value_trials

from value_assimilate import normal


def collect(q,n):
    ids=sorted({int(j)for k,v in q.items()for j in np.unique(v)if j>=0})
    m=len(ids);lookup={k:i for i,k in enumerate(ids)}
    buy=np.zeros((n,m),bool)
    mapping={}
    for k,v in q.items():
        w=np.array([lookup.get(j,-1)for j in v],int)
        np.testing.assert_equal(w>=0,v>=0)
        use=np.flatnonzero(w>=0)
        buy[use,w[use]]=True
        mapping[k]=w
    assert np.all(buy.any(0))
    return ids,buy,mapping


def serve(t,z,orders,lag=0):
    n,k=z['p'].shape[1:]
    ids,buy,mapping=collect(orders,n)
    m=len(ids)
    d=locate(t,z);past=train(t)
    hit=np.zeros_like(buy);ok=hit.copy()
    active=np.zeros((n,m,k));ctrl=np.zeros((m,2))
    stamp=np.zeros((n,m),int);first=stamp.copy();second=stamp.copy()
    provider=stamp.copy();item=stamp.copy()
    rows=terms(t)
    for j,s in enumerate(venues(t),1):
        pos=[i for i,g in enumerate(ids)if rows[g]['service']==s]
        if not pos:continue
        requested=[rows[ids[i]]for i in pos]
        array=source(t,s,lag)
        values=np.full((n,len(pos)),np.nan)
        for i,r in enumerate(requested):
            col=pos[i];ix=np.flatnonzero(buy[:,col])
            a,b,p,q=compare(array,d[ix],r)
            values[ix,i]=a
            hit[ix,col]=b;first[ix,col]=p;second[ix,col]=q;stamp[ix,col]=np.maximum(p,q)
            provider[ix,col]=j;item[ix,col]=r['metric']+1
            ctrl[col]=ledger(t,s)['coeff'][r['index']]
        observed=view(t,s,past,requested)
        pulse,_=infer(past,z,observed,values)
        flag=normal(observed,values)[1][len(observed):]
        active[:,pos]=pulse;ok[:,pos]=flag
    assert np.all(hit<=buy)and np.all(ok<=hit)and not np.any(active[~ok])
    assert np.all(stamp<z['times'][:,None])and np.array_equal(stamp>0,hit)
    assert np.all((provider>0)==buy)
    return mapping,dict(seen=hit,ready=ok,x=active,known=2*hit,bill=2*buy,a=ctrl,latest=stamp,
             publication1=first,publication2=second,service=provider,metric=item)


def assignment(k):
    if k in ASSIGNED:return '',k,k
    # The unprefixed delay control itself starts with 'later_'. Require the entire name.
    [(prefix,mode)]=[(x,u)for x in ('',BLOCK,TAG)for u in CHECKS if k==x+u]
    return prefix,mode,prefix+(CONTRACT if mode==OTHER else BOTH)


def resolve(t,z,orders):
    selected={k:orders[k]for k in ASSIGNED}
    full=serve(t,z,selected)
    lag=serve(t,z,{k:orders[k]for k in FULL},HOUR)
    responses={};metrics=[];details={};buffer={}
    for k in ARMS:
        prefix,which,label=assignment(k)
        procedure=which if which in (ALWAYS,REDACT)else BOTH
        mapping,g=lag if which==LATE else full
        q0=orders[label];q=mapping[label];limit=None
        if which in (RECEIVED,OTHER):
            a,b=mapping[prefix+BOTH],mapping[prefix+CONTRACT]
            np.testing.assert_equal(seen(a,g,'service'),seen(b,g,'service'))
            limit=seen(a,g,'seen')&seen(b,g,'seen')
            np.testing.assert_equal(seen(a,g,'bill'),seen(b,g,'bill'))
        ref=(which==LATE,q0.tobytes(),procedure,None if limit is None else limit.tobytes())
        if ref not in buffer:
            score,m,h=probe(z,q,g,g['a'],TOP,procedure,limit)
            for field in ('publication1','publication2','service','metric'):h[field]=seen(q,g,field)
            score['request']=np.broadcast_to(q0,z['pred'].shape).copy()
            strict(z,score)
            h['q']=q0
            h['amended']=(score['pred']!=z['pred']).sum(0)
            buffer[ref]=score,m,h
        score,m,h=buffer[ref]
        coverage=orders['available'][:,ASSIGNED.index(label)]
        responses[k]=score;details[k]=h|dict(coverage=coverage)
        metrics.append(m|dict(task=t,arm=k,eligible=int((coverage>0).sum()),
            recovered=int((h['seen']&~h['modified']).sum()),retained=int((~h['modified']).sum()),
            values_used=0 if procedure==REDACT else int(m['completed']*2)))
    for x in ('',BLOCK,TAG):
        for mode in (SAME,CONTRACT,QUANTITY,RECEIVED,OTHER,ALWAYS,REDACT,LATE):
            np.testing.assert_equal(responses[x+BOTH]['asked'],responses[x+mode]['asked'])
        np.testing.assert_equal(responses[x+RECEIVED]['observed'],responses[x+OTHER]['observed'])
        for field in ('p','pred'):np.testing.assert_equal(responses[x+REDACT][field],z[field])
        for field in ('q','service','metric','hits','publication1','publication2','latest'):
            np.testing.assert_equal(details[x+REDACT][field],details[x+BOTH][field])
    return responses,metrics,details
