"""Swap matched receipts between two fixed readers, separately at the two decision steps."""
from value_data import (OUT,TASKS,SEEDS,SEED,sha,Path,read,publish,table,monotonic,utc,np,ArgumentParser,
    lru_cache,Counter)
from value_trials import result,pick,freeze,mark as snapshot,review_calibration,strict
from value_tworeceipts import (TRIAL as PREV,DIRECT,TYPE,PROGRAM,COUNTER,PRIMARY,PRIOR,
        EVENLY,NAMES,exposure,hypotheses,take,acquired,accept,paid,responses,VISIBLE)
from value_contentscope import (TRAIN,CLOSE,PHASES,context,truncate,DESK,CROWD,delivery,
    state,post_value,EPSILON,TRAINED)
from value_witnessline import BODY
from value_topicviews import PLAIN,frequencies,stemming,press
from value_actionloss import infer
from value_conditionedvoice import (values,prior,apply,answered,file_ as price_file)
import value_contentscope,value_conditionedvoice,value_tworeceipts,value_actionloss
from itertools import product,chain

TRIAL={DIRECT:'switchreader',TYPE:'switchaddress'}
HOME=OUT/'diagnosis'/'switchreader'
AGENTS={'a':PROGRAM,'m':COUNTER}
SLOTS=tuple(''.join(v)for v in product(AGENTS,repeat=2))


def reading(text,key):
    assert key['channel']==DESK and key['side']==PLAIN
    terms=tuple(sorted(set(stemming(a)for a in key['words'])))
    counts=frequencies(np.asarray([text]),terms,PLAIN)
    n=int(press()['length'][text])
    degree=(counts[0]>0).mean()
    return float(degree*np.log1p(float(counts.sum())/(1.+n/1000.)))


def transfer(u,left,right,views,silent=True):
    # The article score is measured AGAIN for the receiving question on the supplying
    # article. In discussion groups the stance statistic is independent of the query.
    donor=left['request'][0];reader=right['request'][0]
    seen=left['observed'][0]
    assert np.array_equal(seen,right['observed'][0])
    assert np.array_equal(donor>=0,reader>=0)
    result_=np.full_like(views,np.nan)
    mismatch=0;none=0
    for i in np.flatnonzero(seen):
        a=int(donor[i]);b=int(reader[i])
        assert min(a,b)>=0
        x=u['keys'][a];y=u['keys'][b]
        assert x['channel']==y['channel']and x['channel']in (DESK,CROWD)
        mismatch+=int(a!=b)
        if x['channel']==CROWD:result_[i,b]=views[i,a]
        else:
            doc=int(u['archive']['id'][i,a])
            assert 0<=doc and press()['time'][doc]<u['z']['times'][i]
            np.testing.assert_allclose(np.float32(reading(doc,x)),views[i,a],atol=1.e-7,rtol=1.e-6)
            result_[i,b]=reading(doc,y)
            if result_[i,b]==0.:
                none+=1
                if silent:result_[i,b]=np.nan
    assert np.isfinite(result_).sum()==seen.sum()-int(silent)*none
    return result_,mismatch,none


def first_stage(u,source_,target_,x,silent=True):
    z=u['z'];history=u['prior']
    idx=target_['request'][0];seen=source_['observed'][0]
    if not (idx>=0).any():return target_,0,0
    own,changes,no_terms=transfer(u,source_,target_,x,silent)
    raw,active=infer(history['pre'],history['truth'],history['readings'],z['p'].mean(0),own)
    shift=take(raw,idx)
    h=dict(keys=u['keys'],memo=history)
    paid_=post_value(h,dict(w=u['weight']),idx,shift)>EPSILON
    valid=take(active,idx)&seen&paid_
    step=np.where(valid[:,None],shift,0.)
    trial=delivery(z,idx,idx>=0,seen,step)
    # Request records here refer to the donor. Reader identity is a separate intervention.
    return trial|dict(request=source_['request']),changes,no_terms


def foreground(p,focus):
    assert p.ndim==2 and len(p)==len(focus)and p.shape[1]>=3
    focus=np.where(focus<0,1,focus)
    assert (focus<p.shape[-1]-1).all()
    w=p[np.arange(len(p)),focus]
    x=w-(1.-p[:,-1]-w)/(p.shape[-1]-2)
    return np.where(p[:,:-1].max(-1)>p[:,-1],x,np.nan)


def second_stage(t,s,method,source_,target_):
    # The 9B witness saw the time, target and segment, never donor keywords.
    # Transfer the complete vector and read out the receiving focal class.
    records,_=hypotheses(method,t,s)
    readings,ok=answered(t,s,BODY,method)
    called=source_['request'][0];reader=target_['request'][0];seen=source_['observed'][0]
    np.testing.assert_array_equal(called>=0,reader>=0)
    np.testing.assert_array_equal(seen,target_['observed'][0])
    assert not (seen&~take(ok,called)).any()
    x=np.full(ok.shape,np.nan);done=np.zeros_like(ok)
    i=np.flatnonzero(seen)
    if len(i):
        focus=np.asarray([records[j]['focus']for j in reader[i]],int)
        x[i,reader[i]]=foreground(readings[i,called[i]],focus)
        done[i,reader[i]]=True
    a,_=values(method,t,TRAIN,VISIBLE)
    z,ix,y=prior(t);base=state(t,s)
    assert z['end'][ix].max()<base['times'].min()
    delta=apply(z['p'][:,ix].mean(0),y[ix],a[ix],base['p'].mean(0),x)
    return reader,done,delta


def check(x,y):
    for k in ('pred','asked','observed','request'):np.testing.assert_array_equal(x[k],y[k])
    for k in ('p','step'):np.testing.assert_allclose(x[k],y[k],atol=1.e-12,rtol=1.e-12)


def prepare(t,s):
    u=context(t,s);z=u['z']
    d,old,fees=exposure(t,s)
    np.testing.assert_array_equal(z['ids'],d['ids'])
    labels={i:k+'_'+EVENLY for i,k in AGENTS.items()}
    np.testing.assert_array_equal(fees[labels['a']],fees[labels['m']])
    first={};rows=[]
    for donor,label in labels.items():
        left=old[label]
        x=truncate(t,s,u['keys'],z['times'],u['archive'],u['current'],left['request'][0],
                  fees[label],u['receipts'][label])[2]
        for reader,g in labels.items():
            arm=donor+reader;right=old[g]
            q,changed,zero=first_stage(u,left,right,x)
            if donor==reader:check(q,left)
            strict(z,q)
            first[arm]=q
            if donor!=reader:
                alt=first_stage(u,left,right,x,False)[0]if zero else q
                first[arm+'_zero']=alt
            rows.append(dict(task=t,arm=arm,first_calls=int(q['asked'][0].sum()),
                both_present=int(q['observed'][0].sum()),different_queries=changed,no_term=zero,
                used=int((q['step']>0.).any(0).sum()),flips=int((q['pred']!=z['pred']).any(0).sum())))
    return z,{k:old[k]for k in (PRIOR,PRIMARY)},first,rows


def replay(method,t,s):
    z,out,first,rows=prepare(t,s)
    parent=result(PREV[method],t,s)
    np.testing.assert_array_equal(parent['ids'],z['ids'])
    evidence={k:pick(parent,EVENLY+'_a'+k)for k in AGENTS}
    h=paid(method,t,VISIBLE)
    last={k:second_stage(t,s,method,evidence[k[0]],evidence[k[1]])for k in SLOTS}
    for label,p in first.items():
        out['one_'+label]=p
        new=z|dict(p=p['p'],pred=p['pred'])
        for k,(idx,ok,d)in last.items():
            item=accept(new,idx,ok,d,h)
            strict(new,item)
            arm=label[0]+k[0]+'_'+label[1]+k[1]+label[2:]
            item=item|dict(request=evidence[k[0]]['request'])
            out[arm]=item
            if label[0]==label[1]and k[0]==k[1]:
                check(item,pick(parent,EVENLY+'_'+label[0]+k[0]))
    return out,rows


def run(method,s):
    tic=monotonic();p=HOME/method/s/'complete.json'
    cfg=dict(method=method,stage=s,script=sha(Path(__file__)),seeds=list(SEEDS),seed=SEED,
        reference=sha(snapshot(PREV[method],s)),source=sha(acquired(s)),
        archive=sha(TRAINED),second=sha(price_file(method)),
        code=[sha(Path(m.__file__))for m in (value_contentscope,value_conditionedvoice,
            value_tworeceipts,value_actionloss)])
    def generate(t,s):
        out,rows=replay(method,t,s)
        f=p.parent/(t+'.json')
        item=dict(config=cfg,details=rows)
        if f.exists():assert read(f)==item
        else:publish(f,item)
        return out
    freeze(TRIAL[method],s,cfg,generate,False)
    if not p.exists():
        docs=[read(p.parent/(t+'.json'))for t in TASKS]
        assert all(a['config']==cfg for a in docs)
        records=list(chain.from_iterable(a['details']for a in docs))
        publish(p,dict(spec=cfg,inputs=sha(snapshot(TRIAL[method],s)),counts=table(p.with_suffix('.csv'),records),
               seconds=monotonic()-tic,utc=utc()))
    else:assert read(p)['spec']==cfg and read(p)['counts']==sha(p.with_suffix('.csv'))
    if s==CLOSE:review_calibration(TRIAL[method])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('method',choices=list(TRIAL));p.add_argument('stage',choices=PHASES)
    a=p.parse_args();run(a.method,a.stage)
