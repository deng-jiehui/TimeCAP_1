"""Frozen action list: separate projected readings, measured surprises, and their respective prices."""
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

TRIAL='knowncheck'
LEVELS=(FREE,EVEN)
SHADOW='imputed'
REMOVED='deleted'
OLD='fixed'
TRANSACTIONS=(*MODELS,SHADOW,REMOVED)
NOREAD=(*COST_FREE,SHADOW)


def replay(z,idx,seen,delta,h,u,kind):
    if not np.any(idx>=0):return absent(z)
    assert np.array_equal(idx>=0,idx!=-1)
    valid=idx>=0 if kind in NOREAD else seen
    x=take(delta,idx)
    usable=post_value(dict(keys=u['keys'],memo=h),dict(w=u['weight']),idx,x)>EPSILON
    use=valid&usable
    updated=delivery(z,idx,idx>=0,valid,np.where(use[:,None],x,0.))
    if kind in NOREAD:
        # The planned question is known before retrieval. No return, timestamp or quantity is seen.
        empty=absent(z)
        updated.update({k:empty[k]for k in ('observed','asked','request')})
        validate(z,updated)
    else:strict(z,updated)
    return updated


def model(t,s,u):
    h=u['prior']
    a=routine(t,TRAIN)[h['episodes']];b=routine(t,s)
    assert max(h['settled'])<min(u['z']['times'])
    return h['pre'],h['truth'],h['readings'],a,u['z']['p'].mean(0),b


def read_again(t,s,u,first,cost,task):
    z=u['z'];idx=first['request'][0];seen=first['observed'][0]
    np.testing.assert_array_equal(cost>0,seen)
    readout=truncate(t,s,u['keys'],z['times'],u['archive'],u['current'],idx,cost,u['receipts'][task])[2]
    observed=np.full_like(readout,np.nan)
    i=np.flatnonzero(seen)
    if len(i):observed[i,idx[i]]=readout[i,idx[i]]
    p,y,x,a,v,b=model(t,s,u)
    actions,valid,terms=propose(p,y,x,a,v,observed,b,True)
    hidden,_,_=propose(p,y,x,a,v,np.full_like(observed,np.nan),b)
    for k in COST_FREE:np.testing.assert_array_equal(actions[k],hidden[k])
    h=u['prior'];variants={}
    for k in TRANSACTIONS:
        key={SHADOW:KNOWN,REMOVED:NEW}.get(k,k)
        current=RAW if k in (SHADOW,REMOVED)else key
        prices=h if current==RAW else feedback(t,h,current)
        delta=(hidden if k in NOREAD else actions)[key]
        result_=replay(z,idx,seen,delta,prices,u,k)
        variants[k]=result_
    check(first,variants[RAW])
    for k in NOREAD:
        assert not variants[k]['asked'].any()
    return variants,valid,terms


def stats(t,label,variants,base,order):
    out=[]
    for k,v in variants.items():
        if k not in NOREAD:
            np.testing.assert_array_equal(v['observed'],order['observed'])
            np.testing.assert_array_equal(v['request'],order['request'])
        state_=np.any(v['step']!=0.,axis=0)
        if k not in NOREAD:assert not (state_&~v['observed'][0]).any()
        assert not (state_&~order['asked'][0]).any()
        out.append(dict(task=t,arm=label+'_'+k,n=len(state_),planned=int(order['asked'][0].sum()),
            billed=int(v['asked'][0].sum()),returned=int(v['observed'][0].sum()),
            active=int(state_.sum()),flips=int((v['pred']!=base['pred']).any(0).sum()),
            used_without_delivery=int((state_&~order['observed'][0]).sum())))
    return out


def collect(t,s):
    d,methods,fees=exposure(t,s)
    u=context(t,s);z=u['z']
    np.testing.assert_array_equal(z['ids'],d['ids'])
    out={k:methods[k]for k in (PRIOR,PRIMARY)}
    diaries=[];entries=[]
    for j,actor in AGENTS.items():
        for setting in LEVELS:
            group=actor+'_'+setting;label=j+'_'+setting
            first=methods[group]
            v,valid,terms=read_again(t,s,u,first,fees[group],group)
            diaries.extend(stats(t,label,v,z,first))
            for name,item in v.items():
                if setting==EVEN and name in NOREAD:
                    check(out[j+'_'+FREE+'_'+name],item)
                    continue
                out[label+'_'+name]=item
            for i,jj in zip(*np.nonzero(valid)):
                assert first['request'][0,i]==jj and first['observed'][0,i]
                entries.append(dict(task=t,arm=label,index=int(i),action=int(jj),
                         **{k:float(x[i,jj])for k,x in terms.items()}))
    return out,diaries,entries


def settings(s):
    return dict(script=sha(Path(__file__)),prior=sha(STORAGE),stage=s,seed=SEED,seeds=list(SEEDS),
         sources=sha(acquired(s)),methods=list(TRANSACTIONS),dependencies=[sha(Path(m.__file__))for m in
              (value_knownpart,value_contentscope,value_switchreader,value_livepair)])


def run(s):
    tic=monotonic();cfg=settings(s);p=DIARY/s/'complete.json'
    def suite(t,s):
        out,rows,entries=collect(t,s)
        f=p.parent/(t+'.json');pack=dict(spec=cfg,counts=rows,traces=entries)
        if f.exists():assert read(f)==pack
        else:publish(f,pack)
        return out
    freeze(TRIAL,s,cfg,suite,False)
    if not p.exists():
        docs=[read(p.parent/(t+'.json'))for t in TASKS]
        assert all(x['spec']==cfg for x in docs)
        sources={k:table(p.parent/(k+'.csv'),list(chain.from_iterable(d[k]for d in docs)))
             for k in ('counts','traces')}
        publish(p,dict(spec=cfg,data=sources,source=sha(snapshot(TRIAL,s)),utc=utc(),seconds=monotonic()-tic))
    else:
        q=read(p);assert q['spec']==cfg
        for k,h in q['data'].items():assert h==sha(p.parent/(k+'.csv'))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
