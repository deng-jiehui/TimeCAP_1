"""Diagnose why an external-information ranking gain might not improve the original classifier.
Read saved probability arrays only. The repeated development sample is the last phase allowed here.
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
from value_firmness import (PRIMARY,INCUMBENT,PRIOR,origin)
from value_pagebid import deliver
from value_joincheck import reader,mask,DESK,BOOK,path,cfg,SOURCES,DEPTHS
from value_atlas import bank
from value_units import calibrated,temperature
import value_firmness,value_pagebid,value_joincheck,value_units
from scipy.special import expit,logit,ndtri
from scipy.stats import rankdata
from itertools import combinations
import csv

TRIAL='rankscope'
HOME=DESK/'probability_scale'
RULES=('prior','mixed','pooled','direct','increment','concordant','percentile','relative','odds')
SETS=tuple(name+'_'+str(k)for name,k in product(SOURCES,DEPTHS))
SMOOTHING=.5
ACCUMULATE=64
FIRST='marginal_16'
BASIS=(PRIMARY,PRIOR,INCUMBENT)
TINY=1e-9
HALF=.5


@lru_cache(14)
def archive(t,s):
    assert s in (TRAIN,CLOSE)
    f=path(s);q=read(f)
    assert q['cfg']==cfg(s)and q['rows']==sha(f.with_suffix('.csv'))
    z=state(t,s)
    if not mask(t,s):
        assert q['files'][t]=={}
        return {},{}
    pred={'prior':reader.readout(t,s)};info={}
    m,data_=bank(t)
    u=data(t)
    for title,r in q['files'][t].items():
        p=f.parent/t/(r['key']+'.npz')
        log=p.with_suffix('.json')
        assert sha(log)==r['log']and read(log)['file']==sha(p)
        with np.load(p,allow_pickle=False)as a:
            assert str(a['model'])==r['key']
            v=a['p']
        assert v.shape==z['p'].shape
        np.testing.assert_allclose(v.sum(-1),1.,atol=1.e-6)
        at=data_['at'][z['ix']][:,r['views']]
        ok=np.isfinite(data_['x'][z['ix']][:,r['columns']])
        assert np.all((at==0)|(at<z['times'][:,None]))
        info[title]=dict(observed=ok.any(1),documents=(at>0).sum(1),cost=int(r['cost']))
        pred[title]=v
    assert set(pred)=={'prior',*SETS}
    return pred,info


def clr(x):
    v=np.log(np.maximum(x,TINY))
    return v-v.mean(-1,keepdims=True)


def empirical(samples,x):
    # A strictly earlier reference set, half of each tie, Jeffreys smoothing.
    return ((samples<x).sum(-2)+HALF*(samples==x).sum(-2)+SMOOTHING)/(samples.shape[-2]+2*SMOOTHING)


def quantile(target,cdf):
    # Independent empirical inverse for each sample path and class.
    n=target.shape[-2]
    pos=(n*cdf-HALF).clip(0,n-1)
    lo=np.floor(pos).astype(int)
    hi=np.minimum(n-1,lo+1)
    v=np.sort(target,axis=-2)
    first=np.take_along_axis(v,lo[...,None,:],axis=-2)[...,0,:]
    second=np.take_along_axis(v,hi[...,None,:],axis=-2)[...,0,:]
    return first+(pos-lo)*(second-first)


def transport(y,x,now,clock):
    # Match the scale of current forecasts to that of the historical reference, one seed at a time.
    assert y.shape==x.shape and np.all(np.diff(clock)>=0)
    output=[];ratios=[];coverage=[]
    for ix in now:
        hi=np.searchsorted(clock,clock[ix],side='left')
        lo=max(0,hi-ACCUMULATE)
        assert hi>lo and np.max(clock[lo:hi])<clock[ix]
        train=x[:,lo:hi];base=y[:,lo:hi]
        seen=empirical(train,x[:,ix:ix+1])
        raw=empirical(base,y[:,ix:ix+1])
        mapped=quantile(base,seen)
        output.append(mapped);ratios.append(logit(seen)-logit(raw));coverage.append(hi-lo)
    u=np.stack(output,axis=1);r=np.stack(ratios,axis=1)
    return u-u.mean(-1,keepdims=True),r-r.mean(-1,keepdims=True),np.asarray(coverage)


def blend(P,U,V,ids,clock):
    # U has no external evidence. V has exactly the same training support and a retrieval vector.
    p=clr(P);b=clr(U);c=clr(V)
    base=p[:,ids];old=b[:,ids];new=c[:,ids]
    a,ra,n=transport(p,b,ids,clock)
    f,rf,_=transport(p,c,ids,clock)
    value=HALF*(P[:,ids]+V[:,ids])
    B=HALF*(P[:,ids]+U[:,ids])
    result_=dict(prior=(U[:,ids],V[:,ids]),mixed=(B,value),
          pooled=(softmax(HALF*(base+old),-1),softmax(HALF*(base+new),-1)),
          direct=(softmax(a,-1),softmax(f,-1)),
          increment=(P[:,ids],softmax(base+HALF*(f-a),-1)),
          concordant=(P[:,ids],softmax(base+HALF*np.where((f-a)*(new-old)>0.,f-a,0.),-1)),
          percentile=(softmax(HALF*(base+a),-1),softmax(HALF*(base+f),-1)),
          relative=(P[:,ids],softmax(base+HALF*(rf-ra),-1)),
          odds=(P[:,ids],softmax(base+HALF*(new-old),-1)))
    assert tuple(result_)==RULES
    return result_,n


def action(z,a,arr,reads):
    paid=np.ones(len(reads),bool)if a>=0 else np.zeros(len(reads),bool)
    ok=reads&paid
    p=np.where(ok[None,:,None],arr,z['p'])
    idx=np.where(paid,a,-1)
    return deliver(z,idx,ok,p)


def panels(t):
    old=state(t,TRAIN);live=state(t,CLOSE)
    cut=live['times'].min()
    keep=old['end']<cut
    f,_=archive(t,TRAIN);v,info=archive(t,CLOSE)
    if not v:return {}
    times=np.r_[old['times'][keep],live['times']]
    ids=np.arange(keep.sum(),len(times))
    inputs=lambda k:np.concatenate([f[k][:,keep],v[k]],axis=1)
    x=inputs('prior')
    p=np.concatenate([old['p'][:,keep],live['p']],axis=1)
    results={}
    for j,key in enumerate(SETS):
        y=inputs(key)
        pairs,n=blend(p,x,y,ids,times)
        results[key]=dict(values=pairs,seen=info[key]['observed'],count=info[key]['documents'],
                       cost=info[key]['cost'],id=j,memory=n)
    return results


def suite(t,s):
    assert s==CLOSE
    tic=monotonic();panel=panels(t);out={};issuance=[]
    for level in BASIS:
        z=origin(t,s,level)
        out[level]=absent(z)
        for k in SETS:
            if level!=PRIOR and k!=FIRST:continue
            prefix=level+'_'+k+'_'
            bundle=panel.get(k)
            for mode in RULES:
                if level!=PRIOR and mode not in ('increment','concordant','relative','odds'):continue
                for j,label in enumerate(('absent','present')):
                    name=prefix+mode+'_'+label
                    if not bundle:
                        out[name]=absent(z)
                        continue
                    y=bundle['values'][mode][j]
                    if level!=PRIOR:
                        if not j:
                            y=z['p']
                        else:
                            p0=state(t,CLOSE)['p']
                            y=softmax(clr(z['p'])+clr(y)-clr(p0),-1)
                    out[name]=action(z,bundle['id'],y,bundle['seen'])
            if level==PRIOR and bundle:
                issuance.append(dict(task=t,trial=k,billed=bundle['cost']*len(bundle['seen']),
                  receipts=int(bundle['count'].sum()),present=int(bundle['seen'].sum()),
                  minpast=int(bundle['memory'].min()),maxpast=int(bundle['memory'].max())))
    f=HOME/(t+'.json')
    if f.exists():assert read(f)==issuance
    else:publish(f,issuance)
    print(utc(),t,len(out),round(monotonic()-tic,1),flush=True)
    return out


def setting():
    return dict(program=sha(Path(__file__)),source=[sha(path(s))for s in (TRAIN,CLOSE)],
            release=sha(snapshot(OLDER,CLOSE)),strong=sha(snapshot(AUTOMATIC,CLOSE)),
            earlier=sha(records(TRAIN)),live=sha(records(CLOSE)),seed=SEED,seeds=list(SEEDS),past=ACCUMULATE,
            components=[sha(Path(m.__file__))for m in (value_joincheck,reader,value_firmness,value_pagebid)],
            transforms=list(RULES),weight=HALF,probe='high-cost, no query policy')


if __name__=='__main__':
    ArgumentParser().parse_args()
    freeze(TRIAL,CLOSE,setting(),suite,False);review_calibration(TRIAL)
