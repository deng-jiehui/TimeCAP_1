"""Paired development comparison of final A0, original TimeCAP, and component removals."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from ablation_stats import DATASETS,SEEDS,read,sha,write,metrics,block_indices
from a0_final_train import VARIANTS
from a0_final_replay import ARMS

PRIMARY=[('a0','c0'),('a0','timecap_local'),('a0','p4'),('swap_encoder','timecap_local'),
         ('fixed_full','matched_encoder'),('fixed_fused','matched_fused')]
ARCHIVED=[('archive_full',k) for k in ARMS if k!='archive_full']
FIXED=[('fixed_full','fixed_'+k) for k in VARIANTS if k!='full']
AGAINST_MATCHED=[('fixed_'+k,'matched_encoder') for k in VARIANTS if k!='full']
METRICS=('macro_f1','kappa','balanced_accuracy')


def fusion(p,labels,lam):
    # The stored softmax probabilities recover logits up to a class-independent shift.
    llm=np.eye(p.shape[-1])[labels]
    if lam==1:
        return np.broadcast_to(labels,p.shape[:-1]).copy()
    return ((1-lam)*np.log(np.maximum(p,np.finfo(float).tiny))+lam*llm).argmax(-1)


def load_inputs(run,ds,source,fixed,calibration_only=False):
    with np.load(source/f'{ds}.npz') as d,np.load(fixed/ds/'split.npz') as b:
        ids,y=d['val_ids'],d['val_y']
        cal,sel=b['calibration'],b['select']
        np.testing.assert_array_equal(sel,d['select'])
        np.testing.assert_array_equal(ids,b['val_ids'])
        a0=d['base'].astype(float)
        ntrain=len(b['train'])
    with np.load(source/'original_encoder_comparison_20261109'/f'{ds}_original_predictions.npz') as z:
        np.testing.assert_array_equal(z['val_ids'],ids)
        c0=z['probabilities'].astype(float)
    with np.load(source/f'{ds}_b_predictions.npz') as z:
        np.testing.assert_array_equal(z['val_ids'],ids)
        p4=z['TimeCAP'].astype(int)
    use=np.r_[cal,sel];nc=a0.shape[-1]
    assert a0.shape==c0.shape==(3,len(y),nc) and np.all((p4[use]>=0)&(p4[use]<nc))
    if calibration_only:
        return c0[:,cal],p4[cal],y[cal],nc
    probs={'a0':a0[:,sel],'c0':c0[:,sel]}
    matched=[]
    for seed in SEEDS:
        with np.load(run/'matched_timecap'/ds/f'seed{seed}.npz') as z:
            assert z['prob'].shape==(len(y),nc)
            matched.append(z['prob'][sel])
    probs['matched_encoder']=np.stack(matched).astype(float)
    with np.load(run/'archive_replay'/f'{ds}.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        probs.update({arm:z[arm][:,sel].astype(float) for arm in ARMS})
    for arm in VARIANTS:
        values=[]
        for seed in SEEDS:
            if arm=='full':
                with np.load(fixed/ds/f'seed{seed}.npz') as z:
                    pred=z['a0'][ntrain:]
            else:
                with np.load(run/ds/f'{arm}_seed{seed}.npz') as z:
                    pred=z['prob']
            assert pred.shape==(len(y),nc)
            values.append(pred[sel])
        probs['fixed_'+arm]=np.stack(values).astype(float)
    for pr in probs.values():
        assert np.isfinite(pr).all() and not (pr<0).any()
        np.testing.assert_allclose(pr.sum(-1),1,atol=1e-6)
    return ids[sel],y[sel],p4[sel],probs,nc


def weights(n,length,rng,reps):
    idx=np.stack([block_indices(n,length,rng) for _ in range(reps)])
    bins=idx+np.arange(reps)[:,None]*n
    return np.vstack([np.ones(n),np.bincount(bins.ravel(),minlength=n*reps).reshape(reps,n)])


def draws(y,p,k,w):
    cms=(w@np.eye(k*k)[y*k+p]).reshape(-1,k,k)
    actual=cms.sum(2);pred=cms.sum(1);diag=cms.diagonal(axis1=1,axis2=2)
    n=actual.sum(1)
    f1=(2*diag/np.maximum(actual+pred,1)).mean(1)
    ba=(diag/np.maximum(actual,1)).sum(1)/(actual>0).sum(1)
    chance=(actual*pred).sum(1)/n**2
    kap=np.divide(diag.sum(1)/n-chance,1-chance,out=np.zeros_like(chance),where=chance<1)
    return dict(macro_f1=f1,kappa=kap,balanced_accuracy=ba)


def contrast(delta,corrected,spoiled):
    return dict(metrics={k:dict(delta=float(v[0]),ci95=np.quantile(v[1:],[.025,.975]).tolist()) for k,v in delta.items()},
                corrected=corrected,spoiled=spoiled,
                exact_mcnemar_p=float(binomtest(corrected,corrected+spoiled).pvalue) if corrected+spoiled else 1.)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    opt=p.parse_args();run=opt.run;start=time.monotonic()
    config=read(run/'protocol.json');source=Path(config['source']);fixed=Path(config['fixed_run'])
    old=read(source/'a_locked.json')
    out=run/'evaluation'
    out.mkdir(exist_ok=False)
    # One lambda is calibrated on C0 only and held fixed when substituting A0.
    grid=np.arange(21)/20
    scores=np.zeros(len(grid))
    for ds in old['eligible']:
        c0,p4,y,nc=load_inputs(run,ds,source,fixed,True)
        for j,lam in enumerate(grid):
            pr=fusion(c0.mean(0),p4,lam)
            scores[j]+=metrics(y,pr,nc)['macro_f1']/len(old['eligible'])
    lam=float(grid[np.argmax(scores)])
    write(out/'locked.json',dict(lambda_value=lam,grid=grid.tolist(),calibration_scores=scores.tolist(),eligible=old['eligible'],
          selection='calibration Macro-F1 using original encoder only, smaller lambda on ties; fixed lambda and shared P4 predictions for encoder substitution; ensemble averages probabilities before log transformation',
          blocks=old['blocks'],reps=5000,seed=2026,p4_protocol=read(source/'b_protocol.json'),
          p4_responses_sha256=sha(source/'b_baseline_responses.jsonl'),script_sha=sha(__file__)))
    llm={}
    for line in (source/'b_baseline_responses.jsonl').read_text().splitlines():
        row=json.loads(line)
        assert (row['temperature'],row['top_p'],row['seed'],row['max_tokens'])==(0.,1.,2026,600)
        assert row['requested_model']=='deepseek-v4-flash'
        assert (row['dataset'],row['sample_id']) not in llm
        llm[(row['dataset'],row['sample_id'])]=row['prediction']
    pairs=PRIMARY+ARCHIVED+FIXED+AGAINST_MATCHED
    rng=np.random.default_rng(2026); samples={}; by_dataset={}; absolute=[]; daily=[]
    for ds in DATASETS:
        ids,y,p4,probs,nc=load_inputs(run,ds,source,fixed)
        np.testing.assert_array_equal(p4,[llm[(ds,i)] for i in ids])
        scores={};predictions={};by_dataset[ds]={}
        w=weights(len(y),old['blocks'][ds],rng,5000)
        for j,key in enumerate([*map(str,SEEDS),'ensemble']):
            vectors={k:(v.mean(0) if key=='ensemble' else v[j]) for k,v in probs.items()}
            preds={k:v.argmax(-1) for k,v in vectors.items()}
            preds['timecap_local']=fusion(vectors['c0'],p4,lam)
            preds['swap_encoder']=fusion(vectors['a0'],p4,lam)
            preds['fixed_fused']=fusion(vectors['fixed_full'],p4,lam)
            preds['matched_fused']=fusion(vectors['matched_encoder'],p4,lam)
            if key=='ensemble':
                preds['p4']=p4
            for arm,pred in preds.items():
                m=metrics(y,pred,nc)
                absolute.append(dict(dataset=ds,model=key,arm=arm,n=len(y),**{k:m[k] for k in METRICS}))
                if key=='ensemble':
                    scores[arm]=draws(y,pred,nc,w)
                    np.testing.assert_allclose([scores[arm][k][0] for k in METRICS],[m[k] for k in METRICS])
            daily.extend(dict(dataset=ds,model=key,id=i,y=int(y[pos]),**{a:int(v[pos]) for a,v in preds.items()}) for pos,i in enumerate(ids))
            if key=='ensemble':
                predictions=preds
        for a,b in pairs:
            name=f'{a}-{b}'
            d={k:scores[a][k]-scores[b][k] for k in METRICS}
            ca,cb=predictions[a]==y,predictions[b]==y
            good,bad=int((ca&~cb).sum()),int((~ca&cb).sum())
            by_dataset[ds][name]=contrast(d,good,bad)
            samples.setdefault(name,{})[ds]=(d,good,bad)
    groups={'seven':list(DATASETS),'nonfinance':[k for k in DATASETS if not k.startswith('finance')],'eligible':old['eligible']}
    equal={}
    for g,dss in groups.items():
        equal[g]={}
        for name,vals in samples.items():
            d={k:np.mean([vals[ds][0][k] for ds in dss],axis=0) for k in METRICS}
            equal[g][name]=contrast(d,sum(vals[ds][1] for ds in dss),sum(vals[ds][2] for ds in dss))
    pd.DataFrame(absolute).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(daily).to_csv(out/'predictions.csv',index=False)
    write(out/'paired.json',dict(by_dataset=by_dataset,equal=equal,seconds=time.monotonic()-start))


if __name__=='__main__':
    with threadpool_limits(1):
        main()
