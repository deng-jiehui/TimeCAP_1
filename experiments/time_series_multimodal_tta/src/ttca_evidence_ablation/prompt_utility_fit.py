"""Fit the benefit of changing the prompt from observed, paired calibration outcomes."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from ablation_stats import choose_block, read, sha, skill, write
from a0_final_train import SOURCE
from harness import jsonl,parse_prediction
from prompt_utility_data import OUT,INPUT,SEED
from residual_case_reader import data
from weather_summary_swap import frozen

POLICIES=('full','task_only','margin_only','accuracy_gain','permuted')


def collect_rows(out,region,part):
    m=read(out/f'{region}_{part}_inputs.json')
    archive=(region=='archive' and part=='select')
    source=INPUT/'select_responses.jsonl' if archive else out/f'{region}_{part}_responses.jsonl'
    cfg=read(out/'protocol.json')
    responses={(r['sample_id'],r['arm']):r for r in jsonl(source)}
    if not archive:
        assert len(responses)==2*len(m)
    frame=pd.DataFrame(m)
    for arm in ('blind','hint'):
        values=[]
        for row in m:
            r=responses[row['id'],arm]
            assert r['prompt_hash']==row['hashes'][arm] and r['returned_model']==cfg['returned_model']
            assert r['prediction']==parse_prediction(r['raw'],r['class_names'])
            values.append(r['prediction'])
        frame[arm]=values
    labels={}
    if region=='archive':
        for ds in frame.dataset.unique():
            with np.load(SOURCE/f'{ds}.npz') as z:
                ix=z[part]
                labels.update(zip(z['val_ids'][ix],z['val_y'][ix]))
    else:
        _,ids,y,_,_,cal,later=data()
        ix=cal if part=='calibration' else later
        labels=dict(zip(ids[ix],y[ix]))
    assert len(labels)==len(frame)
    frame['y']=[int(labels[i]) for i in frame.id]
    return frame.sort_values(['dataset','position']).reset_index(drop=True)


def utility(y,blind,action,k):
    actual=np.bincount(y,minlength=k)/len(y)
    predicted=np.bincount(blind,minlength=k)/len(y)
    hits=np.bincount(y[y==blind],minlength=k)/len(y)
    den=actual+predicted
    assert np.all(den>0)
    return 2*((action==y).astype(float)-hits[action]/den[action])/(k*den[action])


def features(frame,policy,names):
    cols=[]
    if policy!='task_only':
        cols.append(frame.margin.to_numpy())
        if policy!='margin_only':
            cols.extend([frame.support.to_numpy(),(frame.support*frame.margin).to_numpy()])
    cols.extend([(frame.dataset==ds).to_numpy(dtype=float) for ds in names])
    return np.stack(cols,axis=1)


def advantage(frame,policy,params):
    x=features(frame,policy,params['tasks'])
    z=(x-np.asarray(params['mean']))/np.asarray(params['scale'])
    return params['intercept']+z@np.asarray(params['coef'])


def fit(out,region):
    start=time.monotonic()
    df=collect_rows(out,region,'calibration')
    observed={}
    blocks={}
    gains=np.zeros(len(df))
    shuffled=np.zeros(len(df))
    rng=np.random.default_rng(SEED)
    for d,g in df.groupby('dataset'):
        y=g.y.to_numpy()
        b=g.blind.to_numpy()
        h=g.hint.to_numpy()
        k=3 if d.startswith('finance_') else 2
        observed[d]={arm:skill(y,g[arm].to_numpy(),k,SEED) for arm in ('a0','blind')}
        blocks[d]=max(choose_block(y,b),choose_block(y,g.a0.to_numpy()))
        diff=utility(y,b,h,k)-utility(y,b,b,k)
        gains[g.index]=diff
        shuffled[g.index]=rng.permutation(diff)
    eligible=[d for d,v in observed.items() if all(s['kappa']>0 and s['kappa_permutation_p']<.05 for s in v.values())]
    # The original archive gate was locked on the original calibration responses. Fit only where
    # current calibration also confirms skill, and keep original gate as the outer restriction.
    df['f1_gain']=gains
    df['permuted']=shuffled
    df['accuracy_gain']=(df.hint==df.y).astype(float)-(df.blind==df.y).astype(float)
    df=df[df.dataset.isin(eligible)]
    fitted={}
    if len(df):
        names=sorted(eligible)
        size=df.dataset.map(df.dataset.value_counts()).to_numpy()
        w=len(df)/(len(names)*size)
        for policy in POLICIES:
            y=df[policy if policy in ('permuted','accuracy_gain') else 'f1_gain'].to_numpy()
            x=features(df,policy,names)
            mu=np.average(x,weights=w,axis=0)
            sd=np.sqrt(np.average((x-mu)**2,weights=w,axis=0))
            sd=np.where(sd>1e-10,sd,1.)
            z=(x-mu)/sd
            head=Ridge(alpha=10,solver='svd').fit(z,y,sample_weight=w)
            fitted[policy]=dict(tasks=names,mean=mu.tolist(),scale=sd.tolist(),coef=head.coef_.tolist(),
                                intercept=float(head.intercept_))
            np.testing.assert_allclose(advantage(df,policy,fitted[policy]),head.predict(z),atol=1e-12)
    cfg=dict(eligible=eligible,skill=observed,blocks=blocks,models=fitted,seed=SEED,alpha=10,
         source_sha=sha(out/f'{region}_calibration_responses.jsonl'),fit_script_sha=sha(__file__),
         training_rows=len(df),threshold=0)
    frozen(out/f'{region}_fit.json',cfg)
    write(out/f'{region}_fit_runtime.json',dict(seconds=time.monotonic()-start))
    for d,v in observed.items():
        print(d,[(round(m['kappa'],3),round(m['balanced_accuracy'],3),round(m['kappa_permutation_p'],4)) for m in v.values()])
    print('Locked',region,'eligible',eligible)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--region',choices=['archive','internal'],required=True)
    args=p.parse_args()
    fit(args.out,args.region)
