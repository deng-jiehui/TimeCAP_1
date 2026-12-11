"""Apply the unchanged reliability decoder to the stronger A0 retrieval archive."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ablation_stats import DATASETS, RUNS, SEEDS, metrics, read, sha, write
from a0_final_score import contrast, draws, fusion, weights
from a0_final_train import SOURCE
from harness import jsonl, parse_prediction
from vote_transition import METRICS, possibilities, fit_tables

INPUT = RUNS / 'timecap_a0_llm_hint_k5_t0_seed2026'
OUT = RUNS / 'timecap_vote_transition_a0retrieval_eb8_temp1_seed2026'


def run(out, source, responses):
    start = time.monotonic()
    dest = out / 'evaluation'
    dest.mkdir(exist_ok=False)
    skill = read(responses/'locked.json')
    assert read(responses/'repeat_audit.json') and read(out/'protocol.json')
    expected = pd.read_csv(responses/'evaluation/predictions.csv').set_index('id')
    rows, metrics_rows, saved = {}, [], []
    for part in ('calibration','select'):
        for row in jsonl(responses/f'{part}_responses.jsonl'):
            key = (row['sample_id'],row['arm'])
            assert key not in rows and row['returned_model']==skill['returned_model'] and row['subset']==part
            assert parse_prediction(row['raw'],row['class_names']) == row['prediction']
            rows[key]=row['prediction']
    frozen_tables={}
    for ds in DATASETS:
        with np.load(source/f'{ds}.npz') as z:
            ids,y,prob,cal,sel=(z[k] for k in ('val_ids','val_y','base','calibration','select'))
        k=prob.shape[-1]
        cv=np.array([rows[s,'blind'] for s in ids[cal]])
        vote=np.array([rows[s,'blind'] for s in ids[sel]])
        hint=np.array([rows[s,'hint'] for s in ids[sel]])
        eligible=ds in skill['eligible']
        for seed,p in zip([*map(str,SEEDS),'ensemble'],[*prob,prob.astype(float).mean(0)]):
            trend=np.sign(np.diff(p,axis=0,prepend=p[:1])).astype(int)
            signs=trend[cal].copy()
            signs[0]=0
            tables=fit_tables(y[cal],cv,signs,k,8)
            frozen_tables[ds+'_'+seed]=tables.tolist()
            a0=p[sel].argmax(1)
            predictions=dict(a0=a0,llm=vote,skill_llm=vote if eligible else a0,
                             fixed=fusion(p[sel].astype(float),vote,.05))
            if seed=='ensemble':
                predictions['hint']=hint
                for col,key in [('a0','a0'),('blind','llm'),('hint','hint')]:
                    np.testing.assert_array_equal(expected.loc[ids[sel],col],predictions[key])
            for arm,state in [('conditional',trend[sel]),('static',np.zeros_like(trend[sel]))]:
                possibles=possibilities(p[sel],state,tables)
                active=(possibles!=possibles[:, :1]).any(axis=1) & eligible
                value=possibles[:,0].copy()
                idx=np.flatnonzero(active)
                value[idx]=possibles[idx,vote[idx]]
                predictions[arm]=value if eligible else a0
                if eligible:
                    np.testing.assert_array_equal(value,possibles[np.arange(len(vote)),vote])
                if arm=='conditional':
                    calls=active
            for arm,v in predictions.items():
                m=metrics(y[sel],v,k)
                metrics_rows.append(dict(dataset=ds,model=seed,arm=arm,**{key:m[key] for key in METRICS}))
            if seed=='ensemble':
                saved.append(pd.DataFrame(dict(dataset=ds,id=ids[sel],y=y[sel],classes=k,call=calls,**predictions)))
    write(dest/'tables.json',frozen_tables)
    table=pd.DataFrame(metrics_rows)
    table.to_csv(dest/'metrics.csv',index=False)
    pred=pd.concat(saved)
    pred.to_csv(dest/'predictions.csv',index=False)
    overall=table.groupby(['model','arm'])[list(METRICS)].mean().reset_index()
    overall.to_csv(dest/'seven.csv',index=False)
    rng=np.random.default_rng(2026)
    cache,boot={},{}
    arms=list(saved[0].columns[5:])
    for ds,g in pred.groupby('dataset'):
        family=ds.split('_')[0]
        shared=family in ('weather','finance')
        name=family if shared else ds
        block=max(skill['blocks'][d] for d in DATASETS if d.startswith(family+'_')) if shared else skill['blocks'][ds]
        if name not in cache:
            cache[name]=weights(len(g),block,rng,5000)
        for arm in arms:
            boot[ds,arm]=draws(g.y.to_numpy(),g[arm].to_numpy(),g.classes.iloc[0],cache[name])
    comparison={}
    for group,dslist in {**{d:[d] for d in DATASETS},'seven':DATASETS,'eligible':skill['eligible']}.items():
        g=pred[pred.dataset.isin(dslist)]
        for arm in set(arms)-{'conditional'}:
            a,b=g.conditional==g.y,g[arm]==g.y
            delta={m:np.mean([boot[d,'conditional'][m]-boot[d,arm][m] for d in dslist],axis=0) for m in METRICS}
            comparison[group+'/'+arm]=contrast(delta,int((a&~b).sum()),int((~a&b).sum()))
    write(dest/'paired.json',comparison)
    write(dest/'audit.json',dict(count=len(pred),calls=int(pred.call.sum()),eligible=skill['eligible'],seconds=time.monotonic()-start,
          protocol_sha=sha(out/'protocol.json'),script_sha=sha(__file__),responses_sha=sha(responses/'select_responses.jsonl'),test_used=False))
    print(overall[overall.model=='ensemble'].to_string(index=False))
    for arm in ['a0','llm','skill_llm','static']:
        print(arm,comparison['seven/'+arm])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--responses',type=Path,default=INPUT)
    opt=parser.parse_args()
    run(opt.out,opt.source,opt.responses)
