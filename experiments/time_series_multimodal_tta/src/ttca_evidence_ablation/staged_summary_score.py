"""Evaluate the raw/summary/reader cascade with lazy access to each expensive view."""
import argparse
import hashlib
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from ablation_stats import DATASETS, RUNS, SEEDS, choose_block, read, sha, skill, write
from a0_final_score import contrast, draws, weights
from a0_final_train import SOURCE
from class_exit_replay import CITIES, OUT as PREFIX
from frozen_fifth_replay import OUT as HOUSTON
from harness import jsonl
from residual_case_reader import REPLAY
from single_case_temporal_replay import OUT as NEW_YORK
from staged_summary_train import OUT
from vote_transition_a0retrieval import INPUT
from weather_summary_swap import frozen

ARCHIVE=RUNS/'timecap_a0_final_vs_timecap_d64_lr-3e4_bs-32_ep-12_seed2026/archive_replay'
SEED_NAMES=('ensemble',*map(str,SEEDS))
ARMS=('staged','no_agreement','raw_only','post_only','random','always')
METRICS=('macro_f1','kappa','balanced_accuracy','accuracy')


def samples(out,region,ds,part):
    if region=='archive':
        key='calibration' if part=='cal' else 'select'
        with np.load(SOURCE/f'{ds}.npz') as z,np.load(ARCHIVE/f'{ds}.npz') as a:
            np.testing.assert_array_equal(z['val_ids'],a['ids'])
            ix=z[key]
            ids=z['val_ids'][ix];y=z['val_y'][ix];raw=a['archive_no_text'][:,ix];post=z['base'][:,ix]
        logs=[r for r in jsonl(INPUT/f'{key}_responses.jsonl') if r['dataset']==ds and r['arm']=='blind']
    else:
        fresh=region=='fresh'
        folder=(PREFIX if fresh else REPLAY)/ds
        with np.load(folder/'split.npz') as split,np.load(SOURCE/f'{ds}.npz') as z:
            ix=split[part];ids=split['ids'][ix];y=z['train_y'][ix]
            np.testing.assert_array_equal(ids,z['train_ids'][ix])
        if fresh:
            logs=jsonl(PREFIX/f'{ds}_{part}_responses.jsonl')
        elif ds=='weather_hs':
            logs=jsonl(HOUSTON/f'{ds}_{part}_responses.jsonl')
            if part=='later':
                base_hashes={m['base'] for m in read(HOUSTON/f'{ds}_manifest.json')}
                logs=[r for r in logs if r['prompt_hash'] in base_hashes]
        else:
            path='cal_base_responses.jsonl' if part=='cal' else 'later_responses.jsonl'
            logs=[r for r in jsonl(NEW_YORK/path) if r['arm']=='base']
        raw=[];post=[]
        for seed in SEEDS:
            raw_path=out/(('fresh' if fresh else 'historic')+'_'+ds)/f'seed{seed}.npz'
            with np.load(raw_path) as z:
                np.testing.assert_array_equal(ids,z[part+'_ids']);raw.append(z[part])
            with np.load(folder/(f'seed{seed}.npz' if fresh else f'full_seed{seed}.npz')) as z:
                post.append(z['p'][ix] if fresh else z[part])
        raw=np.stack(raw);post=np.stack(post)
    assert len(logs)==len(ids) and all(r['returned_model']=='deepseek-v4-1-flash-261017' for r in logs)
    by_id={r['sample_id']:r for r in logs}
    llm=np.array([by_id[i]['prediction'] for i in ids]);tokens=np.array([by_id[i]['usage']['total_tokens'] for i in ids])
    packs={k:(a,b) for k,a,b in zip(SEED_NAMES,[raw.mean(0),*raw],[post.mean(0),*post])}
    return ids,y,llm,tokens,packs


def quantiles(score,label,k,q):
    return [float(np.quantile(score[label==i],q)) if np.any(label==i) else 2. for i in range(k)]


def calibrate(raw,post):
    c,d=raw.argmax(1),post.argmax(1)
    a,b=raw.max(1),post.max(1)
    k=raw.shape[1]
    pre=quantiles(a,c,k,5/6)
    remain=a<np.array(pre)[c]
    corroboration=np.where(c==d,np.minimum(a,b),-1.)
    return dict(pre=pre,raw=quantiles(a,c,k,2/3),post=quantiles(b,d,k,2/3),
                corroboration=quantiles(corroboration[remain],d[remain],k,.8),
                confidence=quantiles(b[remain],d[remain],k,.8))


def prediction(raw,get_summary_prediction,get_reader,cs,arm,sid):
    c=int(raw.argmax());a=raw[c]
    if arm=='random':
        h=int.from_bytes(hashlib.sha256(f'2026/{sid}'.encode()).digest()[:8],'big')/2**64
    if ((arm=='raw_only' and a>=cs['raw'][c]) or
        (arm in ('staged','no_agreement') and a>=cs['pre'][c]) or (arm=='random' and h<1/6)):
        return c
    post=get_summary_prediction()
    d=int(post.argmax());b=post[d]
    if ((arm=='staged' and c==d and min(a,b)>=cs['corroboration'][d]) or
        (arm=='no_agreement' and b>=cs['confidence'][d]) or
        (arm=='post_only' and b>=cs['post'][d]) or (arm=='random' and h<1/3)):
        return d
    return get_reader()


def freeze(out,region,datasets):
    allowed=set(read(INPUT/'locked.json')['eligible']) if region=='archive' else set(datasets)
    checks={};policies={};blocks={}
    for ds in datasets:
        _,y,llm,_,packs=samples(out,region,ds,'cal')
        raw,post=packs['ensemble'];k=raw.shape[1]
        predictions={'raw':raw.argmax(1),'post':post.argmax(1),'llm':llm}
        checks[ds]={n:skill(y,p,k,2026) for n,p in predictions.items()}
        blocks[ds]=max(choose_block(y,p) for p in predictions.values())
        if ds in allowed and all(s['kappa']>0 and s['kappa_permutation_p']<.05 for s in checks[ds].values()):
            policies[ds]={seed:calibrate(*pack) for seed,pack in packs.items()}
    if region=='historic' and 'weather_ny' in policies:
        if 'weather_hs' in policies:policies['weather_ny']=policies['weather_hs']
        else:del policies['weather_ny']
    obj=dict(checks=checks,policies=policies,blocks=blocks,script_sha=sha(__file__))
    frozen(out/f'{region}_lock.json',obj)
    return obj


def run(out,region):
    start=time.monotonic()
    datasets={'archive':DATASETS,'fresh':CITIES,'historic':('weather_hs','weather_ny')}[region]
    lock=freeze(out,region,datasets)
    rec=[];rows=[];boot={};cache={}
    rng=np.random.default_rng(2026)
    for ds in datasets:
        ids,y,llm,tokens,packs=samples(out,region,ds,'later')
        family=ds.split('_')[0]
        group=family if family in ('weather','finance') else ds
        if group not in cache:
            block=max(b for d,b in lock['blocks'].items() if d.split('_')[0]==family)
            cache[group]=weights(len(ids),block,rng,5000)
        w=cache[group];active=ds in lock['policies']
        for seed,(raw,post) in packs.items():
            for arm in ARMS:
                preds=[];summary=np.zeros(len(y),bool);readers=np.zeros(len(y),bool)
                for i,sid in enumerate(ids):
                    def get_post():
                        summary[i]=True
                        return post[i]
                    def get_reader():
                        assert summary[i]
                        readers[i]=True
                        return llm[i]
                    cs=lock['policies'][ds][seed] if active else {}
                    pred=prediction(raw[i],get_post,get_reader,cs,arm if active else 'always',sid)
                    preds.append(pred)
                k=raw.shape[1]
                preds=np.asarray(preds);b=draws(y,preds,k,w);b['accuracy']=(w@(y==preds))/w.sum(1)
                np.testing.assert_allclose(b['macro_f1'][0],f1_score(y,preds,labels=range(k),average='macro',zero_division=0))
                boot[ds,seed,arm]=b
                rec.append(dict(dataset=ds,seed=seed,arm=arm,eligible=active,n=len(y),summaries=int(summary.sum()),
                       classifications=int(readers.sum()),cold_calls=int(summary.sum()+readers.sum()),classification_tokens=int(tokens[readers].sum()),
                       **{m:b[m][0] for m in METRICS}))
                if seed=='ensemble':
                    rows.append(pd.DataFrame(dict(dataset=ds,id=ids,arm=arm,y=y,pred=preds,summary=summary,reader=readers)))
    tab=pd.DataFrame(rec);df=pd.concat(rows)
    totals=tab.groupby(['seed','arm']).agg({**{m:'mean' for m in METRICS},
                        **{m:'sum' for m in ('n','summaries','classifications','cold_calls','classification_tokens')}})
    cmp={}
    groups={'mean':datasets,**{d:[d] for d in datasets}}
    if lock['policies']:groups['eligible']=list(lock['policies'])
    for scope,dslist in groups.items():
        g=df[df.dataset.isin(dslist)].set_index(['dataset','id','arm'])
        ours=g.xs('staged',level='arm');ok=ours.pred==ours.y
        for arm in ARMS[1:]:
            baseline=g.xs(arm,level='arm').loc[ours.index]
            ref=baseline.pred==baseline.y
            dif={m:np.mean([boot[d,'ensemble','staged'][m]-boot[d,'ensemble',arm][m] for d in dslist],axis=0) for m in METRICS}
            cmp[scope+'/'+arm]=contrast(dif,int((ok&~ref).sum()),int((ref&~ok).sum()))
    dest=out/(region+'_evaluation');dest.mkdir(exist_ok=False)
    df.to_csv(dest/'predictions.csv',index=False);tab.to_csv(dest/'metrics.csv',index=False);totals.to_csv(dest/'aggregate.csv')
    totals.loc[list(map(str,SEEDS))].groupby('arm').agg(['mean','std']).to_csv(dest/'seed_sensitivity.csv')
    write(dest/'paired.json',cmp);write(dest/'audit.json',dict(runtime=time.monotonic()-start,lock_sha=sha(out/f'{region}_lock.json'),
            test_used=False,classification_usage='real response usage of selected calls',summary_usage='number of lazy accesses only'))
    print(region,list(lock['policies']),totals.loc['ensemble'].round(4),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--region',choices=['archive','fresh','historic'],required=True)
    run(OUT,parser.parse_args().region)
