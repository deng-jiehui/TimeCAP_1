"""Calibrate one-sided LLM review of encoder alerts with an empirical recall-loss budget."""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ablation_stats import DATASETS, RUNS, SEEDS, choose_block, read, sha, skill, write
from a0_final_score import contrast, draws, weights
from city_transfer_inputs import OUT as TRANSFER, CITIES
from city_transfer_score import block_length
from forecast_origin_risk_check import candidates, fit
from forecast_revision_reader import OUT as NUMERIC, load
from staged_summary_score import OUT as STAGED, SEED_NAMES, samples
from weather_summary_swap import frozen

OUT=RUNS/'timecap_alert_review_loss10_k5_seed2026'
LOSS=.10
METRICS=('macro_f1','kappa','balanced_accuracy','accuracy')
ARMS=('review','threshold','unprotected','backbone','a0','reader','previous')


def protocol(out):
    out.mkdir(parents=True,exist_ok=True)
    frozen(out/'protocol.json',dict(source=sha(__file__),seed=2026,training_seeds=list(SEEDS),loss_budget=LOSS,
        review='Start from A0. Keep dry decisions and very confident rain predictions. On eligible sites ask the original five-case reader only about a band of low-score positive A0 alerts. Suppress an alert only if the reader predicts dry. Choose the widest band whose calibration vetoes lose at most floor(0.10 * true encoder alerts); exclude tied risk groups at cutoff. No positivity guarantee under time shift.',
        controls='Same recall-loss budget applied to the encoder alone, with no reader; remove the loss safeguard and ask about every encoder alert; standalone A0; always-reader; backbone equals A0 only at enabled sites and reader elsewhere. Compare to previous latest-only numeric cascade. At the observed number of retained alerts, also compare true alerts against top A0 scores offline; never deploy this hindsight budget.',
        eligibility='Earlier positive kappa and fixed-margin permutation p<.05 of A0 and reader. Only binary weather is changed. Prior latest-only numeric cascade has its own existing three-expert skill gate. Unqualified sites remain original five-case reader for intervention arms. Non-weather preserved for task-equal comparison.',
        seven='Development mechanism check inside existing seven-task historical calibration. Fit on first 60% minus a boundary day, assess only last 40%, never open the prior locked select or official test. Archive encoders previously used validation for early stopping. Historical results are exploratory. Earlier split applicable to each task.',
        external='Three previously chosen nonbenchmark sites. Freeze reviews on previous alternating calibration weeks, then collect new external target dates starting 2016-05-15 for 182 calendar days, seven days on/seven off from week one (91 days/site). Only these three city columns. No outcomes used until every prediction and all sample IDs are written. Same source-city encoder and case bank, existing numeric models, local summaries and five-case reader. No original task test observations or labels.',
        uncertainty='5000 paired synchronous date-block draws per calendar or same-index task family; blocks estimated only on calibration. Exact McNemar for correctness. Reports for ensemble and three individual training seeds using a single shared reader answer. No threshold selected using later results.',
        primary='Review versus skill-matched backbone, original five-case reader, deployed previous cascade and threshold-only control. Check task equal macro-F1 and accuracy jointly, report class recall and false alerts. Insufficient evidence if gains are explained by threshold or collapse across time.'))
    shutil.copy(Path(__file__).with_name('requirements.txt'),out/'requirements.txt')


def boundary(p,positive,mistake,allowed):
    if not positive.any():
        return .5
    hit=np.sort(p[positive & mistake])
    # Strict '<' keeps every member of the first unaffordable group.
    return float(hit[allowed]) if len(hit)>allowed else 1.000001


def calibrate(y,p,r):
    positive=p.argmax(1)==1
    true=positive & (y==1)
    allowed=int(np.floor(LOSS*true.sum()))
    return dict(review=boundary(p[:,1],positive,(y==1)&(r==0),allowed) if true.any() else .5,
                threshold=boundary(p[:,1],positive,y==1,allowed) if true.any() else .5,
                hits=int(true.sum()),allowed=allowed)


def route(p,rule,arm,get_reader):
    a=int(np.argmax(p))
    if arm=='reader':
        return get_reader()
    if arm in ('backbone','a0') or a==0:
        return a
    if arm=='threshold':
        return int(p[1]>=rule['threshold'])
    if arm=='unprotected' or p[1]<rule['review']:
        return get_reader()
    return a


def seven():
    for ds in DATASETS:
        ids,y,r,t,packs=samples(STAGED,'archive',ds,'cal')
        p={seed:pair[1] for seed,pair in packs.items()}
        n=int(.6*len(y));train=np.arange(n-1);later=np.arange(n,len(y))
        prior={}
        if ds.startswith('weather'):
            numeric=load(NUMERIC,'archive',ds,'cal',ids)['aligned']
            for seed,vals in numeric.items():
                q=vals[0];cut,limits=fit(y[train],q[train])
                cls,masks=candidates(q,cut,limits)
                prior[seed]=(q,cls,masks['both'])
        for part,ii in [('cal',train),('later',later)]:
            yield part,ds,dict(ids=ids[ii],y=y[ii],r=r[ii],tokens=t[ii],idx=np.arange(len(ii)),
                span=len(ii),p={s:v[ii] for s,v in p.items()},
                prior={s:tuple(x[ii] for x in v) for s,v in prior.items()})


def lock(out,data,region):
    rules={};checks={};blocks={};active=[];pa=[]
    for ds,d in data.items():
        y,r,p=d['y'],d['r'],d['p'];k=p['ensemble'].shape[1]
        predictions={'A0':p['ensemble'].argmax(1),'reader':r}
        if d['prior']:
            predictions['numeric']=(d['prior']['ensemble'][0]>=.5).astype(int)
        checks[ds]={name:skill(y,pred,k,2026) for name,pred in predictions.items()}
        print(region,ds,[(name,round(m['kappa'],3),round(m['balanced_accuracy'],3),round(m['kappa_permutation_p'],4)) for name,m in checks[ds].items()],flush=True)
        blocks[ds]=max(block_length(y!=pred,d['idx']) for pred in predictions.values())
        if not (ds.startswith('weather') or ds in CITIES):
            continue
        good={key:m['kappa']>0 and m['kappa_permutation_p']<.05 for key,m in checks[ds].items()}
        if good['A0'] and good['reader']:
            active.append(ds)
            rules[ds]={seed:calibrate(y,v,r) for seed,v in p.items()}
            if good.get('numeric'): pa.append(ds)
    config=dict(checks=checks,blocks=blocks,eligible=active,previous_eligible=pa,rules=rules,protocol=sha(out/'protocol.json'))
    frozen(out/(region+'_lock.json'),config)
    return config


def score(out,region,data,config):
    start=time.monotonic();dest=out/region;dest.mkdir(exist_ok=False)
    rows=[];metrics=[];paired={};boot={};budget=[]
    groups={}
    for ds in data:
        family='external' if region=='external' else ds.split('_')[0] if ds.startswith(('finance','weather')) else ds
        groups.setdefault(family,[]).append(ds)
    rng=np.random.default_rng(2026)
    for family,sites in groups.items():
        ref=data[sites[0]]
        w=weights(ref['span'],max(config['blocks'][s] for s in sites),rng,5000)[:,ref['idx']]
        for ds in sites:
            d=data[ds];np.testing.assert_array_equal(d['idx'],ref['idx'])
            y,r=d['y'],d['r'];active=ds in config['eligible']
            for seed,p in d['p'].items():
                k=p.shape[1];a=p.argmax(1)
                rule=config['rules'][ds][seed] if active else {}
                for arm in ARMS:
                    called=np.zeros(len(y),bool);pred=np.empty(len(y),int)
                    for i in range(len(y)):
                        def ask():
                            called[i]=True
                            return int(r[i])
                        if arm=='previous' and ds in config['previous_eligible']:
                            _,cls,mask=d['prior'][seed]
                            pred[i]=int(cls[i]) if mask[i] else ask()
                        else:
                            use='reader' if arm=='previous' or (not active and arm!='a0') else arm
                            pred[i]=route(p[i],rule,use,ask)
                    s=draws(y,pred,k,w if seed=='ensemble' else w[:1])
                    s['accuracy']=(w@(y==pred))/w.sum(1) if seed=='ensemble' else np.array([(y==pred).mean()])
                    metrics.append(dict(dataset=ds,seed=seed,arm=arm,n=len(y),calls=int(called.sum()),
                        tokens=int(d['tokens'][called].sum()),alerts=int((pred==1).sum()) if active else None,
                        hits=int(((pred==1)&(y==1)).sum()) if active else None,**{m:s[m][0] for m in METRICS}))
                    if seed=='ensemble':
                        boot[ds,arm]=s
                        rows.append(pd.DataFrame(dict(dataset=ds,id=d['ids'],arm=arm,y=y,pred=pred,called=called)))
                        if active and arm=='review':
                            N=int((pred==1).sum());sorted_pos=np.flatnonzero(a==1)
                            top=sorted_pos[np.argsort(-p[sorted_pos,1],kind='stable')[:N]]
                            budget.append(dict(dataset=ds,alerts=N,review_hits=int((y[pred==1]==1).sum()),rank_hits=int((y[top]==1).sum())))
    tab=pd.DataFrame(metrics);df=pd.concat(rows,ignore_index=True)
    df.to_csv(dest/'predictions.csv',index=False);tab.to_csv(dest/'metrics.csv',index=False)
    pd.DataFrame(budget).to_csv(dest/'matched_alerts.csv',index=False)
    agg=tab.groupby(['seed','arm']).agg({**{m:'mean' for m in METRICS},**{m:'sum' for m in ('n','calls','tokens')}})
    agg.to_csv(dest/'aggregate.csv')
    agg.loc[list(map(str,SEEDS))].groupby('arm')[list(METRICS)].agg(['mean','std']).to_csv(dest/'seed_sensitivity.csv')
    for scope,sites in {'all':list(data),**{d:[d] for d in data},'eligible':config['eligible']}.items():
        if not sites:continue
        frame=df[df.dataset.isin(sites)].pivot(index=['dataset','id','y'],columns='arm',values='pred')
        truth=frame.index.get_level_values('y');ok=frame.review==truth
        for arm in ARMS[1:]:
            ref=frame[arm]==truth
            delta={m:np.mean([boot[s,'review'][m]-boot[s,arm][m] for s in sites],axis=0) for m in METRICS}
            paired[scope+'/'+arm]=contrast(delta,int((ok & ~ref).sum()),int((~ok & ref).sum()))
    write(dest/'paired.json',paired)
    write(dest/'audit.json',dict(seconds=time.monotonic()-start,config=sha(out/(region+'_lock.json')),test_used=False))
    print(agg.loc['ensemble'].round(4),flush=True)


if __name__=='__main__':
    par=argparse.ArgumentParser(description=__doc__);par.add_argument('--out',type=Path,default=OUT)
    opt=par.parse_args()
    with threadpool_limits(limits=1):
        protocol(opt.out)
        parts={'cal':{},'later':{}}
        for part,ds,d in seven():parts[part][ds]=d
        cfg=lock(opt.out,parts['cal'],'seven')
        score(opt.out,'seven',parts['later'],cfg)
