"""Estimate repeated forecasts of the same event, deferring unstable decisions to the original reader."""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from ablation_stats import DATASETS, RUNS, SEEDS, choose_block, read, sha, skill, write
from a0_final_score import contrast, draws, weights
from cross_city_event_train import REGIONS, STATIONS, encode, indices
from staged_summary_score import OUT as STAGED, SEED_NAMES, samples
from weather_source_audit import VARIABLES
from wind_field_reader import METRICS, observations, windows

OUT = RUNS / 'timecap_forecast_revision_gap0-6-12_shift6_leaf15_it60_seed2026'
LEADS = (0,6,12)
TRAIN = ('aligned','repeat','copied')
ARMS = (*TRAIN,'single','rolling','numeric','reader')


def examples(tables,city,targets,lead):
    # The latest observed hour for any forecast precedes its issue time.
    issue = targets - pd.Timedelta(hours=lead)
    starts = issue - pd.Timedelta(days=1)
    x = np.concatenate([windows(tables[v],starts,[city]) for v in VARIABLES],axis=2)
    assert np.isfinite(x).all()
    angle = issue.hour.to_numpy()*2*np.pi/24
    return np.column_stack([encode(x,issue),np.sin(angle),np.cos(angle),np.full(len(x),lead)])


def labels(tables,city,targets):
    h = windows(tables['rain'],targets,[city])
    assert np.isfinite(h).all()
    return h.max(axis=(1,2)).astype(int)


def fit(out,region,ds,tables):
    pack = indices(region,ds); city=STATIONS[ds.split('_')[1]][0]
    train_dates,cal_dates,later_dates=pack['dates']
    midnight=train_dates+pd.Timedelta(days=1)
    np.testing.assert_array_equal(labels(tables,city,midnight),pack['y'])
    raw=np.concatenate([windows(tables[v],train_dates,[city]) for v in VARIABLES],axis=2)
    np.testing.assert_allclose(raw,pack['x'],rtol=1e-6,atol=1e-5)
    days=midnight[1:-1]
    assert days[0]-pd.Timedelta(hours=36)>=train_dates[0]
    latest_label=days[-1]+pd.Timedelta(hours=41)
    assert latest_label<cal_dates[0] and latest_label<midnight[-1]+pd.Timedelta(days=1)
    refy=labels(tables,city,days)
    trainx=[];trainy=[];copied=[];anchor=[]
    for phase in (0,6,12,18):
        targets=days+pd.Timedelta(hours=phase)
        true=labels(tables,city,targets)
        for lead in LEADS:
            trainx.append(examples(tables,city,targets,lead))
            trainy.append(true);copied.append(refy);anchor.append(LEADS.index(lead))
    xx=np.vstack(trainx); y=np.concatenate(trainy); original=np.concatenate(copied)
    xt_repeat=np.vstack([trainx[i] for i in anchor])
    q=cal_dates.append(later_dates)+pd.Timedelta(days=1)
    # The last two rows forecast earlier *rolling* target windows from the same observations as the aligned revisions.
    query=np.vstack([examples(tables,city,q,g) for g in LEADS]+[examples(tables,city,q-pd.Timedelta(hours=g),0) for g in LEADS[1:]])
    folder=out/region/ds
    folder.mkdir(parents=True)
    write(folder/'data.json',dict(days=len(days),rows=len(y),shifted_target_label_changes=int((y!=original).sum()),
          unique_changes=int((y!=original).sum()//len(LEADS)),unique_phase_windows=int(len(y)//len(LEADS)),
          last_fit_target_hour=str(latest_label),first_cal_input=str(cal_dates[0])))
    start=time.monotonic()
    for seed in SEEDS:
        rng=np.random.default_rng(seed);blocks=np.arange(len(days))//7
        keep=np.isin(blocks,rng.choice(np.unique(blocks),int(np.ceil(.85*len(np.unique(blocks)))),replace=False))
        mask=np.tile(keep,len(trainx))
        for arm in TRAIN:
            X=xt_repeat if arm=='repeat' else xx; label=y if arm=='aligned' else original
            model=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,max_bins=64,min_samples_leaf=30,
                  learning_rate=.07,l2_regularization=1.,early_stopping=False,random_state=seed)
            model.fit(X[mask],label[mask])
            p=model.predict_proba(query)[:,1].reshape(5,len(q))
            np.savez_compressed(folder/f'{arm}_seed{seed}.npz',cal=p[:,:len(cal_dates)],later=p[:,len(cal_dates):],
                    cal_ids=pack['ids'][1],later_ids=pack['ids'][2])
    write(folder/'training.json',dict(seconds=time.monotonic()-start))
    print(region,ds,'trained',flush=True)


def load(out,region,ds,part,ids):
    data={}
    for arm in TRAIN:
        parts=[]
        for s in SEEDS:
            with np.load(out/region/ds/f'{arm}_seed{s}.npz') as z:
                np.testing.assert_array_equal(ids,z[part+'_ids']);parts.append(z[part])
        data[arm]=dict(zip(SEED_NAMES,[np.mean(parts,axis=0),*parts]))
    return data


def cut(y,p):
    values=np.arange(.1,.901,.025)
    return float(values[np.argmax([f1_score(y,p>=v,average='macro',zero_division=0) for v in values])])


def margins(p,thresholds,arm):
    ix=[0] if arm=='single' else [0,3,4] if arm=='rolling' else [0,1,2]
    p=p[ix]; cuts=np.array(thresholds)[ix,None]
    classes=(p>=cuts)
    # Normalise distances to each calibrated boundary by the available probability range.
    gap=np.where(classes,(p-cuts)/(1-cuts),(cuts-p)/cuts)
    scores=np.min(gap,axis=0)
    scores[~np.all(classes==classes[0],axis=0)]=-1.
    return classes[0].astype(int),scores


def calibrate(out,region):
    cfg={};blocks={};comparison=[]
    for ds in DATASETS if region=='archive' else REGIONS[region]:
        ids,y,r,_,packs=samples(STAGED,region,ds,'cal'); y=y[:-1];r=r[:-1]
        blocks[ds]=choose_block(y,r)
        if ds not in REGIONS[region]:continue
        bank=load(out,region,ds,'cal',ids);policies={}
        # Kappa gate uses the predictor with a fixed uncalibrated .5 boundary.
        base=(bank['aligned']['ensemble'][0,:-1]>=.5).astype(int)
        checks={k:skill(y,a,2,2026) for k,a in [('reader',r),('encoder',packs['ensemble'][1][:-1].argmax(1)),('numeric',base)]}
        active=all(v['kappa']>0 and v['kappa_permutation_p']<.05 for v in checks.values())
        blocks[ds]=max(blocks[ds],choose_block(y,base))
        for seed in SEED_NAMES:
            rules={}
            for train in TRAIN:
                p=bank[train][seed][:,:-1]
                cuts=[cut(y,v) for v in p[:3]]
                # Nonaligned forecasts have the *original* zero-lead threshold, not one fit to the wrong target.
                cuts+= [cuts[0],cuts[0]]
                for arm in ([train,'single','rolling'] if train=='aligned' else [train]):
                    cls,score=margins(p,cuts,arm)
                    # Aim for 1/3 of each predicted class. Never accept disagreeing forecasts.
                    gates=[max(0,float(np.quantile(score[cls==k],2/3))) if (cls==k).any() else 2. for k in range(2)]
                    rules[arm]=dict(cuts=cuts,gates=gates)
                if seed=='ensemble':
                    comparison.append(dict(dataset=ds,arm=train,auc=roc_auc_score(y,p[0]),brier=np.mean((p[0]-y)**2),n=len(y)))
            policies[seed]=rules
        cfg[ds]=dict(eligible=active,skill=checks,policies=policies)
    pd.DataFrame(comparison).to_csv(out/f'{region}_calibration.csv',index=False)
    write(out/f'{region}_lock.json',dict(cities=cfg,blocks=blocks))


def evaluate(out,region):
    cfg=read(out/f'{region}_lock.json'); tasks=DATASETS if region=='archive' else REGIONS[region]
    allrows=[];rows=[];ts={};cache={};rng=np.random.default_rng(2026)
    for ds in tasks:
        ids,y,r,tokens,_=samples(STAGED,region,ds,'later')
        city=cfg['cities'].get(ds,{});active=city.get('eligible',False)
        if active:bank=load(out,region,ds,'later',ids)
        fam=ds.split('_')[0];key=fam if fam in ('weather','finance') else ds
        coord=[s.rsplit('_',1)[-1] for s in ids]
        if key not in cache:
            b=max(v for d,v in cfg['blocks'].items() if d.split('_')[0]==fam) if key==fam else cfg['blocks'][ds]
            cache[key]=(coord,weights(len(y),b,rng,5000))
        pos,w=cache[key];assert coord==pos
        for seed in SEED_NAMES:
            for arm in ARMS:
                pred=r.copy();call=np.ones(len(y),bool)
                if active and arm!='reader':
                    source=arm if arm in TRAIN else 'aligned'
                    p=bank[source][seed];policy=city['policies'][seed]['aligned' if arm=='numeric' else arm]
                    cls,score=margins(p,policy['cuts'],arm)
                    call=score<np.array(policy['gates'])[cls] if arm!='numeric' else np.zeros(len(y),bool)
                    pred=cls.copy();pred[call]=r[call]
                v=draws(y,pred,3 if fam=='finance' else 2,w);v['accuracy']=(w@(pred==y))/w.sum(1)
                rows.append(dict(dataset=ds,seed=seed,arm=arm,n=len(y),calls=int(call.sum()),tokens=int(tokens[call].sum()),
                            **{m:v[m][0] for m in METRICS}))
                if seed=='ensemble':
                    ts[ds,arm]=v
                    allrows.append(pd.DataFrame(dict(dataset=ds,id=ids,y=y,arm=arm,pred=pred,called=call)))
    table=pd.DataFrame(rows);frame=pd.concat(allrows);results={}
    for scope,dslist in [('all',tasks),('active',[d for d in tasks if cfg['cities'].get(d,{}).get('eligible')]),*[(d,[d]) for d in tasks]]:
        if not dslist:continue
        pivot=frame[frame.dataset.isin(dslist)].pivot(index=['dataset','id','y'],columns='arm',values='pred')
        truth=pivot.index.get_level_values('y')
        for arm in ARMS[1:]:
            delta={m:np.mean([ts[d,'aligned'][m]-ts[d,arm][m] for d in dslist],axis=0) for m in METRICS}
            ours,other=pivot.aligned==truth,pivot[arm]==truth
            results[scope+'/'+arm]=contrast(delta,int((ours&~other).sum()),int((~ours&other).sum()))
    dest=out/region/'evaluation';dest.mkdir()
    frame.to_csv(dest/'predictions.csv',index=False);table.to_csv(dest/'metrics.csv',index=False)
    agg=table.groupby(['seed','arm']).agg({**{m:'mean' for m in METRICS},'calls':'sum','tokens':'sum'}).reset_index()
    agg.to_csv(dest/'aggregate.csv',index=False);write(dest/'paired.json',results)
    agg[agg.seed!='ensemble'].groupby('arm')[list(METRICS)].agg(['mean','std']).to_csv(dest/'seed_sensitivity.csv')
    print(region,agg.query("seed=='ensemble'")[['arm','macro_f1','accuracy','calls']].to_string(index=False),flush=True)


def main(out):
    start=time.monotonic()
    out.mkdir(exist_ok=False)
    write(out/'protocol.json',dict(seeds=SEEDS,source=sha(__file__),phase_hours=[0,6,12,18],lead_hours=list(LEADS),
          objective='A low-cost numerical branch uses three successive issues targeting exactly the same future 24-hour event. Accept stable confident predictions before generating a summary; otherwise use unchanged strong A0 top-five LLM.',
          training='Same target-city raw five variables only. Four target phases per date; 24-hour input precedes each issue and target starts 0, 6 or 12 hours later. Realigned observations of rain used only as training targets. Each day represented equally. All target hours strictly within original training calendar. Same 3 seeds use same 85% 7-day subsamples for matched 60-round depth-limited histogram models.',
          ablations='Repeat original midnight targets and histories to same row count; train on shifted histories but copy midnight labels; only latest forecast; agreement of three forecasts issued at the same times but each predicting its own rolling 24-hour target. Original reader and numerical branch alone. Coverage target 1/3 per predicted class on calibration, only agreed labels allowed in multi-issue arms.',
          metrics='Equal task macro-F1, accuracy, kappa and balanced accuracy, matched chronological bootstrap interval, exact McNemar, class calls. Three nonoverlapping historical outcome periods. No official test. All policies locked before scoring.',
          params=dict(max_iter=60,max_leaf_nodes=15,max_bins=64,learning_rate=.07,min_samples_leaf=30,l2=1,cal_cut_grid=[.1,.9,.025])))
    shutil.copy(Path(__file__).with_name('requirements.txt'),out/'requirements.txt')
    end=max(indices(reg,ds)['dates'][2][-1] for reg,group in REGIONS.items() for ds in group)
    _,tables=observations(end)
    for v in VARIABLES:tables[v]=tables[v].ffill()
    for reg,group in REGIONS.items():
        for ds in group:fit(out,reg,ds,tables)
        calibrate(out,reg)
    for reg in REGIONS:evaluate(out,reg)
    write(out/'audit.json',dict(seconds=time.monotonic()-start,test_used=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    with threadpool_limits(limits=1):
        main(parser.parse_args().out)
