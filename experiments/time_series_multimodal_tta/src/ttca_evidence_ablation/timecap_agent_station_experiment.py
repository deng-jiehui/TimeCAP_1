"""An independent station-endpoint test; retain all original arms and four unchanged tasks."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ablation_stats import DATASETS,SEEDS,choose_block,metrics,read,sha,skill,write
from a0_final_score import draws,weights
from issued_analog_data import STATIONS
from later_four_inputs import OUT as FOUR
from run_architecture_fusion import paired_record
from timecap_agent_station_data import OUT,TASKS,PHASE,targets
from timecap_agent_station_fusion import TARGET,classify,fit_head,interval_labels,probabilities
from weather_summary_swap import frozen

ARMS=('v1','raw','raw_cal','forecast','interval','agent')
METRICS=('macro_f1','kappa','balanced_accuracy','accuracy')
CODE=Path(__file__).resolve()


def plan(out):
    files=['timecap_agent_station_'+s+'.py' for s in ('experiment','data','fusion','base')]
    frozen(out/'protocol.json',dict(implementation={f:sha(CODE.with_name(f)) for f in files},seed=2026,seeds=SEEDS,
        split=PHASE,eligibility='Whole-years chronological 60/20/20 with two buffer days before calibration and test. Original v1 skill at p<.05 on station calibration required. Complete prior 24h time series with past-only fill up to 6h; test label requires 22 of 24 hours.',
        target=TARGET,station={t:STATIONS[t] for t in TASKS},fallback='On a different endpoint or unresolved evidence use original TimeCAP v1. The four protected tasks use the physically same frozen predictions on the existing contemporaneous later panel.',
        hypothesis='Per-quarter rain occurrence depends on precipitation amount, temperature and forecast phase. Match station intensity labels to intervals. Compare against raw maximum MOS PoP at .5 and calibrated, day logistic forecast readout trained on same station/day outcomes, original locked v1 including actual frozen encoder/reader on uncertain rows.',
        selection='Eligible station chooses v1, forecast, or interval by calibration Macro-F1 only. Grid .05 to .90 by .025; ties prefer proximity to .5, then incumbent, simpler head. No test outcomes or filtering based on errors. All active and control arms use identical rows.',
        sources='Previous-day 12 UTC MOS (nominal initialization). All candidate fields belong to that single bulletin; observed weather for the incumbent ends before 00 UTC. Training-quarter labels use only train reports. Report both wet-code target shift from TimeCAP city descriptions and the additional station history available to the trained heads.',
        stats='5000 paired moving calendar-day block bootstraps shared across three cities; paired trading-day blocks shared across markets; per-task and seven equal metric differences, exact McNemar and three underlying encoder/fit seeds. New weather test; the other four are a separate published replication with identically zero change.',
        comparisons='Agent vs v1 primary, per-task nondecline and positive equal-task 95% lower F1 bound. Also contrast with raw, calibrated raw, forecast-only and interval head. Do not change after test.'))
    print('Protocol',sha(out/'protocol.json'),flush=True)


def load(out,part,t):
    p=out/part/(t+'.npz')
    assert read(p.with_suffix('.json'))['sha256']==sha(p)
    with np.load(p) as z:
        return {k:z[k] for k in z.files}


def baseline(out,part,t):
    folder=out/part/(t+'_base');p=folder/'base.npz';assert read(folder/'lock.json')['output']==sha(p)
    with np.load(p) as z:return z['positions'],z['v1']


def preflight(out):
    checks={}
    for t in TASKS:
        c=load(out,'cal',t);ix,b=baseline(out,'cal',t)
        ok=np.isfinite(c['y'][ix]);truth=c['y'][ix][ok].astype(int);pred=b[-1,ok]
        s=skill(truth,pred,2,2026)
        checks[t]=dict(skill=s,block=choose_block(truth,pred),eligible=bool(s['kappa']>0 and s['kappa_permutation_p']<.05))
        print(t,s['kappa'],s['balanced_accuracy'],s['kappa_permutation_p'],flush=True)
    frozen(out/'preflight.json',checks)


def fit(out):
    started=time.monotonic();plan(out);preflight(out)
    dest=out/'models';dest.mkdir(exist_ok=False)
    for t,check in read(out/'preflight.json').items():
        tr=load(out,'train',t);ca=load(out,'cal',t);pos,v1=baseline(out,'cal',t)
        ix=pos[np.isfinite(ca['y'][pos])];v1=v1[:,np.isfinite(ca['y'][pos])]
        y=ca['y'][ix].astype(int);daily=tr['y'];quarter=interval_labels(out,t)
        # A complete fully observed four-quarter target must aggregate to its daily target.
        ok=np.isfinite(quarter).all(1)&np.isfinite(daily)
        np.testing.assert_array_equal(quarter[ok].max(1),daily[ok])
        costs={};cuts={};models={}
        policy=dict(task=t,station=STATIONS[t],target=TARGET,models=models,cuts=cuts,chosen='v1',
                    train=len(daily),calibration=len(y),v1_cal=metrics(y,v1[-1],2))
        best=policy['v1_cal']['macro_f1']
        for arm in ('raw_cal','forecast','interval'):
            if arm=='raw_cal':
                p=ca['context'][ix,8]
            else:
                yy=quarter if arm=='interval' else daily
                models[arm]=[fit_head(arm,tr['context'],tr['extended'],tr['days'],yy,s) for s in SEEDS]
                p=probabilities(policy,arm,ca['context'][ix],ca['extended'][ix],ca['days'][ix])[-1]
            def stat(c):
                pred=np.where(np.isfinite(p),p>=c,v1[-1]).astype(int)
                return metrics(y,pred,2)
            cut=float(max(np.round(np.arange(.05,.901,.025),3),key=lambda c:(stat(c)['macro_f1'],-abs(c-.5))))
            cuts[arm]=cut;costs[arm]=stat(cut)
            if arm!='raw_cal' and check['eligible'] and costs[arm]['macro_f1']>best:
                policy['chosen']=arm;best=costs[arm]['macro_f1']
        policy.update(calibration_metrics=costs,block=check['block'],train_hash=sha(out/'train'/(t+'.npz')),
                      calibration_hash=sha(out/'cal'/(t+'.npz')))
        write(dest/(t+'.json'),policy);print(t,policy['chosen'],cuts,best,flush=True)
    write(out/'fit_lock.json',dict(models={t:sha(dest/(t+'.json')) for t in TASKS},plan=sha(out/'protocol.json'),seconds=time.monotonic()-started))


def seal(out):
    plan(out);start=time.monotonic();lock=read(out/'fit_lock.json')
    assert lock['plan']==sha(out/'protocol.json')
    dest=out/'blind';dest.mkdir(exist_ok=False);hashes={}
    for t in DATASETS:
        if t in TASKS:
            path=out/'models'/(t+'.json');assert lock['models'][t]==sha(path)
            rule=read(path);z=load(out,'test',t);assert 'y' not in z
            ix,v1=baseline(out,'test',t);dims=v1.shape
            g=z['context'][ix];extra=z['extended'][ix];days=z['days'][ix]
            ps=dict(v1=v1)
            for arm in ARMS[1:-1]:
                if arm in ('raw','raw_cal'):
                    p=np.broadcast_to(g[:,8],dims)
                else:p=probabilities(rule,arm,g,extra,days)
                cut=.5 if arm=='raw' else rule['cuts'][arm]
                ps[arm]=np.where(np.isfinite(p),p>=cut,v1).astype(int)
            ps['agent']=classify(rule,t,STATIONS[t],TARGET,g,extra,days,lambda i:v1[:,i])
            np.testing.assert_array_equal(ps['agent'],ps[rule['chosen']])
            ids=np.asarray([t+'_'+pd.Timestamp(d).strftime('%Y%m%d') for d in days])
        else:
            path=FOUR/(t+'_blind.npz');assert sha(path)==read(FOUR/(t+'_lock.json'))['predictions']
            with np.load(path) as z:
                ids=z['ids'];days=z['days'];np.testing.assert_array_equal(z['protected'],z['baseline'])
                ps={a:z['protected'] for a in ARMS}
            ix=np.arange(len(ids))
        path=dest/(t+'.npz')
        np.savez_compressed(path,ids=ids,days=days,positions=ix,**ps);hashes[t]=sha(path)
    write(dest/'lock.json',dict(tasks=hashes,fit=sha(out/'fit_lock.json'),seconds=time.monotonic()-start))


def score(out):
    plan(out);src=out/'blind';lock=read(src/'lock.json')
    assert lock['fit']==sha(out/'fit_lock.json') and all(sha(src/(t+'.npz'))==lock['tasks'][t] for t in DATASETS)
    dest=out/'evaluation'
    if dest.exists():raise FileExistsError(dest)
    # Pin all outcome responses before scoring, so a network interruption is recoverable.
    later=pd.read_csv(FOUR/'evaluation/predictions.csv').set_index('id')
    truths={t:targets(out,t,'test') for t in TASKS}
    dest.mkdir();rng=np.random.default_rng(2026);rows=[];sample=[];pairs={};curves={};counts={}
    checks=read(out/'preflight.json')
    weather_length=max(x['block'] for x in checks.values())
    full=pd.date_range(*PHASE['test']);ww=weights(len(full),weather_length,rng,5000);shared={}
    from all_sources_data import OUT as HIST
    blocks=read(HIST/'decision_lock.json')['rules']
    for t in DATASETS:
        with np.load(src/(t+'.npz')) as z:
            dates=pd.DatetimeIndex(z['days']);ids=z['ids'];nc=3 if t.startswith('finance') else 2
            if t in TASKS:
                y=truths[t][z['positions']];ok=np.isfinite(y);length=weather_length
                w=ww[:,full.get_indexer(dates[ok])]
            else:
                y=later.loc[ids,'truth'].to_numpy();ok=np.ones(len(y),bool)
                length=max(blocks[d]['block'] for d in blocks if d.split('_')[0]==t.split('_')[0] and d not in TASKS)
                key=tuple(dates)
                if key not in shared:shared[key]=weights(len(y),length,rng,5000)
                w=shared[key]
            y=y[ok].astype(int)
            counts[t]=dict(input_days=len(ids),scored=len(y),block=int(length))
            results={};p={}
            for arm in ARMS:
                per=z[arm][:,ok];p[arm]=per[-1];results[arm]=draws(y,p[arm],nc,w)
                for seed,pr in zip([*SEEDS,'ensemble'],per):
                    m=metrics(y,pr,nc)
                    rows.append(dict(task=t,arm=arm,seed=str(seed),n=len(y),**{k:m[k] for k in METRICS}))
            pairs[t]={}
            for a in ARMS[:-1]:
                first=p['agent']==y;second=p[a]==y
                r=({k:v-results[a][k] for k,v in results['agent'].items()},int((first&~second).sum()),int((second&~first).sum()))
                pairs[t][a]=paired_record(*r);curves.setdefault(a,[]).append(r)
            sample.extend(dict(task=t,id=i,date=str(d.date()),truth=int(y[j]),**{a:int(p[a][j]) for a in ARMS}) for j,(i,d) in enumerate(zip(ids[ok],dates[ok])))
    equal={k:paired_record({m:np.mean([v[0][m] for v in r],axis=0) for m in r[0][0]},sum(v[1] for v in r),sum(v[2] for v in r)) for k,r in curves.items()}
    result=pd.DataFrame(rows);result.to_csv(dest/'metrics.csv',index=False)
    avg=result.groupby(['arm','seed'])[list(METRICS)].mean();avg.to_csv(dest/'equal.csv')
    result[result.seed!='ensemble'].groupby(['task','arm'])[list(METRICS)].agg(['mean','std']).to_csv(dest/'seeds.csv')
    avg.reset_index().query("seed!='ensemble'").groupby('arm')[list(METRICS)].agg(['mean','std']).to_csv(dest/'equal_seeds.csv')
    pd.DataFrame(sample).to_csv(dest/'predictions.csv',index=False)
    write(dest/'paired.json',dict(tasks=pairs,equal=equal));write(dest/'counts.json',counts)
    print(avg.xs('ensemble',level='seed'),equal['v1'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['plan','fit','seal','score']);p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args()
    with threadpool_limits(1):dict(plan=plan,fit=fit,seal=seal,score=score)[a.stage](a.out)
