"""Validate phase-aligned supervision of the latest numerical forecast across 27 non-TimeCAP cities."""
import argparse
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from ablation_stats import RUNS, SEEDS, choose_block, sha, skill, write
from a0_final_score import contrast, draws, weights
from cross_city_event_train import STATIONS, VARIABLES, encode
from forecast_revision_reader import LEADS, TRAIN, cut
from weather_source_audit import CACHE
from wind_field_reader import windows

OUT=RUNS/'timecap_forecast_origin_27cities_shift6_leaf15_it60_seed2026'
FIRST='2013-01-01'
LAST='2016-05-12'


def data():
    path=CACHE/'historical_hourly_weather.zip'
    with zipfile.ZipFile(path) as arc:
        loc=pd.read_csv(arc.open('city_attributes.csv')).set_index('City')
        names=sorted(set(loc.index[loc.Longitude< -50])-{s for s,_ in STATIONS.values()})
        assert len(names)==27
        fields={}
        # The last evaluated original-day event ends at 23:00 on LAST.
        stop=pd.Timestamp(LAST)+pd.Timedelta(hours=23)
        count=int((stop-pd.Timestamp('2012-10-01 12:00'))/pd.Timedelta(hours=1))+1
        for v in [*VARIABLES,'rain']:
            with arc.open(('weather_description' if v=='rain' else v)+'.csv') as file:
                tab=pd.read_csv(file,usecols=['datetime',*names],nrows=count,parse_dates=['datetime']).set_index('datetime')
            assert tab.index.is_unique and tab.index[-1]==stop
            if v=='rain':
                def wet(s):
                    d=s.str.strip().str.lower()
                    return (d.str.contains('rain',na=False,regex=False)&d.ne('light rain')).astype(float).where(d.notna())
                fields[v]=tab.apply(wet)
            else:fields[v]=tab.ffill(limit=6)
    return names,fields


def xy(fields,city,t,gap):
    issue=t-pd.Timedelta(hours=gap);start=issue-pd.Timedelta(days=1)
    x=np.concatenate([windows(fields[k],start,[city]) for k in VARIABLES],axis=2)
    x=encode(x,issue)
    phase=issue.hour.to_numpy()*2*np.pi/24
    wet=windows(fields['rain'],t,[city])[:,:,0]
    y=np.max(wet,axis=1)
    return np.column_stack([x,np.sin(phase),np.cos(phase),np.full(len(t),gap)]),y


def train_city(out,ds,fields,dates,save_for_transfer=False):
    a,b=int(.6*len(dates)),int(.8*len(dates))
    fit=dates[:a-2];cal=dates[a+1:b-1];ev=dates[b+1:]
    assert fit[-1]+pd.Timedelta(hours=41)<cal[0]-pd.Timedelta(days=1)
    assert cal[-1]+pd.Timedelta(hours=23)<ev[0]-pd.Timedelta(days=1)
    x=[];y=[]
    for phase in [0,6,12,18]:
        t=fit+pd.Timedelta(hours=phase)
        for gap in LEADS:
            xx,yy=xy(fields,ds,t,gap);x.append(xx);y.append(yy)
    x=np.stack(x);y=np.stack(y)
    good=np.isfinite(y).all(0)&np.isfinite(x).all((0,2))
    Xc,yc=xy(fields,ds,cal,0);Xe,ye=xy(fields,ds,ev,0)
    mc=np.isfinite(yc)&np.isfinite(Xc).all(1);me=np.isfinite(ye)&np.isfinite(Xe).all(1)
    Xc,yc=Xc[mc],yc[mc].astype(int);Xe,ye=Xe[me],ye[me].astype(int)
    assert np.unique(yc).size==2 and np.unique(ye).size==2
    rows=[]; calibration=[]
    folder=out/ds.replace(' ','_');folder.mkdir()
    for arm in TRAIN:
        xx=x if arm!='repeat' else x[np.tile(np.arange(3),4)]
        yy=y if arm=='aligned' else np.repeat(y[:1],12,axis=0)
        ps=[]
        for seed in SEEDS:
            rng=np.random.default_rng(seed);blocks=np.arange(len(fit))//7
            keep=np.isin(blocks,rng.choice(np.unique(blocks),int(np.ceil(.85*len(np.unique(blocks)))),replace=False))&good
            model=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,max_bins=64,min_samples_leaf=30,
                learning_rate=.07,l2_regularization=1.,early_stopping=False,random_state=seed)
            model.fit(xx[:,keep,:].reshape(-1,xx.shape[-1]),yy[:,keep].ravel().astype(int))
            if save_for_transfer:
                import joblib
                joblib.dump(model,folder/f'{arm}_seed{seed}.joblib',compress=2)
            pred=model.predict_proba(np.vstack([Xc,Xe]))[:,1]
            ps.append(pred)
        for seed,v in zip(['ensemble',*map(str,SEEDS)],[np.mean(ps,axis=0),*ps]):
            pc,pe=np.split(v,[len(yc)])
            if save_for_transfer:
                calibration.append(pd.DataFrame(dict(dataset=ds,date=cal[mc],arm=arm,seed=seed,y=yc,p=pc)))
            t=cut(yc,pc)
            if arm=='repeat' and seed=='ensemble':
                check=skill(yc,(pc>=.5).astype(int),2,2026);block=choose_block(yc,pc>=t)
            rows.append(pd.DataFrame(dict(dataset=ds,date=ev[me],arm=arm,seed=seed,y=ye,p=pe,pred=(pe>=t).astype(int),threshold=t)))
    if save_for_transfer:
        pd.concat(calibration).to_csv(folder/'calibration.csv',index=False)
    pd.concat(rows).to_csv(folder/'predictions.csv',index=False)
    meta=dict(train_days=int(good.sum()),cal_days=int(mc.sum()),eval_days=int(me.sum()),base_skill=check,block=block,
              last_train_event_hour=str(fit[-1]+pd.Timedelta(hours=41)),first_cal_input=str(cal[0]-pd.Timedelta(days=1)))
    write(folder/'lock_and_coverage.json',meta)
    return pd.concat(rows),meta


def score(out,frame,meta,dates):
    shared=weights(len(dates),max(v['block'] for v in meta.values()),np.random.default_rng(2026),5000)
    scores={};table=[]
    for (ds,arm,seed),g in frame.groupby(['dataset','arm','seed']):
        ii=dates.get_indexer(g.date);assert (ii>=0).all()
        w=shared[:,ii] if seed=='ensemble' else shared[:1,ii]
        y=g.y.to_numpy();p=g.p.to_numpy();pred=g.pred.to_numpy()
        assert (w.sum(1)>0).all()
        v=draws(y,pred,2,w);v['accuracy']=w@(y==pred)/w.sum(1)
        v['brier']=w@((p-y)**2)/w.sum(1)
        table.append(dict(dataset=ds,arm=arm,seed=seed,n=len(y),**{k:z[0] for k,z in v.items()}))
        if seed=='ensemble':scores[ds,arm]=v
    table=pd.DataFrame(table);table.to_csv(out/'metrics.csv',index=False)
    eligible=[ds for ds,m in meta.items() if m['base_skill']['kappa']>0 and m['base_skill']['kappa_permutation_p']<.05]
    results={}; aggs=[]
    for scope,group in [('all',list(meta)),('skilled',eligible)]:
        if not group:continue
        agg=table[table.dataset.isin(group)].groupby(['arm','seed'])[['macro_f1','balanced_accuracy','kappa','accuracy','brier']].mean()
        aggs.append(agg.reset_index().assign(scope=scope))
        piv=frame[(frame.seed=='ensemble')&frame.dataset.isin(group)].pivot(index=['dataset','date','y'],columns='arm',values='pred')
        truth=piv.index.get_level_values('y');ok=piv.aligned==truth
        for arm in ('repeat','copied'):
            other=piv[arm]==truth
            diff={k:np.mean([scores[d,'aligned'][k]-scores[d,arm][k] for d in group],axis=0) for k in scores[group[0],arm]}
            results[scope+'/'+arm]=contrast(diff,int((ok&~other).sum()),int((~ok&other).sum()))
    agg=pd.concat(aggs);agg.to_csv(out/'aggregate.csv',index=False)
    agg[agg.seed!='ensemble'].groupby(['scope','arm'])[['macro_f1','balanced_accuracy','kappa','accuracy','brier']].agg(['mean','std']).to_csv(out/'seed_sensitivity.csv')
    write(out/'paired.json',results)
    print(agg.query("scope=='all' and seed=='ensemble'").to_string(index=False),flush=True)
    return eligible


def run(out):
    start=time.monotonic();out.mkdir(exist_ok=False)
    write(out/'protocol.json',dict(seed=2026,train_seeds=SEEDS,source=sha(__file__),dates=[FIRST,LAST],split='60/20/20 timeline; buffers at boundaries',
           cities='All 27 archive North American nonbenchmark cities, equally weighted. No city removed based on results. Some of their older data were previously pooled for a different source-city training experiment.',
           candidate='One current-issue numerical event forecast, trained on 4 issue phases and 3 leads; compare same architecture/rows/seed/dates with exact repeated midnight windows, and with shifted windows carrying copied midnight labels. Primary: paired Macro-F1 and Brier vs each control on midnight targets; original weather task uses midnight as its only issue.',
           base='Numeric component validation only. No summaries, no LLM; this panel does not estimate seven-task performance. Base skill assessed on calibration for the ordinary repeated-midnight model at 0.5 before its threshold selection. Repeated origins never treated as independent days.',
           time='Jointly resample whole calendar-day blocks across all cities; city-specific missing days excluded and weights renormalised. One common maximum of calibration block lengths. Three fixed train seeds. No official test.'))
    shutil.copy(Path(__file__).with_name('requirements.txt'),out/'requirements.txt')
    names,fields=data()
    dates=pd.date_range(FIRST,LAST)
    rows=[];meta={}
    for ds in names:
        daily,meta[ds]=train_city(out,ds,fields,dates)
        rows.append(daily);print(ds,meta[ds]['eval_days'],flush=True)
    eligible=score(out,pd.concat(rows),meta,dates[int(.8*len(dates))+1:])
    write(out/'audit.json',dict(seconds=time.monotonic()-start,cities=len(names),skilled=eligible,test_used=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out)
