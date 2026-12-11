"""Train local and held-city-out weather event encoders on strictly historical city-days."""
import argparse
import shutil
import time
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from ablation_stats import ROOT, RUNS, SEEDS, read, sha, write
from a0_final_train import SOURCE
from class_exit_replay import CITIES, OUT as PREFIX
from pressure_omission import read_pickle
from residual_case_reader import REPLAY
from weather_source_audit import CACHE, CITIES as STATIONS, VARIABLES
from weather_summary_swap import frozen

OUT=RUNS/'timecap_cross_city_event_leaf15_lr007_it100_logit_seed2026'
REGIONS={'archive':CITIES,'historic':('weather_hs','weather_ny'),'fresh':CITIES}
ARMS=('local','external','external_static','external_sham')


def indices(region, ds):
    dates=np.asarray(read_pickle(ROOT/'dataset/weather/dates.pkl'),dtype='datetime64[D]')
    with np.load(SOURCE/f'{ds}.npz') as z:
        if region=='archive':
            train=z['train_ids'][:-1]
            cal=z['val_ids'][z['calibration']];later=z['val_ids'][z['select']]
            y=z['train_y'][:-1];x=z['train_windows'][:-1]
        else:
            with np.load((PREFIX if region=='fresh' else REPLAY)/ds/'split.npz') as b:
                ix=b['fit'];train=b['ids'][ix];cal=b['ids'][b['cal']];later=b['ids'][b['later']]
            np.testing.assert_array_equal(train,z['train_ids'][ix])
            y=z['train_y'][ix];x=z['train_windows'][ix]
    def days(ids):
        return pd.DatetimeIndex(dates[[int(s.rsplit('_',1)[1]) for s in ids]])
    assert days(train)[-1]+pd.Timedelta(days=1)<days(cal)[0]
    # Archived benchmark has adjacent cal/select target days. Only completed calibration outcomes are used.
    assert days(cal)[-1]+pd.Timedelta(days=1)<=days(later)[0]+pd.Timedelta(days=1)
    return dict(ids=(train,cal,later),dates=tuple(map(days,(train,cal,later))),y=y,x=x)


def encode(x,dates,static=False):
    """Trigonometric wind components avoid discontinuity at 360 degrees."""
    humid,pres,temp,speed,direction=np.moveaxis(x,2,0)
    angle=np.deg2rad(direction)
    fields=np.stack([humid,pres,temp,speed,speed*np.sin(angle),speed*np.cos(angle)],axis=2)
    circ=2*np.pi*dates.dayofyear.to_numpy()/365.25
    feat=[np.sin(circ)[:,None],np.cos(circ)[:,None],fields.mean(1)]
    if not static:
        quarters=fields.reshape(len(x),4,6,-1).mean(2)
        feat.extend([quarters.reshape(len(x),-1),quarters[:,-1]-quarters[:,0],fields.std(1)])
    return np.column_stack(feat)


def source_tables(end):
    # Read only the CSV prefix through the last training target hour, for every source.
    archive=CACHE/'historical_hourly_weather.zip'
    n=int((end+pd.Timedelta(days=2)-pd.Timestamp('2012-10-01 12:00'))/pd.Timedelta(hours=1))
    vals={}
    with zipfile.ZipFile(archive) as z:
        coord=pd.read_csv(z.open('city_attributes.csv')).set_index('City')
        targets={name for name,_ in STATIONS.values()}
        aux=sorted(set(coord.index[coord.Longitude < -50])-targets)
        names=sorted(targets|set(aux))
        for v in [*VARIABLES,'weather_description']:
            with z.open(v+'.csv') as f:
                df=pd.read_csv(f,nrows=n,usecols=['datetime',*names],parse_dates=['datetime']).set_index('datetime')
            assert df.index[-1]==end+pd.Timedelta(days=1,hours=23)
            vals[v]=df if v=='weather_description' else df.ffill()
    return names,aux,vals


def fit_tree(x,y,mask,seed):
    est=HistGradientBoostingClassifier(max_iter=100,learning_rate=.07,max_leaf_nodes=15,min_samples_leaf=25,
            l2_regularization=1.,early_stopping=False,random_state=seed)
    return est.fit(x[mask],y[mask])


def train(region,out,prepared=None):
    started=time.monotonic()
    data={ds:indices(region,ds) for ds in REGIONS[region]} if prepared is None else prepared
    first=next(iter(data.values()))['dates'][0]
    for d in data.values():assert d['dates'][0].equals(first)
    names,aux,raw=source_tables(first[-1])
    grid=pd.date_range(first[0],periods=len(first)*24,freq='h')
    assert grid[::24].equals(first)
    src=[];ys=[];days=[];cities=[];short=[];excluded={}
    # Use a common date-block subsample for every location for each seed.
    for name in names:
        x=np.stack([raw[v].loc[grid,name].to_numpy() for v in VARIABLES],axis=1).reshape(-1,24,5)
        desc=raw['weather_description'].loc[grid+pd.Timedelta(days=1),name]
        wet=(desc.str.strip().str.lower().str.contains('rain',regex=False,na=False)&
             desc.str.strip().str.lower().ne('light rain')).to_numpy().reshape(-1,24).any(1)
        if name not in aux:
            ds='weather_'+next(k for k,v in STATIONS.items() if v[0]==name)
            if ds in data:
                np.testing.assert_array_equal(wet,data[ds]['y'])
                np.testing.assert_allclose(x,data[ds]['x'],rtol=1e-6,atol=1e-5)
            continue
        ok=np.isfinite(x).all((1,2)) & desc.notna().to_numpy().reshape(-1,24).all(1)
        excluded[name]=int((~ok).sum())
        src.append(encode(x[ok],first[ok]));short.append(encode(x[ok],first[ok],True));ys.append(wet[ok])
        days.append(np.flatnonzero(ok));cities.extend([name]*ok.sum())
    src=np.vstack(src);short=np.vstack(short);ys=np.concatenate(ys);days=np.concatenate(days);cities=np.array(cities)
    dest=out/region;dest.mkdir(exist_ok=True)
    frozen(dest/'source.json',dict(aux=aux,drop_missing=excluded,n_external=len(ys),n_local=len(first),
              first=str(first[0].date()),last_train_input=str(first[-1].date()),last_train_label=str((first[-1]+pd.Timedelta(days=1)).date()),
              cal_start=str(next(iter(data.values()))['dates'][1][0].date())))
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        blocks=np.arange(len(first))//7
        selected=rng.choice(np.unique(blocks),size=int(np.ceil(.8*len(np.unique(blocks)))),replace=False)
        keep=np.isin(blocks,selected)
        sham=ys.copy()
        # Preserve source-station and month-of-year prevalence exactly on the actually fitted rows.
        for city in aux:
            for month in range(1,13):
                ix=np.flatnonzero((cities==city)&(first.month.to_numpy()[days]==month)&keep[days])
                sham[ix]=rng.permutation(ys[ix])
        for arm,xx,yy in [('external',src,ys),('external_static',short,ys),('external_sham',src,sham)]:
            est=fit_tree(xx,yy,keep[days],seed)
            joblib.dump(est,dest/f'{arm}_seed{seed}.joblib',compress=2)
        for ds,d in data.items():
            est=fit_tree(encode(d['x'],first),d['y'],keep,seed)
            joblib.dump(est,dest/f'{ds}_local_seed{seed}.joblib',compress=2)
    write(dest/'trained.json',dict(seconds=time.monotonic()-started,train_seed=list(SEEDS),test_used=False))
    print(region,len(aux),'external stations',len(ys),'rows',flush=True)


def main(out):
    out.mkdir(exist_ok=False)
    frozen(out/'protocol.json',dict(encoder='Local and target-excluded North American city encoders. Daily event is any next-day rain description except plain light rain, exactly verified against each target training series. Five observed local numeric channels, means of four successive six-hour bins plus daily mean, variability, first-last quarter change, calendar sin/cos. External encoder never consumes a target station. No external station needed on the prediction day.',
        seed=list(SEEDS),max_leaf_nodes=15,max_iter=100,learning_rate=.07,l2=1.,min_samples_leaf=25,training_fraction=.8,train_block_days=7,
        intervention='Average local and external log odds equally, then learn nonnegative contributions of this numerical evidence and the unchanged strong five-case LLM decision with balanced ridge logistic regression on earlier calibration. Fixed zero threshold. If both possible LLM outcomes give the same label, skip both current summary and classification. This is exactly equivalent to the dense rule.',
        controls='LLM only, A0 plus same learned decoder, local only plus same LLM, external only plus same LLM, equal-weight local + temporally shuffled external labels plus LLM (shuffled separately by city and month), local plus external daily averages with no within-day trajectory plus LLM, full numerical evidence without LLM.',
        comparisons='Seven-task equal macro-F1 vs natural five-case reader, full vs local+LLM and seasonal within-city label shuffle. Four non-weather tasks keep original predictions in all arms. Historical Houston/New York and earliest three-city prefix independently retrain all encoders within each period. Gate on calibration skill of ordinary LLM, A0 and new full numeric predictor. All arms share eligibility. No target-test rows. If eligible, report margins on disagreements and exact computation saved.',
        literature=['https://arxiv.org/abs/2008.00444','https://proceedings.mlr.press/v119/mozannar20b.html','https://arxiv.org/abs/2502.11418'],
        scope='The seven-task historical development periods were previously examined. This compares a changed training-data regime, including the data-matched label shuffle. Three train seeds are date-block subsamples, shared by all matched arms.',script_sha=sha(__file__)))
    shutil.copy(Path(__file__).with_name('requirements.txt'),out/'requirements.txt')
    with threadpool_limits(limits=1):
        for region in REGIONS:train(region,out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args().out)
