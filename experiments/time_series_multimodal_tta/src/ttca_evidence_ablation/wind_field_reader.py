"""A wind-conditioned spatial encoder supplies the five-case reader with incremental regional odds."""
import argparse
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ablation_stats import DATASETS, RUNS, SEEDS, choose_block, sha, skill, write
from a0_final_score import contrast, draws, weights
from cross_city_event_train import REGIONS, STATIONS, indices
from staged_summary_score import OUT as STAGED, SEED_NAMES, samples
from weather_source_audit import CACHE


OUT = RUNS / 'timecap_wind_field_k4_scale500_c01_seed2026'
FIELDS = ('humidity', 'pressure', 'temperature', 'rain')
MODES = ('local', 'upwind', 'downwind', 'distance', 'shuffled')
ARMS = ('upwind', 'downwind', 'distance', 'shuffled', 'reader', 'numeric')
METRICS = ('macro_f1', 'kappa', 'balanced_accuracy', 'accuracy')


def geometry(coords, city):
    lat, lon = np.deg2rad(coords[['Latitude', 'Longitude']].to_numpy()).T
    i = coords.index.get_loc(city)
    dl = lon - lon[i]
    hav = np.sin((lat-lat[i])/2)**2 + np.cos(lat)*np.cos(lat[i])*np.sin(dl/2)**2
    km = 12742*np.arcsin(np.sqrt(np.clip(hav, 0, 1)))
    bearing = np.arctan2(np.sin(dl)*np.cos(lat), np.cos(lat[i])*np.sin(lat)-np.sin(lat[i])*np.cos(lat)*np.cos(dl))
    neighbors = np.argsort(km)[1:5]
    return coords.index[neighbors].tolist(), km[neighbors], bearing[neighbors]


def observations(end):
    path = CACHE/'historical_hourly_weather.zip'
    first = pd.Timestamp('2012-10-01 12:00')
    stop = end + pd.Timedelta(hours=23)
    n = int((stop-first)/pd.Timedelta(hours=1)) + 1
    tables = {}
    with zipfile.ZipFile(path) as archive:
        coord = pd.read_csv(archive.open('city_attributes.csv')).set_index('City')
        coord = coord[coord.Longitude < -50]
        names = sorted({s for city,_ in STATIONS.values() for s in [city,*geometry(coord,city)[0]]})
        for field in [*FIELDS, 'wind_speed', 'wind_direction']:
            member = ('weather_description' if field=='rain' else field)+'.csv'
            with archive.open(member) as file:
                table = pd.read_csv(file, nrows=n, usecols=['datetime',*names], parse_dates=['datetime']).set_index('datetime')
            assert table.index.equals(pd.date_range(first,stop,freq='h'))
            if field=='rain':
                def wet(col):
                    desc = col.str.strip().str.lower()
                    return (desc.str.contains('rain', regex=False, na=False)&desc.ne('light rain')).astype(float).where(col.notna())
                table = table.apply(wet)
            tables[field] = table
    return coord, tables


def windows(frame, days, cities):
    hours = days.to_numpy()[:,None] + np.arange(24)*np.timedelta64(1,'h')
    assert (hours[:,-1] < (days+pd.Timedelta(days=1)).to_numpy()).all()
    return frame.loc[hours.ravel(),cities].to_numpy().reshape(len(days),24,len(cities))


def quarters(x):
    # No interpolation using future observations; any missing quarter is imputed within training.
    v = x.reshape(len(x),4,6,-1)
    den = np.isfinite(v).sum(2)
    q = np.divide(np.nansum(v,axis=2), den, out=np.full(den.shape,np.nan), where=den>0)
    return np.column_stack([q.reshape(len(x),-1), q[:,-1]-q[:,0]])


def features(coord, tables, city, dates):
    names,dist,bearing = geometry(coord,city)
    speed = windows(tables['wind_speed'],dates,[city])
    wind = np.deg2rad(windows(tables['wind_direction'],dates,[city]))
    strength = np.nan_to_num(speed/(2+speed))*np.nan_to_num(np.cos(wind-bearing))
    base = np.exp(-dist/500)
    direction = {k:base*np.exp(s*2*strength) for k,s in [('upwind',1),('distance',0),('downwind',-1)]}
    local = np.concatenate([windows(tables[f],dates,[city]) for f in FIELDS],axis=2)
    region = np.stack([windows(tables[f],dates,names) for f in FIELDS],axis=-1)
    theta = 2*np.pi*dates.dayofyear.to_numpy()/365.25
    wind_local = np.concatenate([speed,speed*np.sin(wind),speed*np.cos(wind)],axis=2)
    # All arms, including local, can see directional station coverage from geometry alone.
    cov = np.stack([direction[k].sum(-1)/base.sum() for k in ('upwind','downwind')],axis=2)
    common = np.column_stack([np.sin(theta),np.cos(theta),quarters(np.concatenate([local,wind_local,cov],axis=2))])
    area = {}
    for k,w in direction.items():
        w = w[:,:,:,None]
        den = np.sum(w*np.isfinite(region),axis=2)
        aligned = np.divide(np.nansum(w*region,axis=2),den,out=np.full(den.shape,np.nan),where=den>0)
        area[k] = quarters(aligned-local)
    return common,area


def fit(ds,region,coord,tables):
    pack = indices(region,ds)
    dates = pack['dates']
    x,area = features(coord,tables,STATIONS[ds.split('_')[1]][0],dates[0].append(dates[1:]))
    n = len(dates[0]); y = pack['y']
    loc = STATIONS[ds.split('_')[1]][0]
    raw = np.concatenate([windows(tables[f].ffill(),dates[0],[loc]) for f in ('humidity','pressure','temperature','wind_speed','wind_direction')],axis=-1)
    np.testing.assert_allclose(raw,pack['x'],rtol=1e-6,atol=1e-5)
    hours = windows(tables['rain'],dates[0]+pd.Timedelta(days=1),[loc])
    assert np.isfinite(hours).all()
    np.testing.assert_array_equal(hours.max(axis=1).ravel(),y)
    probs = {k:[] for k in MODES}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        blocks = np.arange(n)//7
        chosen = rng.choice(np.unique(blocks),size=int(np.ceil(.85*len(np.unique(blocks)))),replace=False)
        fit_ids = np.flatnonzero(np.isin(blocks,chosen))
        perm = fit_ids.copy()
        for month in range(1,13):
            m = dates[0].month.to_numpy()[fit_ids]==month
            perm[m] = rng.permutation(perm[m])
        for k in MODES:
            if k=='local':
                xx,eval_x=x[fit_ids],x[n:]
            else:
                extra=area['upwind' if k=='shuffled' else k]
                xx=np.column_stack((x[fit_ids],extra[perm if k=='shuffled' else fit_ids]))
                eval_x=np.column_stack((x[n:],extra[n:]))
            model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=seed))
            model.fit(xx,y[fit_ids])
            assert model[-1].n_iter_.max()<1000
            probs[k].append(model.predict_proba(eval_x)[:,1])
    probs={k:np.stack(v) for k,v in probs.items()}
    return pack,probs


def reader_evidence(y,r):
    # Balanced prior: evidence of a reported class is its smoothed class-conditional likelihood ratio.
    cm=np.bincount(2*y+r,minlength=4).reshape(2,2)+1
    likelihood=cm/cm.sum(axis=1,keepdims=True)
    return np.log(likelihood[1]/likelihood[0])


def run(out):
    started=time.monotonic()
    out.mkdir(exist_ok=False)
    write(out/'protocol.json',dict(seeds=SEEDS,source=sha(__file__),C=.1,k=4,scale_km=500,direction_scale=2,
          goal='Wind-conditioned aggregation of prediction-day contemporaneous observations from four geographically nearest archive cities. All weather comes from hours strictly before the target window. Source observations assumed available at hour end.',
          controls='Local only, distance only, reversed direction, true wind weights, upwind features shuffled within calendar month in fit. Shared local weather, rain, wind and directional coverage features in every arm. Logistic model on quarter-day averages, per-seed 85% of 7-day train blocks.',
          integration='Add regional-vs-local log odds difference to class-conditional likelihood ratio of the original five-case reader word on a balanced prior. Unit coefficient fixed beforehand. Weather gate: positive permutation-tested kappa of A0, reader and raw upwind classifier on calibration. Remaining tasks retain the reader. Exact call skipping if both possible reader votes imply the same decision.',
          reporting='Three matched time periods, equal tasks, calibrated time blocks, exact McNemar, individual seeds. No official test. No search over learners or weights.',
          archive=sha(CACHE/'historical_hourly_weather.zip')))
    shutil.copy(Path(__file__).with_name('requirements.txt'),out/'requirements.txt')
    latest=max(indices(region,ds)['dates'][2][-1] for region,group in REGIONS.items() for ds in group)
    coord,tables=observations(latest)
    field={}; diagnostics=[]; calrows=[]
    for region,group in REGIONS.items():
        lock={}; blocks={}
        for ds in DATASETS if region=='archive' else group:
            ids,y,r,_,packs=samples(STAGED,region,ds,'cal')
            blocks[ds]=choose_block(y,r)
            if ds not in group:continue
            pack,probs=fit(ds,region,coord,tables)
            np.testing.assert_array_equal(ids,pack['ids'][1]);n=len(y)
            check={k:skill(y[:-1],pred[:-1],2,2026) for k,pred in [('reader',r),('encoder',packs['ensemble'][1].argmax(1)),
                      ('upwind',(probs['upwind'].mean(0)[:n]>=.5).astype(int))]}
            for k,arr in probs.items():
                p=arr.mean(0)[:n-1]
                diagnostics.append(dict(region=region,dataset=ds,arm=k,n=len(p),auc=roc_auc_score(y[:-1],p),brier=np.mean((p-y[:-1])**2)))
                calrows.append(pd.DataFrame(dict(region=region,dataset=ds,id=ids[:-1],arm=k,y=y[:-1],p=p)))
            lr=reader_evidence(y[:-1],r[:-1])
            eligible=all(s['kappa']>0 and s['kappa_permutation_p']<.05 for s in check.values())
            if eligible:assert lr[0]<0<lr[1]
            names,km,az=geometry(coord,STATIONS[ds.split('_')[1]][0])
            lock[ds]=dict(eligible=eligible,base_skill=check,reader_score=lr.tolist(),sources=names,km=km.tolist(),
                  bearing_deg=np.mod(np.rad2deg(az),360).tolist())
            blocks[ds]=max(blocks[ds],choose_block(y[:-1],(probs['upwind'].mean(0)[:n-1]>=.5).astype(int)))
            field[region,ds]=(pack,{k:v[:,n:] for k,v in probs.items()})
        write(out/(region+'_lock.json'),dict(cities=lock,blocks=blocks))
    pd.DataFrame(diagnostics).to_csv(out/'calibration_metrics.csv',index=False)
    pd.concat(calrows).to_csv(out/'calibration_scores.csv',index=False)
    from ablation_stats import read
    for region,group in REGIONS.items():
        cfg=read(out/(region+'_lock.json')); lock=cfg['cities'];blocks=cfg['blocks'];rng=np.random.default_rng(2026)
        tasks=DATASETS if region=='archive' else group
        allrows=[]; metrics=[]; cache={}; scores={}
        for ds in tasks:
            ids,y,r,tokens,_=samples(STAGED,region,ds,'later')
            eligible=ds in lock and lock[ds]['eligible']
            family=ds.split('_')[0];key=family if family in ('weather','finance') else ds
            pos=[x.rsplit('_',1)[-1] for x in ids]
            if key not in cache:
                b=max(v for d,v in blocks.items() if d.split('_')[0]==family) if key==family else blocks[ds]
                cache[key]=(pos,weights(len(y),b,rng,5000))
            dates,w=cache[key];assert dates==pos
            if ds in group:
                pack,ps=field[region,ds];np.testing.assert_array_equal(pack['ids'][2],ids)
            for j,seed in enumerate(SEED_NAMES):
                if eligible:
                    z={k:logit(np.clip(p.mean(0) if j==0 else p[j-1],.001,.999)) for k,p in ps.items()}
                    base=np.array(lock[ds]['reader_score'])
                for k in ARMS:
                    used=np.ones(len(y),bool);pred=r.copy()
                    if eligible and k!='reader':
                        if k=='numeric':
                            used[:]=False;pred=(z['upwind']>=0).astype(int)
                        else:
                            delta=z[k]-z['local']
                            votes=base+delta[:,None]
                            used=(votes[:,0]>=0)!=(votes[:,1]>=0)
                            pred=(votes[:,0]>=0).astype(int)
                            pred[used]=(delta[used]+base[r[used]]>=0).astype(int)
                            np.testing.assert_array_equal(pred,delta+base[r]>=0)
                    v=draws(y,pred,3 if family=='finance' else 2,w);v['accuracy']=(w@(pred==y))/w.sum(1)
                    metrics.append(dict(dataset=ds,seed=seed,arm=k,n=len(y),calls=int(used.sum()),tokens=int(tokens[used].sum()),
                                     **{m:v[m][0] for m in METRICS}))
                    if j==0:
                        allrows.append(pd.DataFrame(dict(dataset=ds,id=ids,y=y,arm=k,pred=pred,called=used)))
                        scores[ds,k]=v
        frame=pd.concat(allrows); table=pd.DataFrame(metrics);paired={}
        for scope,subset in [('all',tasks),('active',[d for d in group if lock[d]['eligible']]),*[(d,[d]) for d in tasks]]:
            if not subset:continue
            pivot=frame[frame.dataset.isin(subset)].pivot(index=['dataset','id','y'],columns='arm',values='pred')
            truth=pivot.index.get_level_values('y')
            for k in ARMS[1:]:
                dif={m:np.mean([scores[d,'upwind'][m]-scores[d,k][m] for d in subset],axis=0) for m in METRICS}
                a,b=pivot.upwind==truth,pivot[k]==truth
                paired[scope+'/'+k]=contrast(dif,int((a&~b).sum()),int((~a&b).sum()))
        dest=out/region;dest.mkdir()
        table.to_csv(dest/'metrics.csv',index=False);frame.to_csv(dest/'predictions.csv',index=False)
        agg=table.groupby(['seed','arm']).agg({**{m:'mean' for m in METRICS},'calls':'sum','tokens':'sum'}).reset_index()
        agg.to_csv(dest/'aggregate.csv',index=False);write(dest/'paired.json',paired)
        agg[agg.seed!='ensemble'].groupby('arm')[list(METRICS)].agg(['mean','std']).to_csv(dest/'seed_sensitivity.csv')
        print(region,[d for d in group if lock[d]['eligible']],agg.query("seed=='ensemble'")[['arm','macro_f1','accuracy','calls']].to_string(index=False),flush=True)
    write(out/'audit.json',dict(seconds=time.monotonic()-started,test_used=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out)
