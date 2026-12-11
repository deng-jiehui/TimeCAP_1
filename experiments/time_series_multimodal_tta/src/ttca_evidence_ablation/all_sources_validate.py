"""Evaluate both prespecified interventions on every original task and retain negative controls."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from ablation_stats import DATASETS,SEEDS,read,write,sha,skill
from a0_final_score import fusion
from all_sources_data import OUT,RAW,BASE,SOURCE,panels,calendar,raw_info
from city_transfer_score import block_length
from summary_range import scores,ScoreRange,radius_from,classify,read_vote
from weather_summary_swap import frozen

NAMES=('ensemble',*map(str,SEEDS))
ARMS=('a0','original','reader','lazy','eager','lazy_qualified','pure_lazy','outlook','outlook_qualified',
      'external_only','stale','hub_mix','hub_only')


def timelines(ds,frame,lag=0):
    dates=pd.DatetimeIndex(frame.origin)-pd.Timedelta(days=lag)
    if ds.startswith('weather'):
        data=pd.read_csv(RAW/(ds+'.csv'),parse_dates=['day','runtime'])
        assert (data.runtime+pd.Timedelta(hours=12)==data.day).all()
        q=data.set_index(['day','quarter']).reindex(pd.MultiIndex.from_product([dates,[6.,12.,18.,24.]]))
        v=q[['p06','q06','pos','poz']].to_numpy().reshape(-1,4,4)
        v=np.where((v>=0)&(v<=np.array([100,6,100,100])),v,np.nan)
        return np.column_stack([v[:,:,0].max(1),v[:,:,0].mean(1),v[:,:,1].max(1),v[:,:,1].mean(1),
                                np.minimum(100,v[:,:,2]+v[:,:,3]).mean(1)])
    if ds.startswith('finance'):
        data=pd.concat([pd.read_csv(RAW/(k+'.csv'),parse_dates=['DATE']).set_index('DATE').CLOSE.rename(k) for k in ['VIX9D','VIX3M']],axis=1).dropna().sort_index()
        data=np.log(data[data.min(axis=1)>0])
        cols=np.column_stack([data.to_numpy(),data.iloc[:,0]-data.iloc[:,1],data.iloc[:,0].diff()])
        ix=data.index.searchsorted(dates,side='left')-1
        valid=(ix>=1)&((dates-data.index[ix]).days<=7)&(data.index[ix]<dates)
        return np.where(valid[:,None],cols[ix],np.nan)
    records=pd.DataFrame(read(RAW/'ili.json')['epidata']).dropna(subset=['release_date','wili'])
    records['release']=pd.to_datetime(records.release_date)
    out=[]
    for date in dates:
        past=records[records.release<date].sort_values('epiweek').drop_duplicates('epiweek')
        if len(past)<4 or date-past.release.iloc[-1]>pd.Timedelta(days=21):out.append([np.nan]*3);continue
        v=past.wili.to_numpy()[-4:]
        out.append([v[-1],v[-1]-v[-2],v[-1]-v[0]])
    return np.asarray(out)


def hub_features(ds,f):
    kind='case' if ds.endswith('positive') else 'death'
    table=pd.read_csv(RAW/'hub.csv',parse_dates=['day']).set_index('day')
    v=table.reindex(pd.DatetimeIndex(f.day))
    ok=v['stamp'].notna()
    assert (pd.to_datetime(v.stamp[ok],utc=True).dt.tz_convert(None)<v.index[ok]).all()
    q=np.log1p(v[[kind+'0.25',kind+'0.5',kind+'0.75']].to_numpy(float))
    return np.column_stack([q[:,1],q[:,2]-q[:,0]])


def external(fit,y,new,k):
    valid=np.isfinite(fit).all(1);available=np.isfinite(new).all(1)
    meta=dict(fit=int(valid.sum()),classes=np.unique(y[valid]).tolist(),available=int(available.sum()))
    result=np.full((len(new),k),np.nan)
    if len(meta['classes'])<2 or valid.sum()<5:return result,meta
    pipe=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000,random_state=2026))
    pipe.fit(fit[valid],y[valid])
    if available.any():
        p=np.full((int(available.sum()),k),1e-9)
        p[:,pipe[-1].classes_]=pipe.predict_proba(new[available])
        result[available]=p/p.sum(1)[:,None]
    return result,meta


def data(ds):
    with np.load(BASE/'inputs'/f'{ds}.npz') as z:
        if ds!='healthcare_mortality':
            return dict(ids=z['ids'],p=z['p'][:,:,:9],canonical=z['canonical'],reader=z['reader'],st=z['summary_tokens'],rt=z['reader_tokens'],keys=z['summary_keys'])
        ids=z['ids']
    with np.load(OUT/'mortality/corrected.npz') as z:
        np.testing.assert_array_equal(ids,z['ids'])
        return dict(ids=ids,p=z['p'],canonical=z['p'][:,:,0],reader=z['reader'],st=z['summary_tokens'],rt=z['reader_tokens'],keys=z['summary_keys'])


def prepare():
    rows=[];rules={}
    for ds in DATASETS:
        tr,cal,ev=panels(ds);q=data(ds)
        ci,ei=cal.zpos.to_numpy(),ev.zpos.to_numpy()
        assert np.array_equal(q['ids'][ei],ev.id)
        x=timelines(ds,tr);z=timelines(ds,ev);y=tr.y.to_numpy();k=q['canonical'].shape[-1]
        ext,meta=external(x,y,z,k)
        lag=28 if ds.startswith('health') else 7
        stale,_=external(x,y,timelines(ds,ev,lag),k)
        hub=np.full_like(ext,np.nan);hmeta={}
        if ds.startswith('health'):
            hub,hmeta=external(hub_features(ds,tr),y,hub_features(ds,ev),k)
        # Use only labels with a four-week clinical reporting buffer in eligibility and block choice.
        ready=cal.day<ev.origin.min()-pd.Timedelta(days=27 if ds.startswith('health') else -1)
        yc=cal.y.to_numpy()[ready];ai=ci[ready]
        bp=q['canonical'].mean(0).argmax(1)
        checks={s:skill(yc,p[ai],k,2026) for s,p in [('a0',bp),('reader',q['reader'])]}
        qualifies=all(v['kappa']>0 and v['kappa_permutation_p']<.05 for v in checks.values())
        days=cal.day.to_numpy(dtype='datetime64[D]').astype(int)
        # Finance and healthcare use source trading-day/week steps; calendar gaps preserved in health.
        if ds.startswith('health'):days=days//7
        if ds.startswith('finance'):days=cal.zpos.to_numpy()
        block=max(block_length(yc!=p[ai],days[ready]) for p in (bp,q['reader']))
        rule=dict(k=k,eligible=qualifies,skill=checks,fit=len(tr),cal=len(cal),skill_n=len(yc),n=len(ev),block=int(block),
                  external=meta,hub=hmeta,radii={},fit_range=[str(tr.day.min().date()),str(tr.day.max().date())],
                  cal_range=[str(cal.day.min().date()),str(cal.day.max().date())],eval_range=[str(ev.day.min().date()),str(ev.day.max().date())])
        rules[ds]=rule
        for name,p,can in zip(NAMES,[q['p'].mean(0),*q['p']],[q['canonical'].mean(0),*q['canonical']]):
            points=scores(p[:,1:,:]);act=scores(can)
            hull=[ScoreRange(v) for v in points]
            radius=radius_from([hull[j].nearest(act[j])[1] for j in ci]);rule['radii'][name]=float(radius) if np.isfinite(radius) else None
            a0=can.argmax(1);orig=fusion(can.astype(float),q['reader'],.05)
            for h,j in enumerate(ei):
                vote=q['reader'][j]
                def run(lam,eager=False):
                    calls=[False,False]
                    def summary():calls[0]=True;return act[j]
                    def reader():calls[:]=[True,True];return vote
                    pred=classify(hull[j],radius,lam,summary,reader,eager=eager)
                    return pred,calls
                lazy,lc=run(.05);eager,_=run(.05,True);pure,pc=run(0)
                assert lazy==eager
                refcall=[]
                assert read_vote(act[j],.05,lambda:refcall.append(True) or vote)==orig[j]
                def ex_pred(a):
                    if not np.isfinite(a[h]).all():return orig[j],orig[j]
                    mix=(a[h]+can[j])/2
                    return int(fusion(mix,np.array(vote),.05)),int(a[h].argmax())
                forecast,alone=ex_pred(ext);old,_=ex_pred(stale);hm,ho=ex_pred(hub)
                rows.append(dict(dataset=ds,id=q['ids'][j],date=str(ev.day.iloc[h].date()),seed=name,eligible=qualifies,
                     key=q['keys'][j],st=int(q['st'][j]),rt=int(q['rt'][j]),base_reader=bool(refcall),summary=lc[0],lazy_reader=lc[1],
                     pure_summary=pc[0],external_available=bool(np.isfinite(ext[h]).all()),hub_available=bool(np.isfinite(hub[h]).all()),
                     a0=int(a0[j]),original=int(orig[j]),reader=int(vote),lazy=lazy,eager=eager,lazy_qualified=lazy if qualifies else int(orig[j]),
                     pure_lazy=pure,outlook=forecast,outlook_qualified=forecast if qualifies else int(orig[j]),
                     external_only=alone,stale=old,hub_mix=hm,hub_only=ho))
    path=OUT/'blind.csv';data_out=pd.DataFrame(rows).to_csv(index=False).encode()
    if path.exists():assert path.read_bytes()==data_out
    else:path.write_bytes(data_out)
    frozen(OUT/'decision_lock.json',dict(code=sha(__file__),prediction=sha(path),data=sha(Path(__file__).with_name('all_sources_data.py')),
                                        protocol=sha(OUT/'protocol.json'),rules=rules))
    print({d:(v['n'],v['eligible']) for d,v in rules.items()})


if __name__=='__main__':
    start=time.monotonic()
    with threadpool_limits(limits=1):prepare()
    write(OUT/'runtime.json',dict(seconds=time.monotonic()-start))
