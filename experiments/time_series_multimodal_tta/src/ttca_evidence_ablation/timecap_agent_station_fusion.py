"""Station-calibrated MOS rain readouts with a versioned station/target contract."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ablation_stats import SEEDS
from issued_analog_data import STATIONS
from timecap_agent_station_data import PHASE,obs

TARGET='station reports moderate or heavy rain in the next UTC day'


def interval_labels(out,task):
    dates=pd.date_range(*PHASE['train'])
    f=obs(out,task,dates.min(),dates.max(),True)
    wet=f.wxcodes.fillna('').map(lambda s:any('RA' in w and not w.startswith(('-','VC')) for w in s.split()))
    q=f.assign(wet=wet,hour=f.stamp.dt.floor('h')).groupby(f.stamp.dt.floor('6h')).agg(wet=('wet','max'),n=('hour','nunique'))
    idx=(dates.to_numpy()[:,None]+np.arange(4)*np.timedelta64(6,'h')).ravel()
    q=q.reindex(idx)
    return np.where(q.n>=5,q.wet.astype(float),np.nan).reshape(-1,4)


def inputs(kind,g,ext,days):
    if kind=='forecast':
        return g
    # Four intervals share a model. Optional frozen-phase fields are seasonally
    # omitted in warm months; missing essential temperature remains unavailable.
    p,q=g[:,:8].reshape(-1,4,2).transpose(2,0,1)
    t,dew,wind,thunder,snow,ice=ext.transpose(2,0,1)
    phase=np.asarray(pd.DatetimeIndex(days).dayofyear)*2*np.pi/365.25
    hour=np.broadcast_to(np.arange(4),p.shape)*np.pi/2
    wet_phase=1-np.minimum(100,np.nan_to_num(snow)+np.nan_to_num(ice))/100
    # Temperature/dewpoint in degrees F, surface wind in knots, PoP already scaled to [0,1].
    lp=np.log((p+.01)/(1.01-p))
    return np.stack([lp,q,t,t-dew,wind,np.nan_to_num(thunder)/100,wet_phase,
                     p*wet_phase,p*np.clip((t-32)/20,-1,1),np.sin(hour),np.cos(hour),
                     np.broadcast_to(np.sin(phase)[:,None],p.shape),np.broadcast_to(np.cos(phase)[:,None],p.shape)],axis=2)


def fit_head(kind,g,ext,dates,y,seed):
    x=inputs(kind,g,ext,dates)
    x=x.reshape(-1,x.shape[-1]);y=y.ravel()
    ok=np.isfinite(x).all(1)&np.isfinite(y)
    scaler=StandardScaler().fit(x[ok])
    est=LogisticRegression(C=.1,solver='liblinear',random_state=seed,max_iter=1000)
    est.fit(scaler.transform(x[ok]),y[ok])
    return dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),coef=est.coef_[0].tolist(),
                bias=float(est.intercept_[0]),n=int(ok.sum()),positives=int(y[ok].sum()))


def probabilities(policy,kind,g,ext,dates):
    x=inputs(kind,g,ext,dates)
    result=[]
    for m in policy['models'][kind]:
        p=expit(((x-m['mean'])/m['scale'])@m['coef']+m['bias'])
        result.append(1-np.prod(1-p,axis=1) if kind=='interval' else p)
    return np.stack([*result,np.mean(result,axis=0)])


def classify(policy,task,station,target,g,ext,dates,v1):
    """v1 is a callback on row positions, returning the three seeds and ensemble."""
    n=len(dates)
    if station!=policy['station'] or target!=policy['target'] or policy['task']!=task or policy['chosen']=='v1':
        return v1(np.arange(n))
    arm=policy['chosen']
    p=probabilities(policy,arm,g,ext,dates)
    valid=np.isfinite(p).all(0)
    result=(p>=policy['cuts'][arm]).astype(int)
    if not valid.all():result[:,~valid]=v1(np.flatnonzero(~valid))
    return result
