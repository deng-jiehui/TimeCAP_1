"""Independent replication in air pollution and exchange rates.

Fixed checkpoints, same three standardized classes as ETT. No fitting,
local standardization outside the query or adaptation to the outcome.
"""
import argparse
import io
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from unify_freeze import (gd,device,verify,weights,metadata,SEEDS,OUTPUT,query,block,
                          payload,value,seal,normal,H)
from unify_score import analyse
from unify_sources import CACHE

AIR = 'b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4'
FX = dict(DEXCHUS='8a1e45e9c3bee7990f84e4abdc34a5c5f5b69df8133ee54c297920521376056c',
          DEXJPUS='4de50776ad2ae6bcae6197cd7c6782808d3f4a5ae95f7db9cbe0aa914aefc996',
          DEXUSEU='c178d1fa43d2a7bf26d41326b1ec15f23d8232d42dbd9895299c77bd3c5df66a',
          DEXUSUK='7e9c2c37d9279a59e30933c6e4e86239afb52470d0826e8405d8705372a59dd0')
FIELDS = ['PM2.5','PM10','SO2','NO2','CO','O3']
PAIRS = [('unified',k) for k in ['flat','gaussian','static','shuffled','fixed','argmax']]
BLOCKS = dict(air=24,fx=5)
LONG = dict(air=168,fx=20)


def sources():
    path=CACHE/'air.zip'
    assert gd.sha(path)==AIR
    with ZipFile(path) as zipped, ZipFile(io.BytesIO(zipped.read('PRSA2017_Data_20130301-20170228.zip'))) as files:
        times = pd.date_range('2013-03-01','2017-02-28T23:00',freq='h')
        tables = []
        for name in sorted(files.namelist()):
            if not name.endswith('.csv'):
                continue
            f = pd.read_csv(files.open(name))
            assert np.array_equal(pd.to_datetime(f[['year','month','day','hour']]),times.values)
            tables.append(f[FIELDS].to_numpy(float))
    assert len(tables)==12
    stack=np.stack(tables)
    # Spatial median of all available instruments. No temporal fill.
    count=np.isfinite(stack).sum(0)
    frame=pd.DataFrame(np.ma.median(np.ma.masked_invalid(stack),axis=0).filled(np.nan),index=times,columns=FIELDS)
    frame=frame.mask(count<6)
    daily=[]
    for name,h in FX.items():
        p=CACHE/(name+'.csv')
        assert gd.sha(p)==h
        daily.append(pd.read_csv(p,index_col=0,parse_dates=True,na_values=['.'])[name])
    rates=pd.concat(daily,axis=1).sort_index().loc['2013-01-01':'2025-12-31'].dropna()
    assert rates.index.is_unique and (rates>0).all().all()
    return dict(air=frame,fx=rates)


def windows(frames,group,key,score=False):
    f=frames[group]
    v=f[key].to_numpy(float)
    ii=np.arange(20,len(f))
    valid=np.isfinite(np.lib.stride_tricks.sliding_window_view(v,21)).all(1)
    ix=ii[valid]
    stamps=f.index.strftime('%Y-%m-%dT%H:%M').to_numpy(str)[ix]
    n=len(ix)
    x=v[ix[:,None]-np.arange(20,0,-1)]
    test=np.arange(n*4//5,n)
    ids=np.char.add(key+'_',stamps)
    rec=SimpleNamespace(ids=ids,dates=stamps,clock=ix,x=x,test=test,
        info=dict(n=n,missing_windows=len(ii)-n,tr=3*n//5,val=4*n//5-3*n//5,
                  test=len(test),first=stamps[test[0]],last=stamps[-1]))
    if score:
        last=x[test,-1]
        rms=np.maximum(1.e-6,np.sqrt(np.square(np.diff(x[test,-17:],axis=1)).mean(1)))
        rec.y=((v[ix[test]]-last)[:,None]>rms[:,None]*np.array([-.5,.5])).sum(1)
    return rec


@torch.inference_mode()
def freeze(root,dest,physical):
    tic=monotonic()
    dest.mkdir()
    dev=device(physical)
    torch.manual_seed(2026)
    np.random.seed(2026)
    metadata(dest/'protocol.json',dict(physical=physical,logical=gd.GPU[physical],code=gd.sha(__file__),
        sources=dict(air=AIR,rates=FX),origin=verify(root,'blind_lock.json'),seeds=SEEDS,
        primary='Replicate external event unchanged, per-group equal mean unified vs flat (F1, RPS). No pooling groups.',
        reason='Air chemistry outside the two pretraining domains. Four exchange rates as weak direction controls.',
        outcome='Next measurement vs last +/- 0.5 RMS of 16 raw changes. Same all series. No log conversion.',
        period='All air dates; FRED complete joint releases 2013-2025. Last 20% of valid windows.',
        pairs=PAIRS,blocks=BLOCKS,sensitivity=LONG))
    records={}
    frames=sources()
    for g,f in frames.items():
        for k in f:
            d=windows(frames,g,k)
            records[k]=d.info
            assert d.dates[d.test[0]-H]>'2012-06-01'
            q=block(query(d,dev),d.test)
            data=dict(ids=d.ids[d.test],dates=d.dates[d.test])
            for seed in SEEDS:
                for mode in ('law','flat','static','shuffled','gaussian','fixed'):
                    name='unified' if mode=='law' else mode
                    p=(normal(q.cuts) if mode=='fixed' else weights(root,mode,seed,dev).probabilities(*q))
                    prob,dec=value(p,d.test)
                    data.setdefault(name,[]).append(dec)
                    data.setdefault('prob_'+name,[]).append(prob)
                    if name=='unified':
                        data.setdefault('argmax',[]).append(prob.argmax(-1))
            payload(dest/(k+'.npz'),**data)
            print(g,k,d.info,flush=True)
    metadata(dest/'panels.json',records)
    seal(dest,'lock.json',tic)


def score(dest):
    tic=monotonic()
    lock=verify(dest,'lock.json')
    assert gd.read(dest/'protocol.json')['code']==gd.sha(__file__)
    folder=dest/'evaluation'
    folder.mkdir()
    metadata(folder/'start.json',dict(lock=lock))
    frames=sources()
    for g,f in frames.items():
        tasks={}
        for key in f:
            d=windows(frames,g,key,True)
            ix=d.test
            with np.load(dest/(key+'.npz')) as pred:
                np.testing.assert_array_equal(d.dates[ix],pred['dates'])
                np.testing.assert_array_equal(d.ids[ix],pred['ids'])
                tasks[key]=dict(group=g,n_classes=3,ids=d.ids[ix],dates=d.clock[ix],stamp=d.dates[ix],
                    pred={k:pred[k] for k in ['unified',*[b for a,b in PAIRS]]},
                    prob={k[5:]:pred[k] for k in pred.files if k.startswith('prob_')},y=d.y)
        for k,blocks in [(g,BLOCKS),(g+'_long',LONG)]:
            analyse(tasks,PAIRS,blocks,folder/k)
    seal(folder,'receipt.json',tic)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default=OUTPUT,type=Path)
    p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--physical',type=int,required=True,choices=list(gd.GPU))
    p.add_argument('stage',choices=['freeze','score'])
    a=p.parse_args()
    if a.stage=='freeze':
        freeze(a.root,a.dest,a.physical)
    else:
        score(a.dest)
