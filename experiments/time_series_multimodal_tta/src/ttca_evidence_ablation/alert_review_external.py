"""Prospectively collect external-city model decisions, then join the subsequent weather observations."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ablation_stats import SEEDS,read,sha,write
from alert_review import OUT,lock,protocol,score
from city_transfer_inputs import CITIES, MODEL, OUT as TRANSFER, client, periods
from city_transfer_reader import PHYSICAL_TO_LOGICAL,embeddings
from city_transfer_score import samples
from cross_city_event_train import VARIABLES,encode
from forecast_origin_risk_check import candidates
from frozen_fifth_replay import PIN,SOURCE,execute,load_bank
from harness import hash_obj,jsonl
from single_case_reader import build_user_prompt,system_prompt,unit
from weather_source_audit import CACHE
from weather_summary_swap import frozen
from wind_field_reader import windows

SPAN=pd.date_range('2016-05-15',periods=182)
DAYS=SPAN[(np.arange(len(SPAN))//7)%2==0]


def table(name):
    first=pd.Timestamp('2012-10-01 12:00')
    n=int((DAYS[-1]+pd.Timedelta(hours=23)-first)/pd.Timedelta(hours=1))+1
    with ZipFile(CACHE/'historical_hourly_weather.zip') as z,z.open(name+'.csv') as f:
        rows=pd.read_csv(f,usecols=['datetime',*CITIES],nrows=n,parse_dates=['datetime'],index_col='datetime')
    assert rows.index.equals(pd.date_range(first,periods=n,freq='h'))
    return rows


def projection(ds,x,text,bank):
    import torch
    from a0_final_train import VARIANTS
    from fnspid.train_structured_only import MyStructuredModel,safe_stats
    from residual_case_reader import REPLAY
    fit=bank[3];ix=fit[:4]
    with np.load(SOURCE/f'{ds}.npz') as z:
        train=z['train_windows'].astype('float32')
        center,scale=safe_stats(train[fit].reshape(-1,5))
        raw=torch.tensor((np.concatenate([train[ix],x.astype('float32')])-center)/scale)
        emb=torch.tensor(np.concatenate([z['train_summary'][ix].astype('float32'),text]))
    branches,freq,mode=VARIANTS['full']
    cfg=SimpleNamespace(d_model=64,n_heads=4,layers=1,dropout=.1,seq_len=24,evidence_mode='none',
            timeseries_tokenizer='patch',multi_timeseries_tokenizers=branches,frequency_mode=freq,
            fusion_mode='token_transformer',phase_period=5,event_mode='none',summary_text_mode=mode,
            summary_text_embedding_dim=text.shape[1])
    vec=[];probs={}
    for seed in SEEDS:
        net=MyStructuredModel(cfg,1,5,2)
        net.load_state_dict(torch.load(REPLAY/ds/f'full_seed{seed}.pt',map_location='cpu',weights_only=True))
        net.eval()
        with torch.inference_mode():
            logit,v=net(raw,{},dict(summary_text_embedding=emb),return_embedding=True,use_retrieval=False)
        vec.append(unit(v.numpy()))
        probs[str(seed)]=logit.softmax(1).numpy()
    out=np.concatenate(vec,axis=1)/np.sqrt(len(SEEDS))
    probs['ensemble']=np.mean(list(probs.values()),axis=0)
    np.testing.assert_allclose(out[:len(ix)],bank[6][ix],atol=2e-5)
    np.testing.assert_allclose(probs['ensemble'][:len(ix)],bank[-1][ix],atol=2e-5)
    return out[len(ix):],{s:v[len(ix):] for s,v in probs.items()}


def baseline(city,x,dates):
    folder=TRANSFER/'numeric'/city.replace(' ','_')
    rules=read(TRANSFER/'numeric/rules.json')[city]
    feat=np.column_stack([encode(x,dates),np.zeros(len(dates)),np.ones(len(dates)),np.zeros(len(dates))])
    p={str(s):joblib.load(folder/f'aligned_seed{s}.joblib').predict_proba(feat)[:,1] for s in SEEDS}
    p['ensemble']=np.mean(list(p.values()),axis=0)
    result={}
    for seed,v in p.items():
        rule=rules['aligned/'+seed]
        cls,flags=candidates(v,rule['boundary'],rule['gates'])
        result[seed]=(v,cls,flags['both'])
    return result


def calibrate(out):
    start=time.monotonic()
    protocol(out)
    frozen(out/'external_protocol.json',dict(source=sha(__file__),parent=sha(TRANSFER/'protocol.json'),
           cal_labels='Earlier 125 days already used for external calibration. Last interleaved evaluation unused for rule fitting.',
           dates=[str(d.date()) for d in DAYS],sites=CITIES,workers=4,model=MODEL,served=PIN,
           summary=dict(seed=2022,temperature=.7,top_p=1,max_tokens=2048),
           reader=dict(seed=2026,temperature=0,top_p=1,max_tokens=600,k=5),
           missing='Require finite input after past-only forward-fill of at most six hours and complete observed outcome windows for every admitted date. Fail explicitly if coverage differs.',
           source_seed_retrieval='Fixed three-seed A0 case bank for every reader request. Only direct A0 score varies for training-seed sensitivity.'))
    dest=TRANSFER/'cal'
    with np.load(dest/'embeddings.npz') as z:text=dict(zip(z['ids'],z['vectors']))
    span,ii=periods('cal');data={}
    for city,g,num in samples('cal'):
        ds=CITIES[city];bank=load_bank(ds)
        with np.load(dest/(city.replace(' ','_')+'_raw.npz')) as z:
            _,p=projection(ds,z['x'],np.stack([text[i] for i in g.id]),bank)
            dates=pd.DatetimeIndex(z['dates']);old=baseline(city,z['x'],dates)
        np.testing.assert_array_equal(p['ensemble'].argmax(1),g.a0)
        for seed in old:np.testing.assert_allclose(old[seed][0],num['aligned',seed],atol=1e-12)
        data[city]=dict(y=g.y.to_numpy(),r=g.reader.to_numpy(),p=p,prior=old,idx=ii)
    cfg=lock(out,data,'external')
    assert sorted(cfg['previous_eligible'])==sorted(read(TRANSFER/'locked.json')['eligible'])
    write(out/'external_cal_runtime.json',dict(seconds=time.monotonic()-start))


def summaries(out):
    from generate_timecap_deepseek_summaries import CITY_NAMES,weather_messages
    assert read(out/'external_protocol.json')['source']==sha(__file__) and (out/'external_lock.json').exists()
    dest=out/'observations';dest.mkdir(exist_ok=True)
    fields=[table(v).ffill(limit=6) for v in VARIABLES]
    jobs=[]
    for city in CITIES:
        raw=np.concatenate([windows(f,DAYS-pd.Timedelta(days=1),[city]) for f in fields],axis=2)
        assert np.isfinite(raw).all(), city
        path=dest/(city.replace(' ','_')+'_raw.npz')
        if path.exists():
            with np.load(path) as z:np.testing.assert_array_equal(z['x'],raw)
        else:np.savez_compressed(path,x=raw,dates=DAYS.to_numpy())
        CITY_NAMES[city]=city
        for day,x in zip(DAYS,raw):
            msg=weather_messages(x,city)
            jobs.append(dict(id=city+'/'+str(day.date()),city=city,messages=msg,prompt_hash=hash_obj(msg)))
    frozen(dest/'summary_inputs.json',[{k:v for k,v in j.items() if k!='messages'} for j in jobs])
    path=dest/'summaries.jsonl';prev=jsonl(path);done={r['id']:r for r in prev}
    assert len(done)==len(prev) and set(done)<=set(j['id'] for j in jobs)
    for j in jobs:
        if j['id'] in done:assert j['prompt_hash']==done[j['id']]['prompt_hash'] and done[j['id']]['served']==PIN
    jobs=[jobs[i] for i in np.random.default_rng(2026).permutation(len(jobs)) if jobs[i]['id'] not in done]
    cli=client(MODEL,.7,2048)
    def call(j):
        for attempt in range(4):
            try:
                start=time.monotonic();rep=cli.chat(j['messages'],seed=2022);ch=rep['choices'][0]
                value=ch['message']['content'].strip();assert value and ch['finish_reason']=='stop' and rep['model']==PIN
                return dict(id=j['id'],city=j['city'],prompt_hash=j['prompt_hash'],summary=value,served=PIN,
                            usage=rep['usage'],seconds=time.monotonic()-start)
            except Exception as exc:
                if attempt==3 or any('HTTP '+str(s) in str(exc) for s in (400,401,402,403,404)):raise
                time.sleep(2**(attempt+1))
    with path.open('a',buffering=1) as sink,ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0,len(jobs),16):
            for r in pool.map(call,jobs[start:start+16]):sink.write(json.dumps(r,ensure_ascii=False)+'\n')
            print('summaries',len(done)+min(start+16,len(jobs)),flush=True)
    rows=jsonl(path);assert len(rows)==len(CITIES)*len(DAYS)==len(set(r['id'] for r in rows))
    write(dest/'complete.json',dict(hash=sha(path),n=len(rows)))


def predictions(out,physical):
    from run_timecap_faithful_incontext import CITY_NAMES
    dest=out/'observations'
    assert read(out/'external_protocol.json')['source']==sha(__file__)
    assert sha(dest/'summaries.jsonl')==read(dest/'complete.json')['hash']
    rows={r['id']:r['summary'] for r in jsonl(dest/'summaries.jsonl')};ids=sorted(rows)
    vectors=embeddings(dest,ids,[rows[s] for s in ids],SOURCE,CITIES.values(),physical)
    text=dict(zip(ids,vectors));jobs=[]
    for city,ds in CITIES.items():
        bank=load_bank(ds);b,source_ids,y,fit,_,_,vec,_,_=bank
        file=city.replace(' ','_')
        with np.load(dest/(file+'_raw.npz')) as z:
            dates=pd.DatetimeIndex(z['dates']);assert dates.equals(DAYS)
            sids=[city+'/'+str(day.date()) for day in dates]
            vq,p=projection(ds,z['x'],np.stack([text[s] for s in sids]),bank)
            previous=baseline(city,z['x'],dates)
        codes=dates.map(pd.Timestamp.toordinal).tolist();assert not set(codes).intersection(b.indices)
        bundle=replace(b,target=city,indices=[*b.indices,*codes],summaries={**b.summaries,**dict(zip(codes,[rows[s] for s in sids]))})
        CITY_NAMES[city]=city
        np.savez_compressed(dest/(file+'_scores.npz'),ids=sids,**{'a0_'+s:v for s,v in p.items()},
                           **{'previous_'+s:np.stack(v) for s,v in previous.items()})
        for i,sid in enumerate(sids):
            ref=fit[np.argsort(-(vec[fit]@vq[i]),kind='stable')[:5]]
            demos=[dict(rank=j+1,sample_index=b.indices[q],label_id=int(y[q])) for j,q in enumerate(ref)]
            msg=[dict(role='system',content=system_prompt(bundle)),dict(role='user',content=build_user_prompt(bundle,len(b.indices)+i,demos))]
            jobs.append(dict(arm='reader',dataset=city,sample_id=sid,position=i,subset='external',class_names=list(b.class_names),
                             refs=source_ids[ref].tolist(),prompt_hash=hash_obj(msg),messages=msg))
    frozen(dest/'case_manifest.json',[{k:v for k,v in j.items() if k!='messages'} for j in jobs])
    execute(dest,'reader',jobs,client(MODEL,0,600),4)
    frozen(out/'predictions_locked.json',dict(reader=sha(dest/'reader_responses.jsonl'),manifest=sha(dest/'case_manifest.json'),
            scores={c:sha(dest/(c.replace(' ','_')+'_scores.npz')) for c in CITIES},policy=sha(out/'external_lock.json')))


def evaluate(out):
    dest=out/'observations';locked=read(out/'predictions_locked.json')
    assert sha(out/'external_lock.json')==locked['policy'] and sha(dest/'reader_responses.jsonl')==locked['reader']
    assert sha(dest/'case_manifest.json')==locked['manifest']
    replies={r['sample_id']:r for r in jsonl(dest/'reader_responses.jsonl')}
    times=table('weather_description')
    data={}
    for city in CITIES:
        raw=windows(times,DAYS,[city])[:,:,0];assert not pd.isna(raw).any(),city
        desc=np.char.lower(np.char.strip(raw.astype(str)))
        y=((np.char.find(desc,'rain')>=0)&(desc!='light rain')).any(1).astype(int)
        file=dest/(city.replace(' ','_')+'_scores.npz');assert sha(file)==locked['scores'][city]
        with np.load(file) as z:
            ids=z['ids'];p={s:z['a0_'+s] for s in ('ensemble',*map(str,SEEDS))}
            previous={}
            for s in p:
                q,c,m=z['previous_'+s];previous[s]=(q,c.astype(int),m.astype(bool))
        np.testing.assert_array_equal(ids,[city+'/'+str(d.date()) for d in DAYS])
        data[city]=dict(ids=ids,y=y,r=np.array([replies[i]['prediction'] for i in ids]),p=p,prior=previous,
            tokens=np.array([replies[i]['usage']['total_tokens'] for i in ids]),idx=SPAN.get_indexer(DAYS),span=len(SPAN))
    score(out,'external',data,read(out/'external_lock.json'))


if __name__=='__main__':
    par=argparse.ArgumentParser(description=__doc__);par.add_argument('--stage',choices=('cal','summaries','predict','score'),required=True)
    par.add_argument('--out',type=Path,default=OUT);par.add_argument('--physical-gpu',type=int,choices=tuple(PHYSICAL_TO_LOGICAL),default=0)
    a=par.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=str(PHYSICAL_TO_LOGICAL[a.physical_gpu]);os.environ['TOKENIZERS_PARALLELISM']='false'
    with threadpool_limits(limits=1):
        if a.stage=='cal':calibrate(a.out)
        elif a.stage=='summaries':summaries(a.out)
        elif a.stage=='predict':predictions(a.out,a.physical_gpu)
        else:evaluate(a.out)
