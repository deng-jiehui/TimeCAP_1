"""Rebuild the 37 mortality release queries using only CDC vintages already available."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import time

import numpy as np
import pandas as pd
import requests
import torch

from all_sources_data import OUT,RAW,BASE,SOURCE,calendar,sunday
from ablation_stats import SEEDS,read,sha,write
from a0_llm_hint import ARCHIVE
from city_transfer_inputs import MODEL,client
from city_transfer_reader import PHYSICAL_TO_LOGICAL,embeddings
from frozen_fifth_replay import PIN
from generate_timecap_deepseek_summaries import healthcare_messages
from harness import hash_obj,jsonl
from run_timecap_faithful_incontext import DatasetBundle, system_prompt,build_user_prompt
from single_case_reader import unit
from summary_range_external import readers
from summary_range_inputs import archived_net,choose,forward_views
from weather_summary_swap import frozen

DS='healthcare_mortality'
DEST=OUT/'mortality'


def snapshot(day):
    for lag in range(2,9):
        origin=day-pd.Timedelta(weeks=lag)
        year=(origin+pd.Timedelta(days=3)).year;wk=int((origin-sunday(year,1)).days//7+1)
        season=year if wk>=40 else year-1
        path=DEST/f'archive_{year}_{wk:02}.csv';meta=path.with_suffix('.json')
        if not meta.exists():
            url=f'https://www.cdc.gov/flu/weekly/weeklyarchives{season}-{season+1}/data/NCHSData{wk:02}.csv'
            response=requests.get(url,timeout=30)
            if response.status_code not in (200,404):response.raise_for_status()
            if response.status_code==200:path.write_bytes(response.content)
            write(meta,dict(url=url,status=response.status_code,modified=response.headers.get('Last-Modified'),
                            sha=sha(path) if response.status_code==200 else None))
        m=read(meta)
        if not m['modified'] or m['status']!=200 or pd.Timestamp(m['modified']).tz_convert(None)>=day:continue
        assert sha(path)==m['sha']
        f=pd.read_csv(path,skipinitialspace=True);f.columns=f.columns.str.strip()
        if not {'Pneumonia Deaths','Influenza Deaths','All Deaths','Year','Week'}<=set(f.columns):continue
        f['when']=[sunday(y,w) for y,w in zip(f.Year,f.Week)]
        use=f.set_index('when').reindex(pd.date_range(end=origin,periods=20,freq='7D'))
        a=use[['Influenza Deaths','Pneumonia Deaths','All Deaths']].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        if not np.isfinite(a).all() or a.min()<0 or min(a[:,2])<=0:continue
        return np.column_stack([a,100*(a[:,0]+a[:,1])/a[:,2]]),dict(origin=str(day.date()),data_end=str(origin.date()),**m)
    raise ValueError('No dated usable prior NCHS bulletin for '+str(day))


def get_messages(ids,x):
    path=DEST/'summaries.jsonl';existing={v['id']:v for v in jsonl(path)}
    messages={}
    for i,arr in zip(ids,x):
        rows=[['',str(int(a)),str(int(b)),str(int(c)),str(float(d))] for a,b,c,d in arr]
        messages[i]=healthcare_messages(np.asarray(rows),'mortality')
    api=client(MODEL,.7,2048)
    def one(i):
        for attempt in range(4):
            try:
                r=api.chat(messages[i],seed=2022);ch=r['choices'][0]
                assert r['model']==PIN and ch['finish_reason']=='stop'
                return dict(id=i,summary=ch['message']['content'].strip(),usage=r['usage'],prompt_hash=hash_obj(messages[i]),served=PIN)
            except Exception:
                if attempt==3:raise
                time.sleep(2**attempt)
    for i,v in existing.items():assert v['prompt_hash']==hash_obj(messages[i])
    with path.open('a',buffering=1) as sink,ThreadPoolExecutor(max_workers=3) as pool:
        for v in pool.map(one,[i for i in ids if i not in existing]):
            sink.write(json.dumps(v,ensure_ascii=False)+'\n');existing[v['id']]=v
    return existing


def run(physical):
    os.environ['CUDA_VISIBLE_DEVICES']=str(PHYSICAL_TO_LOGICAL[physical]);torch.set_num_threads(1)
    from fnspid.train_structured_only import safe_stats
    DEST.mkdir(exist_ok=True)
    with np.load(BASE/'inputs'/f'{DS}.npz') as z:ids=z['ids']
    dates=calendar(DS,ids)
    frozen(DEST/'protocol.json',dict(code=sha(__file__),parent=sha(OUT/'protocol.json'),
        repair='Original task and label dates retained. For all 37 queries use latest qualifying weekly CDC vintage starting two weeks before target, max eight weeks. Require HTTP Last-Modified before target Sunday; reconstruct 20 consecutive prior reported weeks. Same original weights, summary prompt, classifier, training-only examples strictly before earliest target. Clinical source-based results distinguished from raw release order. No resampling test IDs.'))
    arr=[];metadata={}
    for i,day in zip(ids,dates.day):
        x,m=snapshot(day);arr.append(x);metadata[i]=m
    frozen(DEST/'asof.json',metadata)
    x=np.stack(arr).astype('float32')
    summaries=get_messages(ids,x)
    vec=embeddings(DEST,list(ids),[summaries[i]['summary'] for i in ids],SOURCE,[DS],physical)
    with np.load(SOURCE/f'{DS}.npz') as z:
        bankx=z['train_windows'].astype('float32');center,scale=safe_stats(bankx.reshape(-1,4))
        all_ids=z['train_ids'];cal=calendar(DS,all_ids)
        ok=(cal.clean&cal.contiguous&(cal.day<dates.day.min()-pd.Timedelta(weeks=2))).to_numpy()
        ids0=all_ids[ok];bt=z['train_summary'][ok].astype('float32');y=z['train_y'][ok];bankx=(bankx[ok]-center)/scale
    with np.load(ARCHIVE/f'{DS}_vectors.npz') as z:
        np.testing.assert_array_equal(z['train_ids'],all_ids);bankv=z['train_vectors'][ok]
    raw=(x-center)/scale
    ix,_=choose(bankx,raw,ids)
    tv=np.concatenate([vec[:,None],bt[ix]],axis=1)
    preds=[];enc=[]
    with torch.inference_mode():
        rx=torch.tensor(raw,device='cuda');tx=torch.tensor(vec,device='cuda')
        for s in SEEDS:
            net,_=archived_net(DS,s,4);net=net.cuda()
            actual,en=net(rx,{},dict(summary_text_embedding=tx),return_embedding=True)
            values=forward_views(net,rx,torch.tensor(tv,device='cuda'))
            np.testing.assert_allclose(actual.softmax(1).cpu().numpy(),values[:,0],atol=4e-5)
            preds.append(values);enc.append(unit(en.cpu().numpy()))
    nearest=np.argsort(-(np.concatenate(enc,axis=1)/np.sqrt(3)@bankv.T),axis=1,kind='stable')[:,:5]
    details=read(SOURCE/f'{DS}_inputs.json')
    nums=[int(k.rsplit('_',1)[1]) for k in ids0]
    codes=[int(k.rsplit('_',1)[1]) for k in ids]
    texts={int(r['sample_id'].rsplit('_',1)[1]):r['summary'] for r in details['rows'] if r['split']=='train'}
    texts.update({k:summaries[i]['summary'] for i,k in zip(ids,codes)})
    bundle=DatasetBundle(DS,'healthcare','mortality',nums+codes,[],texts,np.empty((0,0)),np.arange(len(nums)),np.array([],int),np.array([],int),tuple(details['class_names']),20)
    jobs={}
    for j,i in enumerate(ids):
        ref=nearest[j];demos=[dict(rank=k+1,sample_index=nums[u],summary=" ".join(texts[nums[u]].split()),label_id=int(y[u])) for k,u in enumerate(ref)]
        msg=[dict(role='system',content=system_prompt(bundle)),dict(role='user',content=build_user_prompt(bundle,len(nums)+j,demos))]
        jobs[i]=dict(arm='reader',subset='mortality',dataset=DS,sample_id=i,position=codes[j],refs=ids0[ref].tolist(),
                     class_names=list(bundle.class_names),prompt_hash=hash_obj(msg),messages=msg)
    replies=readers(DEST,list(ids),jobs)
    np.savez_compressed(DEST/'corrected.npz',ids=ids,p=np.stack(preds),reader=[replies[i]['prediction'] for i in ids],
                        summary_tokens=[summaries[i]['usage']['total_tokens'] for i in ids],reader_tokens=[replies[i]['usage']['total_tokens'] for i in ids],
                        summary_keys=ids)
    print('corrected',len(ids),'bank',len(nums))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--physical-gpu',choices=range(4),type=int,default=0)
    run(cli.parse_args().physical_gpu)
