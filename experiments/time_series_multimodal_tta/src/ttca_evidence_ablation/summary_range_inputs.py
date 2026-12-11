"""Cross historical summaries with the current time window through the frozen A0 late fusion."""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from ablation_stats import DATASETS,RUNS,SEEDS,SRC,SUMMARY_ROOT,read,sha,write
from a0_final_replay import ARCHIVE
from a0_final_train import SOURCE
from alert_pair_seven import original_dates
from frozen_fifth_replay import PIN
from harness import jsonl
from vote_transition_a0retrieval import INPUT
from weather_summary_swap import frozen

OUT=RUNS/'timecap_summary_range_k8_alpha05_seed2026'
K=8


def plan(out):
    out.mkdir(exist_ok=True,parents=True)
    frozen(out/'protocol.json',dict(input_code=sha(__file__),geometry=sha(Path(__file__).with_name('summary_range.py')),
        hypothesis='Can the current numerical sequence restrict the influence of the unknown LLM summary enough to skip that summary and its downstream classifier? Preserve original A0, actual original five-case answers, retrieval and prompts whenever a call is needed. Compare projected model to original as separate empirical question. Use existing three trained seeds and original local fusion lambda=.05, with pure A0 (lambda=0) as separate primary comparator.',
        method='Choose eight past, label-free raw sequence neighbors by Euclidean distance of flattened windows after training-only channel standardization. For the current numerical input substitute each past summary embedding, averaging original trained seed probabilities before centered log transform. Their score convex hull plus a Euclidean ball constrains the actual summary score. Radius is finite-sample 95th percentile of calibration projection distances, infinite when the specified order statistic exceeds sample size. A decision common to all allowed summary scores and all hard LLM answers skips both. Otherwise project the actual current score to that set and fetch a reader answer only if needed. Exact against eager projected model, not by definition against unrestricted A0.',
        ablations='Unrestricted and exact reader-only short circuit; eager restricted; greedy marginal-box certificate on identical restricted scores; fixed random eight history candidates; one nearest history candidate; no radius; always use average neighbor score without actual summary. Fit/cal/eval chronology 60/20/20 of archived seven-task calibration, earlier original training windows for candidate bank. First 60% skills, middle 20% radius and block length, last 20% score. Exclude boundary sample where not mature. Query summaries never used to select candidates. Exact baseline and ensemble-seed sensitivity from matched real answers. Unskilled tasks retain unrestricted model in primary intervention; diagnostic cost-only all-task evaluation separate. No original test or old locked select.',
        risk='Report equality or deviations against unmodified class explicitly, F1, accuracy, balanced accuracy, kappa, 5000 paired calendar-block replicates and exact McNemar. Coverage of calibration radius on late data is empirical under time drift. Count summary/reader calls and actual receipt tokens; shared identical finance summary deduplicated in synchronized totals. Track cold costs and additional encoder work. No LLM call needed to replay actual stored unchanged prompts.',
        seed=2026,k=K,alpha=.05,lambdas=[0,.05],training_seeds=SEEDS))


def choose(bank,query,ids):
    d=cdist(query.reshape(len(query),-1),bank.reshape(len(bank),-1),metric='sqeuclidean')
    local=np.argsort(d,axis=1,kind='stable')[:,:K]
    random=[]
    for i in ids:
        seed=int.from_bytes(hashlib.sha256(('2026/'+i).encode()).digest()[:8],'big')
        random.append(np.random.default_rng(seed).choice(len(bank),K,replace=False))
    return local,np.stack(random)


def summaries(ds,ids,rows):
    from generate_timecap_deepseek_summaries import SOURCES,summary_filename
    key='finance' if ds.startswith('finance') else ds
    spec=SOURCES[key]
    tokens=[];keys=[]
    for sid in ids:
        fn=summary_filename(spec,int(sid.rsplit('_',1)[1])).replace('.txt','.json')
        f=SUMMARY_ROOT/'responses'/key/fn
        r=read(f);assert rows[sid]['summary'].strip()==r['summary'].strip()
        tokens.append(r['usage']['total_tokens']);keys.append(key+'/'+fn)
    return tokens,keys


def archived_net(ds,seed,channels):
    from fnspid.train_structured_only import MyStructuredModel
    from fnspid.ttt_structured_only import model_args_from_summary
    path,=(ARCHIVE/'full'/f'seed{seed}').glob(f'*_{ds}_seed{seed}_*/summary.json')
    details=read(path);cfg=model_args_from_summary(details)
    net=MyStructuredModel(cfg,1,channels,details['model']['num_classes']).eval()
    ck=path.with_name('best_model.pth')
    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
    return net,sha(ck)


def forward_views(net,raw,all_text,batch=24):
    """All candidate summaries reuse the exact same pre-fusion numerical representations."""
    out=[]
    with torch.inference_mode():
        for i in range(0,len(raw),batch):
            x=raw[i:i+batch];t=all_text[i:i+batch];n,v,_=t.shape
            part=net.encode_modality_parts(x,{},None)
            assert all(k!='summary_text' for k,_ in part)
            pairs=[(k,z.repeat_interleave(v,dim=0)) for k,z in part]
            st=net.encode_summary_text({'summary_text_embedding':t.flatten(0,1)})
            emb,_=net.apply_modality_token_transformer([*pairs,('summary_text',st)])
            pr=net.classify_embedding(emb).softmax(1).view(n,v,-1)
            out.append(pr.cpu().numpy())
    return np.concatenate(out)


def capture(out,physical):
    mapping={0:2,1:3,2:0,3:1}
    os.environ["CUDA_VISIBLE_DEVICES"]=str(mapping[physical])
    device=torch.device("cuda:0")
    start=time.monotonic();plan(out);dest=out/'inputs';dest.mkdir(exist_ok=True)
    from fnspid.train_structured_only import safe_stats
    obs={r['sample_id']:r for r in jsonl(INPUT/'calibration_responses.jsonl') if r['arm']=='blind'}
    records={}
    for ds in DATASETS:
        rows={r['sample_id']:r for r in read(SOURCE/f'{ds}_inputs.json')['rows']}
        with np.load(SOURCE/f'{ds}.npz') as z:
            ix=z['calibration'];ids=z['val_ids'][ix];train_ids=z['train_ids']
            train=z['train_windows'].astype('float32')
            center,scale=safe_stats(train.reshape(-1,train.shape[-1]))
            x=(z['val_windows'][ix].astype('float32')-center)/scale
            bank_x=(train-center)/scale;bank_t=z['train_summary'].astype('float32');true_t=z['val_summary'][ix].astype('float32')
            canonical=z['base'][:,ix];y=z['val_y'][ix]
        # Disallow temporally overlapping near-boundary windows in the reference bank.
        bank_index=np.array([int(i.rsplit('_',1)[1]) for i in train_ids])
        query_index=np.array([int(i.rsplit('_',1)[1]) for i in ids])
        assert (np.diff(bank_index)>0).all() and (np.diff(query_index)>0).all()
        ok=bank_index+x.shape[1]+1<query_index.min()
        days=(original_dates(ids).to_numpy(dtype='datetime64[D]').astype(int)
              if ds.startswith('weather') else query_index)
        bank_x,bank_t,train_ids=bank_x[ok],bank_t[ok],train_ids[ok]
        local,random=choose(bank_x,x,ids)
        text=np.concatenate([true_t[:,None],bank_t[local],bank_t[random]],axis=1)
        pro=[];refs={}
        for j,s in enumerate(SEEDS):
            net,refs[str(s)]=archived_net(ds,s,x.shape[-1])
            net=net.to(device)
            rx=torch.from_numpy(x).to(device);tx=torch.from_numpy(text).to(device)
            pr=forward_views(net,rx,tx)
            np.testing.assert_allclose(pr[:,0],canonical[j],atol=3e-5,rtol=3e-5)
            with torch.inference_mode():
                check=net(rx[:6],{},dict(summary_text_embedding=tx[:6,1])).softmax(1).cpu().numpy()
                np.testing.assert_allclose(check,pr[:6,1],atol=3e-5,rtol=3e-5)
            pro.append(pr)
        st,keys=summaries(ds,ids,rows)
        rr=[obs[i] for i in ids];assert all(r['returned_model']==PIN for r in rr)
        np.savez_compressed(dest/f'{ds}.npz',ids=ids,y=y,day=days,p=np.stack(pro),canonical=canonical,
             reader=[r['prediction'] for r in rr],reader_tokens=[r['usage']['total_tokens'] for r in rr],
             summary_tokens=st,summary_keys=keys,local_ids=train_ids[local],random_ids=train_ids[random])
        records[ds]=dict(sha=sha(dest/f'{ds}.npz'),models=refs,records=len(ids),source_end_index=int(max(bank_index)),
            bank_end_index=int(max(bank_index[ok])),input_start_index=int(min(query_index)),bank_n=len(train_ids))
        print(ds,len(ids),len(train_ids),flush=True)
    frozen(out/'inputs_lock.json',dict(protocol=sha(out/'protocol.json'),records=records))
    write(out/'runtime_inputs.json',dict(seconds=time.monotonic()-start,physical_gpu=physical,logical_gpu=mapping[physical]))


if __name__=='__main__':
    src=str(SRC);sys.path[:0]=[src,str(SRC/'fnspid')]
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--physical-gpu',type=int,choices=range(4),default=0)
    a=p.parse_args();torch.set_num_threads(1)
    with threadpool_limits(limits=1):capture(a.out,a.physical_gpu)
