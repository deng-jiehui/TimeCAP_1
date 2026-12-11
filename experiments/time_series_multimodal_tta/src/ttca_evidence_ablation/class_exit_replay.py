"""A prospectively frozen nested historical replay of class-conditional A0 early exit."""
import argparse
import hashlib
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ablation_stats import ROOT, RUNS, SEEDS, SRC, choose_block, read, sha, skill, write
from a0_final_train import SOURCE, VARIANTS
from a0_llm_hint import MODEL, SEED
from frozen_fifth_replay import PIN, build, execute
from harness import jsonl
from residual_case_reader import REPLAY
from single_case_reader import DatasetBundle, OpenAICompatibleLLMClient, load_env_file, unit
from weather_summary_swap import frozen

OUT = RUNS/'timecap_class_exit_prefix60_k5_q67_d64_lr-3e4_bs-32_ep-12_seed2026'
CITIES = ('weather_hs','weather_ny','weather_sf')


def cutoffs(p):
    label = p.argmax(1)
    conf = p.max(1)
    return dict(group=[float(np.quantile(conf[label == k], 2/3)) if np.any(label==k) else 2. for k in (0,1)],
                global_cut=float(np.quantile(conf, 2/3)))


def early_exit(p, cuts, sid, reader, arm='group'):
    label = int(p.argmax())
    if arm == 'group':
        confident = p[label] >= cuts['group'][label]
    elif arm == 'global_cut':
        confident = p[label] >= cuts['global_cut']
    elif arm == 'random':
        key = hashlib.sha256(f'{SEED}/{sid}'.encode()).digest()[:8]
        confident = int.from_bytes(key, 'big') / 2**64 < 1/3
    elif arm == 'encoder':
        confident = True
    else:
        assert arm == 'reader'
        confident = False
    return (label, False) if confident else (reader(), True)


def split(ds):
    with np.load(REPLAY/ds/'split.npz') as z:
        prefix = z['fit']
        all_ids = z['ids']
    np.testing.assert_array_equal(prefix,np.arange(len(prefix)))
    n=len(prefix)
    return all_ids[:n], (prefix[:3*n//5-24],prefix[3*n//5:4*n//5], prefix[4*n//5+24:])


def bank(out, ds, split_spec=None):
    import torch
    sys.path[:0] = [str(SRC),str(SRC/'fnspid')]
    from fnspid.train_structured_only import MyStructuredModel, safe_stats, set_seed
    torch.set_num_threads(1)
    ids, (fit,cal,later) = split(ds) if split_spec is None else split_spec
    n = len(ids)
    with np.load(SOURCE/f'{ds}.npz') as z:
        np.testing.assert_array_equal(z['train_ids'][:n],ids)
        x=z['train_windows'][:n].astype('float32')
        tx=z['train_summary'][:n].astype('float32')
        y=z['train_y'][:n]
    center,scale=safe_stats(x[fit].reshape(-1,x.shape[-1]))
    x=torch.tensor((x-center)/scale)
    txt=torch.tensor(tx)
    yy=torch.tensor(y[fit],dtype=torch.long)
    weight=1/torch.bincount(yy,minlength=2).float()
    assert torch.isfinite(weight).all()
    folder=out/ds
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'split.npz',ids=ids,fit=fit,cal=cal,later=later)
    branches,freq,summary = VARIANTS['full']
    cfg=SimpleNamespace(d_model=64,n_heads=4,layers=1,dropout=.1,seq_len=x.shape[1],evidence_mode='none',
        timeseries_tokenizer='patch',multi_timeseries_tokenizers=branches,frequency_mode=freq,
        fusion_mode='token_transformer',phase_period=5,event_mode='none',summary_text_mode=summary,
        summary_text_embedding_dim=tx.shape[1])
    vectors=[];probs=[]
    for seed in SEEDS:
        stem=folder/f'seed{seed}'
        cache=stem.with_suffix('.npz')
        if not cache.exists():
            started=time.monotonic()
            set_seed(seed)
            model=MyStructuredModel(cfg,1,x.shape[-1],2)
            opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
            generator=torch.Generator().manual_seed(seed)
            for _ in range(12):
                model.train()
                for ix in torch.randperm(len(yy),generator=generator).split(32):
                    opt.zero_grad(set_to_none=True)
                    logits=model(x[ix],{},dict(summary_text_embedding=txt[ix]))
                    torch.nn.functional.cross_entropy(logits,yy[ix],weight=weight).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    opt.step()
            model.eval()
            scores=[];vec=[]
            with torch.inference_mode():
                for ix in torch.arange(n).split(128):
                    logits,emb=model(x[ix],{},dict(summary_text_embedding=txt[ix]),return_embedding=True,use_retrieval=False)
                    scores.append(logits.softmax(1).numpy());vec.append(emb.numpy())
            torch.save(model.state_dict(),stem.with_suffix('.pt'))
            np.savez_compressed(cache,p=np.concatenate(scores),vectors=unit(np.concatenate(vec)))
            write(stem.with_suffix('.json'),dict(seconds=time.monotonic()-started,seed=seed,epochs=12))
        with np.load(cache) as z:
            probs.append(z['p']);vectors.append(z['vectors'])
    positions=[int(s.rsplit('_',1)[1]) for s in ids]
    meta=read(SOURCE/f'{ds}_inputs.json')
    text={int(r['sample_id'].rsplit('_',1)[1]):r['summary'] for r in meta['rows'] if r['split']=='train'}
    bundle=DatasetBundle(ds,'weather',ds.split('_')[1],positions,[],text,np.empty((0,0)),fit,cal,
                         np.array([],int),tuple(meta['class_names']),24)
    return (bundle,ids,y,fit,cal,later,np.concatenate(vectors,axis=1)/np.sqrt(3),unit(tx),np.mean(probs,axis=0)),probs


def collect(out, ds, part, data, cli, workers):
    ix=data[4] if part=='cal' else data[5]
    clean=(*data[:4],ix,*data[5:])
    jobs,items=build(clean,ds,'cal')
    for j in jobs:
        j['subset']=part
    name=ds+'_'+part
    replies=execute(out,name,jobs,cli,workers)
    logs={r['prompt_hash']:r for r in jsonl(out/f'{name}_responses.jsonl')}
    return np.array([replies[r['base']] for r in items]), np.array([logs[r['base']]['usage']['total_tokens'] for r in items])


def main(out, workers):
    start=time.monotonic()
    out.mkdir(exist_ok=True)
    frozen(out/'protocol.json',dict(seed=SEED,encoder_seeds=SEEDS,model=MODEL,pin=PIN,temperature=0,top_p=1,max_tokens=600,
        lr=.0003,epochs=12,batch_size=32,ridge=None,weight_decay=.0001,device='CPU one training thread',k=5,
        scope='All three weather cities, earliest fit prefix inside original training period, split chronologically again 60/20/20. Remove 24 sample days at each boundary. Fit three A0s from scratch only on new fit prefix. Earlier archived scores and later-city fits never used. These outcomes existed historically, but this slice was not an evaluation set for the routing rule.',
        primary='Skip a natural five-case reader when A0 confidence exceeds its calibration two-thirds quantile for its own predicted class. Calibrate only on earlier timestamps. Compare equal-city macro-F1 with always-call, single global confidence cut and deterministic random skip at nominal one third. Require positive call savings. Report accuracy, balanced accuracy, kappa, paired intervals, McNemar, calls/tokens, three training seeds. No threshold adjustment from later results.',
        scope_gate='Both ensemble A0 and actual base LLM must have positive calibration kappa, fixed-margin permutation p<.05. Negative controls retain original LLM for all arms in the all-city result. Report eligible separately. Full natural later calls are recorded for counterfactual evaluation only.',
        seed_comparison='Intervene on A0 exit scores from three independent trainings, hold shared five-case prompts fixed for a controlled routing ablation. Evaluated production system uses the ensemble for retrieval and routing.',
        prior=['https://arxiv.org/abs/2207.07061','https://arxiv.org/abs/2305.05176'],script_sha=sha(__file__)))
    shutil.copy(Path(__file__).with_name('requirements.txt'),out/'requirements.txt')
    settings={};load_env_file(ROOT/'.env',target=settings)
    assert settings['OPENAI_MODEL']==MODEL
    cli=OpenAICompatibleLLMClient(settings['OPENAI_BASE_URL'],MODEL,api_key=settings['OPENAI_API_KEY'],temperature=0,
                  top_p=1,max_tokens=600,extra_payload={'thinking':{'type':'disabled'}},timeout=60)
    data={};policies={};checks={};blocks={}
    for ds in CITIES:
        d,probs=bank(out,ds);data[ds]=(d,probs)
        v=d[4];resp,_=collect(out,ds,'cal',d,cli,workers)
        checks[ds]={a:skill(d[2][v],p,2,SEED) for a,p in [('a0',d[-1][v].argmax(1)),('reader',resp)]}
        blocks[ds]=max(choose_block(d[2][v],p) for p in [resp,d[-1][v].argmax(1)])
        policies[ds]={name:cutoffs(p[v]) for name,p in zip(['ensemble',*map(str,SEEDS)],[d[-1],*probs])}
        print(ds,[(k,round(x['kappa'],3),round(x['kappa_permutation_p'],4)) for k,x in checks[ds].items()],flush=True)
    eligible=[ds for ds,c in checks.items() if all(m['kappa']>0 and m['kappa_permutation_p']<.05 for m in c.values())]
    frozen(out/'lock.json',dict(skills=checks,eligible=eligible,blocks=blocks,policies=policies))
    for ds,(d,probs) in data.items():
        resp,tokens=collect(out,ds,'later',d,cli,workers)
        ix=d[5]
        np.savez_compressed(out/ds/'reader.npz',ids=d[1][ix],y=d[2][ix],responses=resp,tokens=tokens)
    write(out/'collection.json',dict(seconds=time.monotonic()-start,test_used=False))
    print('Collected all chronological replays',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();main(a.out,a.workers)
