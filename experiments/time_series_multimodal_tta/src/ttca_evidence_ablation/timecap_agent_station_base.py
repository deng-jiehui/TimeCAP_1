"""Evaluate the original v1 head exactly, requesting summaries only for unresolved station days."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from ablation_stats import SEEDS, SRC, read, sha, write
from a0_llm_hint import generate,MODEL
from architecture_fusion import scores
from city_transfer_inputs import client
from harness import hash_obj
from issued_analog import SOURCE, DEFAULT
from later_four_predict import features
from later_four_summary import PIN
from summary_range_external import collect_summaries
from timecap_context_v1 import case_evidence
from timecap_agent_station_data import OUT,TASKS
from verify_timecap_context_v1 import OUT as RELEASE

NAMES={'weather_ny':'New York City','weather_sf':'San Francisco','weather_hs':'Houston'}


def vectors(folder,task,keys,summaries):
    from fnspid.build_timecap_summary_embeddings import load_sentence_transformer
    from fnspid.common import compact_text
    path=folder/'vectors.npz'
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z['ids'],keys)
            assert read(folder/'vector_check.json')['summaries']==sha(folder/'summaries.jsonl')
            return z['x']
    meta=read(SRC.parent/'data/timecap/deepseek_qwen3_summary_embeddings_record_aligned_v1.manifest.json')
    bank={r['sample_id']:r['summary'] for r in read(SOURCE/f'{task}_inputs.json')['rows'] if r['split']=='train'}
    with np.load(SOURCE/f'{task}.npz') as z:
        ix=[0,30];anchor=z['train_summary'][ix];texts=[*summaries,*[bank[i] for i in z['train_ids'][ix]]]
    text=[meta['instruction']+'\n'+compact_text(t,max_chars=meta['max_text_chars']) for t in texts]
    embedder=load_sentence_transformer(Path(meta['model_dir']),'cpu',32768)
    v=embedder.encode(text,batch_size=4,normalize_embeddings=True,show_progress_bar=False).astype('float32')
    cos=(anchor*v[len(keys):]).sum(1)/np.linalg.norm(anchor,axis=1)
    assert min(cos)>.999,cos
    write(folder/'vector_check.json',dict(cosines=cos.tolist(),summaries=sha(folder/'summaries.jsonl'),device='cpu'))
    np.savez_compressed(path,ids=keys,x=v[:len(keys)])
    return v[:len(keys)]


def reader_jobs(task, ids, summaries, refs, positions):
    from run_timecap_faithful_incontext import DatasetBundle,build_user_prompt,system_prompt
    original=read(SOURCE/(task+'_inputs.json'))
    historical={r['sample_id']:r for r in original['rows'] if r['split']=='train'}
    numeric=lambda name:int(name.rsplit('_',1)[-1])
    keys=list(map(numeric,ids))
    text={numeric(i):r['summary'] for i,r in historical.items()}
    assert set(keys).isdisjoint(text)
    text.update(zip(keys,summaries))
    classes=tuple(original['class_names'])
    bundle=DatasetBundle(task,'weather',task.split('_')[1],keys,[],text,np.empty((0,0)),np.array([]),
                         np.array([]),np.arange(len(keys)),classes,24)
    jobs=[]
    for i in positions:
        demos=[dict(rank=j+1,sample_index=numeric(ref),label_id=historical[ref]['train_label']) for j,ref in enumerate(refs[i])]
        msg=[dict(role='system',content=system_prompt(bundle)),dict(role='user',content=build_user_prompt(bundle,i,demos))]
        jobs.append(dict(arm='R1',subset='station',dataset=task,sample_id=str(ids[i]),position=int(i),
                         refs=refs[i].tolist(),class_names=classes,prompt_hash=hash_obj(msg),messages=msg))
    return jobs


def base(out,part,task):
    import torch
    torch.set_num_threads(2)
    folder=out/part/(task+'_base');folder.mkdir(exist_ok=True)
    packed=out/part/(task+'.npz')
    assert sha(packed)==read(packed.with_suffix('.json'))['sha256']
    final=folder/'base.npz'
    if final.exists():
        assert sha(final)==read(folder/'lock.json')['output'] and sha(packed)==read(folder/'lock.json')['inputs']
        return
    with np.load(packed) as z:
        good=np.flatnonzero(np.isfinite(z['windows']).all((1,2)))
        dates=pd.DatetimeIndex(z['days'][good]);x=z['windows'][good];g=z['context'][good]
    ids=np.array([task+'_'+d.strftime('%Y%m%d') for d in dates])
    q=dict(task=task,ids=ids,windows=x,context=g,origin=dates.to_numpy(),window_end=(dates-pd.Timedelta(minutes=1)).to_numpy(),
           issued=(dates-pd.Timedelta(hours=12)).to_numpy())
    b=RELEASE/task/'bank.npz'
    assert sha(b)==read(RELEASE/'audit.json')['packs'][task]['bank.npz']
    with np.load(b) as bank:
        case,_=case_evidence(task,bank,q)
    cut=read(DEFAULT/'locked/protocol.json')['tasks'][task]['cuts']['joint']
    minimum=.75*case[:,1];maximum=minimum+.25
    fixed=(minimum>=cut)|(maximum<cut)
    idx=np.flatnonzero(~fixed)
    decisions=np.tile((minimum>=cut).astype(int),(4,1))
    if len(idx):
        keys=[NAMES[task]+'/'+str(d.date()) for d in dates[idx]]
        recs=collect_summaries(folder,dict(zip(keys,x[idx])))
        sums=[recs[k]['summary'] for k in keys]
        emb=vectors(folder,task,keys,sums)
        inputs,refs=features(task,task,ids[idx],x[idx],emb)
        prob=np.concatenate([inputs,inputs.mean(0,keepdims=True)])
        # Enumerate the two possible reader votes over all three encoders and ensemble.
        options=[]
        for vote in (0,1):
            local=softmax(scores(prob,vote,.05),axis=-1)
            rr=.75*case[idx,1]+.25*local[:,:,1]
            options.append(np.where(np.isfinite(rr),rr>=cut,local.argmax(2)))
        options=np.asarray(options)
        needed=np.flatnonzero((options[0]!=options[1]).any(0))
        jobs=reader_jobs(task,ids[idx],sums,refs,needed)
        responses=generate(folder,'reader',jobs,client(MODEL,0,600),2)
        assert all(r['returned_model']==PIN for r in responses)
        votes=np.zeros(len(idx),int);votes[needed]=[r['prediction'] for r in responses]
        decisions[:,idx]=options[votes,:,np.arange(len(idx))].T
    else:
        needed=[]
    np.savez_compressed(final,ids=ids,positions=good,v1=decisions,case=case[:,1])
    write(folder/'lock.json',dict(inputs=sha(packed),bank=sha(b),cut=cut,complete=len(ids),certified=int(fixed.sum()),
                                  summaries=len(idx),reader=len(needed),output=sha(final),served=PIN))
    print(part,task,read(folder/'lock.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('part',choices=['cal','test']);p.add_argument('--task',choices=TASKS)
    p.add_argument('--out',type=Path,default=OUT);a=p.parse_args()
    for t in [a.task] if a.task else TASKS:base(a.out,a.part,t)
