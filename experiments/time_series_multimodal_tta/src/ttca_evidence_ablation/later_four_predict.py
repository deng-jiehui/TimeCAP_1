"""Apply the frozen encoders, issued contexts and identical reader calls without target outcomes."""
import argparse
import os
from pathlib import Path
import time

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from ablation_stats import CANONICAL,SEEDS,read,sha,write
from a0_llm_hint import generate,MODEL
from all_sources_validate import external
from architecture_fusion import scores
from city_transfer_inputs import client
from city_transfer_reader import embeddings,PHYSICAL_TO_LOGICAL
from harness import hash_obj,jsonl
from issued_analog import SOURCE,A0_READER
from later_four_inputs import OUT
from later_four_summary import PIN
from run_timecap_faithful_incontext import DatasetBundle,build_user_prompt,system_prompt
from shared_context_analogs import fuse
from summary_range_inputs import archived_net
from timecap_context_v1 import case_evidence,protected_mix
from verify_timecap_context_v1 import OUT as RELEASE
from weather_summary_swap import frozen

TASKS=tuple(read(OUT/'plan.json')['tasks'])


def features(ds,domain,ids,windows,text):
    import torch
    from fnspid.train_structured_only import safe_stats
    from run_canonical_probability_anchor_reranker import normalize,softmax as canonical_softmax
    with np.load(SOURCE/f'{ds}.npz') as bank:
        train=bank['train_windows'].astype('float32')
        mean,sd=safe_stats(train.reshape(-1,train.shape[-1]))
        raw=np.concatenate([bank['val_windows'][:4],windows]).astype('float32')
        t=np.concatenate([bank['val_summary'][:4],text]).astype('float32') if 'val_summary' in bank else None
        expected=bank['base'][:,:4]
        anchor_ids=bank['val_ids'][:4]
    if t is None:
        from ablation_stats import EMBEDDINGS
        from fnspid.train_structured_only import load_summary_text_embedding_bank
        lookup,_,_=load_summary_text_embedding_bank(str(EMBEDDINGS),set(anchor_ids))
        t=np.concatenate([[lookup[i] for i in anchor_ids],text]).astype('float32')
    x=torch.from_numpy((raw-mean)/sd);t=torch.from_numpy(t)
    canonical=read(CANONICAL)
    pp=[];vv=[]
    for j,seed in enumerate(SEEDS):
        net,h=archived_net(ds,seed,x.shape[-1]);assert h==canonical['artifacts']['checkpoints'][f'{ds}/seed{seed}']['sha256']
        ps=[];vec=[]
        with torch.inference_mode():
            for a,b in zip(x.split(96),t.split(96)):
                logits,z=net(a,{},dict(summary_text_embedding=b),return_embedding=True,use_retrieval=False)
                ps.append(canonical_softmax(logits.numpy()));vec.append(normalize(z.numpy()))
        pr=np.concatenate(ps);np.testing.assert_allclose(pr[:4],expected[j],atol=.001,rtol=.001)
        pp.append(pr[4:]);vv.append(np.concatenate(vec))
    v=np.concatenate(vv,1)/np.sqrt(len(SEEDS))
    with np.load(A0_READER/f'{ds}_vectors.npz') as old:
        np.testing.assert_allclose(v[:4],old['val_vectors'][:4],atol=.001,rtol=.001)
        near=np.argsort(-(v[4:]@old['train_vectors'].T),axis=1,kind='stable')[:,:5]
        refs=old['train_ids'][near]
    return np.asarray(pp,dtype=float),refs


def jobs_for(ds,ids,sums,refs,required):
    dom,target=ds.split('_',1)
    legacy=read(SOURCE/f'{ds}_inputs.json')
    train={r['sample_id']:r for r in legacy['rows'] if r['split']=='train'}
    names=tuple(legacy['class_names'])
    nums=[int(i.rsplit('_',1)[-1]) for i in ids]
    bundle=DatasetBundle(ds,dom,target,nums,[],dict(zip(nums,sums)),np.empty((0,0)),np.array([]),np.array([]),np.arange(len(ids)),names,20)
    jobs=[]
    for j in required:
        demos=[dict(rank=i+1,sample_index=int(k.rsplit('_',1)[1]),summary=train[k]['summary'],label_id=train[k]['train_label']) for i,k in enumerate(refs[j])]
        msg=[dict(role='system',content=system_prompt(bundle)),dict(role='user',content=build_user_prompt(bundle,j,demos))]
        jobs.append(dict(arm='R1',subset='post_benchmark',dataset=ds,sample_id=str(ids[j]),position=int(j),refs=refs[j].tolist(),class_names=names,prompt_hash=hash_obj(msg),messages=msg))
    return jobs


def one(ds,physical,workers):
    domain='finance' if ds.startswith('finance') else ds
    dest=OUT/domain
    meta=OUT/(ds+'_lock.json')
    if meta.exists():
        assert read(meta)['predictions']==sha(OUT/(ds+'_blind.npz'))
        return
    q=np.load(OUT/(domain+'_inputs.npz'))
    by_id={r['id']:r for r in jsonl(dest/'summaries.jsonl')}
    ids=q['ids'];sums=[by_id[k]['summary'] for k in ids]
    assert all(by_id[k]['served']==PIN for k in ids)
    text=embeddings(dest,ids,sums,SOURCE,[ds] if domain!='finance' else ['finance_sp500','finance_nikkei'],physical)
    preds,refs=features(ds,domain,ids,q['windows'],text)
    ids=np.array([ds+'_'+i.rsplit('_',1)[1] for i in ids])
    with np.load(RELEASE/ds/'bank.npz') as bank:
        query=dict(task=ds,ids=ids,windows=q['windows'],origin=q['window_end'] if domain=='finance' else q['days'],
                   window_end=q['window_end'],issued=q['issued'],context=q['context'])
        case,nb=case_evidence(ds,bank,query)
        linear,_=external(bank['context'],bank['labels'],q['context'],preds.shape[-1])
        assert np.max(bank['outcome_available'])<np.min(query['origin'])
    variants={k:[] for k in ('baseline','protected','cases','linear')}
    base=np.concatenate([preds,preds.mean(0,keepdims=True)])
    for vote in range(base.shape[-1]):
        b=softmax(scores(base,vote,.05),axis=-1)
        variants['baseline'].append(b.argmax(-1))
        guarded=np.stack([protected_mix(p,case)[0].argmax(1) for p in b])
        np.testing.assert_array_equal(guarded,b.argmax(-1))
        variants['protected'].append(guarded)
        variants['cases'].append(fuse(b,case).argmax(-1))
        variants['linear'].append(fuse(b,linear).argmax(-1))
    variants={k:np.stack(v) for k,v in variants.items()}
    needed=np.flatnonzero(np.any(np.stack([(v!=v[:1]).any((0,1)) for v in variants.values()]),axis=0))
    jobs=jobs_for(ds,ids,sums,refs,needed)
    frozen(OUT/(ds+'_requests.json'),jobs)
    rows=generate(OUT,ds,jobs,client(MODEL,0,600),workers)
    assert all(r['returned_model']==PIN for r in rows)
    vote=np.zeros(len(ids),int);vote[needed]=[r['prediction'] for r in rows]
    final={k:v[vote,:,np.arange(len(ids))].T for k,v in variants.items()}
    assert np.array_equal(final['protected'],final['baseline'])
    path=OUT/(ds+'_blind.npz')
    np.savez_compressed(path,ids=ids,days=q['days'],neighbors=nb,**final)
    write(meta,dict(n=len(ids),calls=len(needed),covered=int(np.isfinite(case).all(1).sum()),plan=sha(OUT/'plan.json'),
        predictions=sha(path),summaries=sha(dest/'summaries.jsonl'),inputs=sha(OUT/(domain+'_inputs.npz')),
        bank=sha(RELEASE/ds/'bank.npz'),code=sha(__file__)))
    print(ds,'blind predictions sealed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--physical-gpu',type=int,choices=range(4),required=True)
    p.add_argument('--task',choices=TASKS);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();os.environ['CUDA_VISIBLE_DEVICES']=str(PHYSICAL_TO_LOGICAL[a.physical_gpu])
    os.environ['TOKENIZERS_PARALLELISM']='false'
    import torch
    torch.set_num_threads(1)
    with threadpool_limits(1):
        for task in ([a.task] if a.task else TASKS):one(task,a.physical_gpu,a.workers)
