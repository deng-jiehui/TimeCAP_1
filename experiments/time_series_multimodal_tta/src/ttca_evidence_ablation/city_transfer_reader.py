"""Retrieve five older source-city cases with the frozen A0 and classify each external city day."""
import argparse
import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

PHYSICAL_TO_LOGICAL = {0: 2, 1: 3, 2: 0, 3: 1}


def embeddings(dest, ids, summaries, source, sources, physical):
    import torch
    from ablation_stats import SRC, read, sha, write
    from fnspid.build_timecap_summary_embeddings import load_sentence_transformer
    from fnspid.common import compact_text

    manifest = read(SRC.parent/'data/timecap/deepseek_qwen3_summary_embeddings_record_aligned_v1.manifest.json')
    provenance = dict(summaries=sha(dest/'summaries.jsonl'), model=manifest['model_dir'],
                      instruction=manifest['instruction'], max_chars=manifest['max_text_chars'])
    path = dest/'embeddings.npz'
    if path.exists():
        assert read(dest/'embedding_check.json')['inputs'] == provenance
        with np.load(path) as saved:
            np.testing.assert_array_equal(saved['ids'], ids)
            return saved['vectors']
    texts = list(summaries)
    anchors = []
    for ds in sources:
        bank = {r['sample_id']: r['summary'] for r in read(source/f'{ds}_inputs.json')['rows'] if r['split']=='train'}
        with np.load(source/f'{ds}.npz') as z:
            for i in (0,30):
                texts.append(bank[z['train_ids'][i]])
                anchors.append(z['train_summary'][i])
    assert torch.cuda.is_available()
    encoder = load_sentence_transformer(Path(manifest['model_dir']), 'cuda:0', 32768)
    texts = [manifest['instruction']+'\n'+compact_text(v, max_chars=manifest['max_text_chars']) for v in texts]
    vec = encoder.encode(texts, batch_size=8, normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=False).astype('float32')
    check = np.array(anchors)
    cosines = (check * vec[len(ids):]).sum(1)/np.linalg.norm(check,axis=1)
    assert np.min(cosines) > .999, cosines
    write(dest/'embedding_check.json',dict(inputs=provenance,source_cosines=cosines.tolist(),
                                         physical_gpu=physical,logical_gpu=PHYSICAL_TO_LOGICAL[physical]))
    np.savez_compressed(path, ids=ids, vectors=vec[:len(ids)])
    return vec[:len(ids)]


def project(ds, x, text, fit, source_vec, source_prob):
    import torch
    from a0_final_train import SOURCE, VARIANTS
    from ablation_stats import SEEDS
    from fnspid.train_structured_only import MyStructuredModel, safe_stats
    from residual_case_reader import REPLAY
    from single_case_reader import unit
    ix = fit[:4]
    with np.load(SOURCE/f'{ds}.npz') as z:
        train = z['train_windows'].astype('float32')
        center,scale = safe_stats(train[fit].reshape(-1,5))
        windows = torch.tensor((np.concatenate([train[ix],x.astype('float32')])-center)/scale)
        summaries = torch.tensor(np.concatenate([z['train_summary'][ix].astype('float32'),text]))
    branches, freq, mode = VARIANTS['full']
    cfg = SimpleNamespace(d_model=64,n_heads=4,layers=1,dropout=.1,seq_len=24,evidence_mode='none',
                timeseries_tokenizer='patch',multi_timeseries_tokenizers=branches,frequency_mode=freq,
                fusion_mode='token_transformer',phase_period=5,event_mode='none',summary_text_mode=mode,
                summary_text_embedding_dim=text.shape[1])
    vectors,probs = [],[]
    for seed in SEEDS:
        net=MyStructuredModel(cfg,1,5,2)
        net.load_state_dict(torch.load(REPLAY/ds/f'full_seed{seed}.pt',map_location='cpu',weights_only=True))
        net.eval()
        with torch.inference_mode():
            logits,v=net(windows,{}, {'summary_text_embedding':summaries},return_embedding=True,use_retrieval=False)
        vectors.append(unit(v.numpy()))
        probs.append(logits.softmax(1).numpy())
    vec=np.concatenate(vectors,axis=1)/np.sqrt(len(SEEDS))
    p=np.mean(probs,axis=0)
    np.testing.assert_allclose(vec[:len(ix)],source_vec[ix],atol=2e-5)
    np.testing.assert_allclose(p[:len(ix)],source_prob[ix],atol=2e-5)
    return vec[len(ix):],p[len(ix):]


def run(part, physical, workers):
    os.environ['CUDA_VISIBLE_DEVICES']=str(PHYSICAL_TO_LOGICAL[physical])
    os.environ['TOKENIZERS_PARALLELISM']='false'
    from city_transfer_inputs import CITIES, MODEL, OUT, client, periods
    from frozen_fifth_replay import SOURCE, execute, load_bank
    from harness import hash_obj,jsonl
    from ablation_stats import read,sha,write
    from single_case_reader import build_user_prompt,system_prompt
    from run_timecap_faithful_incontext import CITY_NAMES
    from weather_summary_swap import frozen
    start=time.monotonic()
    dest=OUT/part
    if part=='later':
        assert (OUT/'locked.json').exists()
    assert read(dest/'summaries_complete.json')['sha']==sha(dest/'summaries.jsonl')
    data={r['id']:r['summary'] for r in jsonl(dest/'summaries.jsonl')}
    ids=sorted(data)
    vectors=embeddings(dest,ids,[data[s] for s in ids],SOURCE,CITIES.values(),physical)
    vector_map=dict(zip(ids,vectors))
    jobs=[]
    for city,ds in CITIES.items():
        b,source_ids,y,fit,_,_,bank,_,p=load_bank(ds)
        assert tuple(b.class_names)==('not rain','rain')
        with np.load(dest/(city.replace(' ','_')+'_raw.npz')) as z:
            dates=pd.DatetimeIndex(z['dates'])
            sample_ids=[city+'/'+d.strftime('%Y-%m-%d') for d in dates]
            vec,prob=project(ds,z['x'],np.stack([vector_map[s] for s in sample_ids]),fit,bank,p)
        span,take=periods(part)
        assert dates.equals(span[take])
        codes=dates.map(pd.Timestamp.toordinal).tolist()
        assert not(set(codes)&set(b.indices))
        bundle=replace(b,target=city,indices=[*b.indices,*codes],
                       summaries={**b.summaries,**dict(zip(codes,[data[s] for s in sample_ids]))})
        CITY_NAMES[city]=city
        for i,sid in enumerate(sample_ids):
            ref=fit[np.argsort(-(bank[fit]@vec[i]),kind='stable')[:5]]
            demos=[dict(rank=k+1,sample_index=b.indices[r],label_id=int(y[r])) for k,r in enumerate(ref)]
            msg=[dict(role='system',content=system_prompt(bundle)),dict(role='user',content=build_user_prompt(bundle,len(b.indices)+i,demos))]
            jobs.append(dict(arm='reader',dataset=city,sample_id=sid,position=i,subset=part,
                        class_names=list(b.class_names),refs=source_ids[ref].tolist(),a0=int(prob[i].argmax()),
                        prompt_hash=hash_obj(msg),messages=msg))
    assert sorted(j['sample_id'] for j in jobs)==ids
    frozen(dest/'reader_manifest.json',[{k:v for k,v in j.items() if k!='messages'} for j in jobs])
    replies=execute(dest,'reader',jobs,client(MODEL,0,600),workers)
    write(dest/'reader_complete.json',dict(n=len(replies),responses=sha(dest/'reader_responses.jsonl'),seconds=time.monotonic()-start))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part',choices=('cal','later'),required=True)
    parser.add_argument('--physical-gpu',type=int,choices=tuple(PHYSICAL_TO_LOGICAL),default=0)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    run(args.part,args.physical_gpu,args.workers)
