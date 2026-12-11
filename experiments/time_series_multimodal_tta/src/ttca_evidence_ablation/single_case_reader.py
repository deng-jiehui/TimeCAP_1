"""One-slot, same-label intervention to measure the downstream reader's case preferences."""
import argparse
import sys
from pathlib import Path

import numpy as np

from ablation_stats import DATASETS, ROOT, RUNS, SRC, read, sha, write
from a0_final_train import SOURCE
from a0_llm_hint import ARCHIVE,MODEL,SEED,generate
from harness import hash_obj,jsonl
from vote_transition_a0retrieval import INPUT
from weather_summary_swap import frozen

sys.path.insert(0,str(SRC))
from llm_evidence_client import OpenAICompatibleLLMClient,load_env_file
from run_timecap_faithful_incontext import DatasetBundle,build_user_prompt,system_prompt

OUT=RUNS/'timecap_reader_supervised_case5_pool32_ridge10_seed2026'
FEATURES=['a0_cosine','summary_cosine','seed_disagreement','similarity_to_first_four']


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def prepare(part):
    validated=read(INPUT/'locked.json')['eligible']
    old=jsonl(ARCHIVE/f'{part}_responses_requests.jsonl')
    pairs=[]
    info=[]
    for ds in validated:
        details=read(SOURCE/f'{ds}_inputs.json')
        with np.load(SOURCE/f'{ds}.npz') as z:
            tids,vids,y=z['train_ids'],z['val_ids'],z['train_y']
            tx,vx=unit(z['train_summary'].astype(float)),unit(z['val_summary'].astype(float))
        with np.load(ARCHIVE/f'{ds}_vectors.npz') as z:
            np.testing.assert_array_equal(z['train_ids'],tids)
            np.testing.assert_array_equal(z['val_ids'],vids)
            bank,query=z['train_vectors'],z['val_vectors']
        sim=query@bank.T
        sims_text=vx@tx.T
        raw_ids=np.array([int(s.rsplit('_',1)[1]) for s in [*tids,*vids]])
        text={int(r['sample_id'].rsplit('_',1)[1]):r['summary'] for r in details['rows']}
        domain,target=ds.split('_',1)
        bundle=DatasetBundle(ds,domain,target,raw_ids.tolist(),[],text,np.empty((0,0)),
                  np.arange(len(tids)),np.arange(len(tids),len(raw_ids)),np.array([],int),
                  tuple(details['class_names']),24 if domain=='weather' else 20)
        for r in (v for v in old if v['dataset']==ds):
            i=r['position']
            sid=r['sample_id']
            candidates=np.argsort(-sim[i],kind='stable')[:32]
            top=candidates[:5]
            assert vids[i]==sid and list(tids[top])==r['reference_ids']
            pool=candidates[5:]
            eligible=pool[y[pool]==y[top[4]]]
            m=dict(dataset=ds,id=sid,position=i,base_refs=tids[top].tolist(),available=bool(len(eligible)))
            if not len(eligible):
                info.append(m)
                continue
            alt=int(eligible[np.argmax(sims_text[i,eligible])])
            q=query[i].reshape(3,-1)
            def feature(j):
                per_seed=3*(bank[j].reshape(3,-1)*q).sum(1)
                return np.array([sim[i,j],sims_text[i,j],np.std(per_seed),np.max(bank[top[:4]]@bank[j])])
            refs=top.copy()
            refs[4]=alt
            assert y[refs[4]]==y[top[4]] and len(set(refs))==5
            demos=[dict(rank=j+1,sample_index=int(raw_ids[k]),summary=text[raw_ids[k]],label_id=int(y[k]))
                   for j,k in enumerate(refs)]
            msgs=[dict(role='system',content=system_prompt(bundle)),
                  dict(role='user',content=build_user_prompt(bundle,len(tids)+i,demos))]
            base=r['messages']
            assert hash_obj(base)==r['prompt_hash']
            old_summary=text[int(raw_ids[top[4]])]
            new_summary=text[int(raw_ids[alt])]
            assert base[0]==msgs[0] and base[1]['content'].replace('Summary #5: '+old_summary,
                       'Summary #5: '+new_summary,1)==msgs[1]['content']
            if msgs==base:
                m['available']=False
                info.append(m)
                continue
            group=[]
            for arm,messages,chosen in [('base',base,top),('replacement',msgs,refs)]:
                group.append(dict(arm=arm,dataset=ds,sample_id=sid,position=i,subset=part,class_names=r['class_names'],
                    refs=tids[chosen].tolist(),prompt_hash=hash_obj(messages),messages=messages))
            m.update(alternative=str(tids[alt]),delta=(feature(alt)-feature(top[4])).tolist(),
                     hashes={v['arm']:v['prompt_hash'] for v in group})
            pairs.append(group)
            info.append(m)
    return pairs,info


def main(out,part,workers):
    out.mkdir(exist_ok=True)
    proto=dict(task='Train a reader-supervised case selection head with paired single-slot interventions',
      k=5,pool=32,features=FEATURES,slot=5,model=MODEL,temperature=0,top_p=1,max_tokens=600,seed=SEED,
      design='Preserve first four original ordered A0 cases, query, system, final instruction and fifth outcome exactly. Alternative is highest frozen Qwen summary cosine among A0 ranks 6-32 with the original fifth label. No direct query forecast shown. One downstream LLM call at inference.',
      train='All original joint-skill eligible tasks also subject to contemporaneous skill check. Regress the paired marginal macro-F1 utility difference of the two real reader responses onto differences in candidate features using a shared ridge head (alpha 10), task-equal weights, RMS scales without centering and no intercept. Positive score picks alternative. Freeze before later responses. No scores or tuning on official test.',
      ablate=['always original (strong ordinary A0-retrieval LLM)','unconditionally use alternative on eligible queries',
              'train on shuffled utility within task','drop all A0-derived features: text only','model-free, use higher text cosine'],
      generation='Paired interleaved full earlier calibration. Existing ordinary blind repeats separately quantify historical output variability. New time-matched baseline and alternate for later active tasks. No alternative -> same original output. Remaining tasks carried unchanged.',
      primary='Full vs original and shuffled preference head on seven equal macro-F1 with positive paired lower limit for attributable benefit. Dates previously used for development. An exploratory failure does not justify choosing another ablation using this partition.',
      literature=['https://arxiv.org/abs/2112.08633','https://arxiv.org/abs/2502.11418'],sha=sha(__file__))
    frozen(out/'protocol.json',proto)
    groups,info=prepare(part)
    frozen(out/f'{part}_inputs.json',info)
    if part=='select':
        assert (out/'locked.json').is_file()
    rng=np.random.default_rng(SEED)
    jobs=[groups[i][j] for i in rng.permutation(len(groups)) for j in rng.permutation(2)]
    print(part,'matched interventions:',len(groups),'out of',len(info),flush=True)
    env={}
    load_env_file(ROOT/'.env',target=env)
    assert env['OPENAI_MODEL']==MODEL
    client=OpenAICompatibleLLMClient(env['OPENAI_BASE_URL'],MODEL,api_key=env['OPENAI_API_KEY'],
            temperature=0,top_p=1,max_tokens=600,extra_payload={'thinking':{'type':'disabled'}},timeout=60)
    result=generate(out,part,jobs,client,workers)
    assert {r['returned_model'] for r in result}=={read(INPUT/'locked.json')['returned_model']}
    write(out/f'{part}_audit.json',dict(cases=len(groups),api_calls=len(result),file_sha=sha(out/f'{part}_responses.jsonl')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--part',choices=['calibration','select'],default='calibration')
    p.add_argument('--workers',type=int,default=6)
    opt=p.parse_args()
    main(opt.out,opt.part,opt.workers)
