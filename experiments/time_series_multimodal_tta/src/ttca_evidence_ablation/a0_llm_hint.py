"""One-pass paired experiment showing or hiding a frozen A0 prediction in identical retrieval prompts."""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ablation_stats import DATASETS, ROOT, RUNS, SRC, choose_block, read, sha, skill, write
from a0_final_train import SOURCE
from harness import hash_obj, jsonl, parse_prediction

ARCHIVE=RUNS/'a0_retrieval_static_20261109_lr-3e4_bs-32_seed-2026'
MODEL='deepseek-v4.1-flash-1017'
SEED=2026
MARKER='Additional forecast from the A0 time-series classifier for this query: '


def prepare(run, source, archive):
    protocol=dict(source=str(source.resolve()),archive=str(archive.resolve()),model=MODEL,temperature=0.,top_p=1.,
        seed=SEED,max_tokens=600,thinking='disabled',script_sha256=sha(__file__),
        a0='canonical three-seed mean probabilities (2022,2024,2026); no true query label in prompt',
        retrieval='archived A0 R1 ordered five train examples and original P4 instructions',
        intervention=MARKER+'predicted label and per-class probabilities (4 decimals); inserted before final instruction',
        calibration='base A0 and freshly generated no-hint LLM skill before select; positive kappa and fixed-margin permutation p<.05 for both; financial tasks and single-class calibration are negative controls',
        primary='seven-task equal average on all 891 historical select IDs; no tuning, one paired time block bootstrap with cal length and 5000 resamples, exact McNemar; skilled tasks secondary',
        scope='historical development validation, original test excluded. Prompt-order randomized and paired, zero-temperature decoding seed is not an independent replicate.')
    run.mkdir(parents=True,exist_ok=True)
    lock=run/'protocol.json'
    if lock.exists():
        assert read(lock)==protocol
    else:
        write(lock,protocol)
    jobs={}
    manifest=[]
    for subset in ('calibration','select'):
        originals=jsonl(archive/f'{subset}_responses_requests.jsonl')
        rows=[]
        for ds in DATASETS:
            dsrows=[r for r in originals if r['dataset']==ds]
            with np.load(source/f'{ds}.npz') as z:
                ids=z['val_ids']; train_ids=set(z['train_ids']); ix=z[subset]
                probs=z['base'].mean(0); probs=np.asarray(probs)
                assert len(dsrows)==len(ix) and {r['position'] for r in dsrows}==set(ix.tolist())
                assert len(set(r['sample_id'] for r in dsrows))==len(ix)
            names=read(source/f'{ds}_inputs.json')['class_names']
            for row in dsrows:
                i=row['position']; sid=row['sample_id']; refs=row['reference_ids']
                assert sid==ids[i] and len(refs)==len(set(refs))==5 and set(refs)<=train_ids
                assert row['class_names']==names and subset==row['subset']
                base=row['messages']
                assert len(base)==2 and hash_obj(base)==row['prompt_hash']
                start,instruction=base[-1]['content'].rsplit('\n\n',1)
                p=probs[i]; assert np.isfinite(p).all() and np.isclose(p.sum(),1.)
                a0=int(p.argmax()); hint=MARKER+names[a0]+'. Class probabilities: '+', '.join(f'{n}={v:.4f}' for n,v in zip(names,p))+'.'
                alt=[base[0],{**base[1],'content':start+'\n\n'+hint+'\n\n'+instruction}]
                assert MARKER not in base[1]['content'] and alt[1]['content'].replace(hint+'\n\n','')==base[1]['content']
                common=dict(dataset=ds,sample_id=sid,position=i,subset=subset,class_names=names,refs=refs,a0=a0)
                pair=[]
                for arm,messages in ([('blind',base)] if subset=='calibration' else [('blind',base),('hint',alt)]):
                    ph=hash_obj(messages)
                    pair.append(dict(**common,arm=arm,prompt_hash=ph,messages=messages))
                    manifest.append(dict(**common,arm=arm,prompt_hash=ph,blind_hash=row['prompt_hash'],
                                         hint=hint if arm=='hint' else None))
                rows.append(pair)
        rng=np.random.default_rng(SEED)
        pairs=[rows[k] for k in rng.permutation(len(rows))]
        jobs[subset]=[job for pair in pairs for job in (pair if rng.integers(2) else pair[::-1])]
    data=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in manifest)
    target=run/'prompt_manifest.jsonl'
    if target.exists(): assert target.read_text()==data
    else: target.write_text(data)
    return jobs


def generate(run,name,jobs,client,workers):
    path=run/f'{name}_responses.jsonl'
    records=jsonl(path); known={r['prompt_hash']:r for r in records}
    assert len(known)==len(records)
    for j in jobs:
        if j['prompt_hash'] in known:
            r=known[j['prompt_hash']]
            assert all(r[k]==j[k] for k in ('arm','dataset','sample_id','subset'))
    pending=[j for j in jobs if j['prompt_hash'] not in known]
    def call(j):
        began=time.monotonic()
        for attempt in range(4):
            try:
                res=client.chat(j['messages'],seed=SEED)
                ch=res['choices'][0]; content=ch['message']['content']
                idx=parse_prediction(content,j['class_names'])
                assert res.get('model') and ch.get('finish_reason')=='stop'
                return {k:v for k,v in j.items() if k!='messages'}|dict(prediction=idx,raw=content,
                    returned_model=res['model'],fingerprint=res.get('system_fingerprint'),usage=res.get('usage'),
                    seconds=time.monotonic()-began,attempts=attempt+1)
            except Exception as exc:
                msg=str(exc)
                if attempt==3 or any('HTTP '+str(k)+':' in msg for k in (400,401,402,403,404)):
                    raise RuntimeError(j['sample_id']+' '+j['arm']+' '+msg[:220]) from None
                time.sleep(2**(attempt+1))
    with path.open('a',buffering=1) as out, ThreadPoolExecutor(max_workers=workers) as pool:
        # Keep a bounded outstanding queue, so a provider failure aborts promptly.
        for begin in range(0,len(pending),workers*4):
            fs=[pool.submit(call,j) for j in pending[begin:begin+workers*4]]
            for fut in as_completed(fs):
                row=fut.result()
                out.write(json.dumps(row,ensure_ascii=False)+'\n')
                known[row['prompt_hash']]=row
            print(name,len(known),'valid',flush=True)
    return [known[j['prompt_hash']] for j in jobs]


def calibrate(run,source,rows):
    measures={};blocks={};active=[]
    versions={r['returned_model'] for r in rows}
    assert len(versions)==1
    for i,ds in enumerate(DATASETS):
        subset=sorted((r for r in rows if r['dataset']==ds),key=lambda r:r['position'])
        with np.load(source/f'{ds}.npz') as z:
            idx=z['calibration'];np.testing.assert_array_equal(idx,[s['position'] for s in subset])
            y=z['val_y'][idx]; p=z['base'].mean(0)[idx]; pred=np.array([r['prediction'] for r in subset])
        measures[ds]={name:skill(y,labels,p.shape[1],SEED+i) for name,labels in [('A0',p.argmax(1)),('LLM',pred)]}
        if not ds.startswith('finance') and len(np.unique(y))>1 and all(s['kappa']>0 and s['kappa_permutation_p']<.05 for s in measures[ds].values()):
            active.append(ds)
        blocks[ds]=choose_block(y,pred)
    return dict(returned_model=next(iter(versions)),base_skill=measures,eligible=active,blocks=blocks,
                source_protocol_sha256=sha(run/'protocol.json'),calibration_responses_sha256=sha(run/'calibration_responses.jsonl'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--source',type=Path,default=SOURCE)
    parser.add_argument('--archive',type=Path,default=ARCHIVE)
    parser.add_argument('--workers',type=int,default=12)
    opt=parser.parse_args()
    jobs=prepare(opt.run,opt.source,opt.archive)
    sys.path.insert(0,str(SRC))
    from llm_evidence_client import OpenAICompatibleLLMClient,load_env_file
    settings={};load_env_file(ROOT/'.env',target=settings)
    assert settings['OPENAI_MODEL']==MODEL
    client=OpenAICompatibleLLMClient(settings['OPENAI_BASE_URL'],MODEL,api_key=settings['OPENAI_API_KEY'],
            temperature=0.,top_p=1.,max_tokens=600,extra_payload={'thinking':{'type':'disabled'}},timeout=60)
    start=time.monotonic()
    cal=generate(opt.run,'calibration',jobs['calibration'],client,opt.workers)
    frozen=calibrate(opt.run,opt.source,cal)
    file=opt.run/'locked.json'
    if file.exists(): assert read(file)==frozen
    else: write(file,frozen)
    print('base skill before scoring, kappa / balanced accuracy / permutation p',flush=True)
    for ds,both in frozen['base_skill'].items():
        print(ds,{n:[round(v[k],5) for k in ('kappa','balanced_accuracy','kappa_permutation_p')] for n,v in both.items()},flush=True)
    rows=generate(opt.run,'select',jobs['select'],client,opt.workers)
    assert {r['returned_model'] for r in rows}=={frozen['returned_model']}
    print('all generations verified',len(rows),flush=True)
    write(opt.run/'generation.json',dict(total_calibration=len(cal),total_select=len(rows),seconds=time.monotonic()-start,
            returned_model=frozen['returned_model'],select_responses_sha256=sha(opt.run/'select_responses.jsonl')))


if __name__=='__main__':
    main()
