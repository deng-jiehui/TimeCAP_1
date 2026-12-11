"""Collect paired show/hide treatments before training a one-call disclosure policy."""
import argparse
import sys
from pathlib import Path

import numpy as np

from ablation_stats import DATASETS, ROOT, RUNS, SRC, read, sha, write
from a0_final_train import SOURCE
from a0_llm_hint import ARCHIVE, MARKER, MODEL, SEED, generate
from harness import hash_obj,jsonl
from residual_case_reader import OUT as INTERNAL, data, make_jobs
from vote_transition_a0retrieval import INPUT
from weather_summary_swap import frozen

sys.path.insert(0,str(SRC))
from llm_evidence_client import OpenAICompatibleLLMClient,load_env_file

OUT=RUNS/'timecap_prompt_utility_ridge10_k5_seed2026'


def pair(job,p,ref_labels):
    prior=int(p.argmax())
    ordered=np.sort(p)
    margin=float(ordered[-1]-ordered[-2])
    support=float(np.mean(np.asarray(ref_labels)==prior))
    names=job['class_names']
    hint=MARKER+names[prior]+'. Class probabilities: '+', '.join(f'{n}={v:.4f}' for n,v in zip(names,p))+'.'
    base=job['messages']
    prefix,end=base[1]['content'].rsplit('\n\n',1)
    jobs=[]
    for arm in ('blind','hint'):
        msg=base if arm=='blind' else [base[0],dict(role='user',content=prefix+'\n\n'+hint+'\n\n'+end)]
        jobs.append(dict(job,arm=arm,messages=msg,prompt_hash=hash_obj(msg)))
    return jobs,dict(dataset=job['dataset'],id=job['sample_id'],position=job['position'],a0=prior,
                     margin=margin,support=support,hashes={r['arm']:r['prompt_hash'] for r in jobs})


def archive_parts(part):
    requests=jsonl(ARCHIVE/f'{part}_responses_requests.jsonl')
    skill=read(INPUT/'locked.json')
    pairs=[]
    manifest=[]
    for ds in DATASETS:
        if ds not in skill['eligible']:
            continue
        with np.load(SOURCE/f'{ds}.npz') as z:
            ids=z['val_ids'];p=z['base'].mean(0);labels=dict(zip(z['train_ids'],z['train_y']))
        for r in (r for r in requests if r['dataset']==ds):
            i=r['position']
            assert ids[i]==r['sample_id']
            job=dict(dataset=ds,sample_id=r['sample_id'],subset=part,position=i,refs=r['reference_ids'],
                     class_names=r['class_names'],messages=r['messages'])
            js,m=pair(job,p[i],[labels[s] for s in job['refs']])
            assert js[0]['prompt_hash']==r['prompt_hash']
            pairs.append(js)
            manifest.append(m)
    return pairs,manifest


def internal_parts(part):
    bundle,ids,y,probs,bank,cal,later=data()
    ix=cal if part=='calibration' else later
    lookup={str(s):i for i,s in enumerate(ids)}
    jobs=make_jobs(bundle,ids,y,probs,bank,ix,['ordinary'],part)
    pairs=[]
    manifest=[]
    for r in jobs:
        js,m=pair(r,probs[r['position']],[y[lookup[s]] for s in r['refs']])
        pairs.append(js)
        manifest.append(m)
    return pairs,manifest


def collect(out,region,part,workers):
    out.mkdir(exist_ok=True)
    frozen(out/'protocol.json',dict(model=MODEL,returned_model=read(INPUT/'locked.json')['returned_model'],seed=SEED,
          decoding='Temperature zero, top_p 1, max output 600; one final LLM call per deployed query.',
          method='Train a disclosure head using the within-query difference between truth-based utility of showing and hiding the exact same A0 opinion, while all five references remain fixed. Local macro-F1 utility is the directional derivative at the blind calibration confusion matrix. Features: label-invariant A0 probability margin, fraction of five retrieved outcomes agreeing with A0, their product, calibrated task offsets. Standardized features and fixed ridge alpha 10. Reveal opinion only if predicted gain is strictly positive; no select threshold sweep. Equal task weight. The separate Houston replay fits its own calibration head with identical settings.',
          ablations=['never reveal (strong current baseline)','always reveal on eligible tasks','intercept by task only','margin without reference support','same features trained on paired accuracy difference','within-task permuted paired F1 targets, fixed seed'],
          eligibility='Archive uses original four joint-skilled tasks. Internal Houston must have both prior gates and fresh blind positive-calibration kappa + fixed-margin permutation p<.05. Other archive tasks always ordinary LLM. Analysis solely in prior calibration; all historical evaluation arms were previously generated except new matching direct-hint Houston pair. Do not select or modify from either evaluation.',
          primary='Full vs never reveal and task-intercept only on seven tasks, and repeat on internal-train Houston; test intact. Report macro-F1, kappa, BA, paired block intervals, exact McNemar; include strong original A0 retrieval LLM 61.65 and A0 58.91. No posthoc choosing ablations.',
          literature=['https://arxiv.org/abs/1706.03461','https://arxiv.org/abs/2502.11418'],
          runtime='Frozen three-seed average encoder used to construct the paired prompts. Deterministic ridge model. Not three generation repetitions.',
          live_sha=sha(__file__)))
    if region=='archive':
        js,manifest=archive_parts(part)
    else:
        js,manifest=internal_parts(part)
    key=region+'_'+part
    frozen(out/(key+'_inputs.json'),manifest)
    if region=='archive' and part=='select':
        lookup={(r['sample_id'],r['arm']):r['prompt_hash'] for r in jsonl(INPUT/'select_responses.jsonl')}
        assert all(lookup[j['sample_id'],j['arm']]==j['prompt_hash'] for pair_ in js for j in pair_)
        return
    rng=np.random.default_rng(SEED)
    jobs=[js[i][k] for i in rng.permutation(len(js)) for k in rng.permutation(2)]
    env={}
    load_env_file(ROOT/'.env',target=env)
    assert env['OPENAI_MODEL']==MODEL
    cli=OpenAICompatibleLLMClient(env['OPENAI_BASE_URL'],MODEL,api_key=env['OPENAI_API_KEY'],
           temperature=0,top_p=1,max_tokens=600,extra_payload={'thinking':{'type':'disabled'}},timeout=60)
    rows=generate(out,key,jobs,cli,workers)
    assert {r['returned_model'] for r in rows}=={read(out/'protocol.json')['returned_model']}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--region',choices=['archive','internal'],required=True)
    p.add_argument('--part',choices=['calibration','select'],default='calibration')
    args=p.parse_args()
    collect(args.out,args.region,args.part,args.workers)
