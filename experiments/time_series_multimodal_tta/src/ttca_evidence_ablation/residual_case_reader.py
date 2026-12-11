"""Replay honest historical encoder errors as examples for an LLM correction decision."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ablation_stats import ROOT, RUNS, SRC, SEEDS, choose_block, metrics, read, sha, skill, write
from a0_final_score import contrast, draws, weights
from a0_final_train import SOURCE
from a0_llm_hint import MODEL, SEED, generate
from harness import hash_obj
from weather_summary_swap import frozen

sys.path.insert(0, str(SRC))
from llm_evidence_client import OpenAICompatibleLLMClient, load_env_file
from run_timecap_faithful_incontext import DatasetBundle, build_user_prompt, system_prompt

REPLAY = RUNS / 'timecap_disagreement_lr-3e4_bs-32_ep-12_C-1_seed2026'
OUT = RUNS / 'timecap_residual_cases_hs_k5_bank113_seed2026'
TASK = 'weather_hs'


def data():
    folder = REPLAY / TASK
    with np.load(folder/'split.npz') as z:
        cal, later, ids = z['cal'], z['later'], z['ids']
        fit = z['fit']
    forecasts = {}
    for seg, rows in [('cal', cal), ('later', later)]:
        p = np.mean([np.load(folder / f'full_seed{i}.npz')[seg] for i in SEEDS], axis=0)
        forecasts.update(zip(rows, p))
    with np.load(SOURCE / f'{TASK}.npz') as z:
        np.testing.assert_array_equal(ids, z['train_ids'])
        y, emb = z['train_y'], z['train_summary'].astype(float)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    mid = len(cal)//2
    bank = cal[:mid]
    check = cal[mid+1:]
    assert fit[-1] + 1 < bank[0] and bank[-1] + 1 < check[0] and check[-1] + 1 < later[0]
    records = read(SOURCE / f'{TASK}_inputs.json')
    summaries = {r['sample_id']: r['summary'] for r in records['rows'] if r['split']=='train'}
    indices = [int(s.rsplit('_', 1)[1]) for s in ids]
    bundle = DatasetBundle(TASK,'weather','hs',indices,[],dict(zip(indices,[summaries[s] for s in ids])),
             emb,bank,check,np.array([],int),tuple(records['class_names']),24)
    return bundle, ids, y, forecasts, bank, check, later


def make_jobs(bundle, ids, y, forecasts, bank, rows, arms, subset):
    jobs = []
    names = bundle.class_names
    for i in rows:
        scores = bundle.embeddings[bank] @ bundle.embeddings[i]
        ref = bank[np.argsort(-scores,kind='stable')[:5]]
        demos = [dict(rank=j+1,sample_index=bundle.indices[k],label_id=int(y[k])) for j,k in enumerate(ref)]
        ordinary = build_user_prompt(bundle, i, demos)
        qpred = int(forecasts[i].argmax())
        history = []
        for j,k in enumerate(ref):
            pred = int(forecasts[k].argmax())
            history.append(f"Example {j+1}: prior forecast {names[pred]} "
                           f"(rain probability {forecasts[k][1]:.3f}); observed {names[y[k]]}; "
                           f"correct action {'retain' if pred==y[k] else 'reverse'}.")
        query = f"Prior forecast for this query: {names[qpred]} (rain probability {forecasts[i][1]:.3f})."
        context = ordinary.rsplit('\n\n',1)[0] + '\n\n' + '\n'.join(history) + '\n' + query
        for arm in arms:
            final = ordinary
            options = list(names)
            if arm == 'outcome':
                final = context + "\nUse the historical forecasts and outcomes. Return the final outcome, exactly 'rain' or 'not rain'."
            if arm == 'correction':
                final = context + ("\nUse the historical forecasts and outcomes. Return the action for this prior forecast, "
                                   "exactly 'retain' (keep its label) or 'reverse' (use its opposite).")
                options = ['retain','reverse']
            messages = [dict(role='system',content=system_prompt(bundle)),dict(role='user',content=final)]
            jobs.append(dict(dataset=TASK,sample_id=str(ids[i]),subset=subset,position=int(i),refs=ids[ref].tolist(),
                    a0=qpred,arm=arm,class_names=options,prompt_hash=hash_obj(messages),messages=messages))
    order = np.random.default_rng(SEED).permutation(len(jobs))
    return [jobs[i] for i in order]


def main(out, workers):
    start = time.monotonic()
    out.mkdir(exist_ok=True)
    bundle, ids, y, forecasts, bank, cal, later = data()
    frozen(out/'protocol.json',dict(dataset=TASK,scope='Original training period only. Only eligible intersection with historical joint skill and internally refit encoder skill. Five other controls and mortality not used to screen architectures.',
            split='Full A0 trained on original-train prefix. First 113 forward calibration forecasts form retrieval memory. One-day gap to 112 baseline calibration cases. Later 202 days scored only following joint calibration skill. All encoder case predictions are out-of-fit.',
            seed=SEED,encoder_seeds=list(SEEDS),retrieval='Qwen3 summary cosine in fixed honest memory, nearest 5; same ordered references per arm',
            model=MODEL,returned_model='deepseek-v4-1-flash-261017',temperature=0,top_p=1,max_tokens=600,
            arms=['ordinary P4','same historical error context, answer outcome','same historical error context, answer retain/reverse'],
            primary='Correction vs outcome with historical forecasts visible; paired 95% block interval >0 for positive mechanism evidence; also compare with A0 and unaided P4. No post-selection or evaluation sweep.',
            literature='https://proceedings.mlr.press/v235/zhang24at.html',bank_ids=ids[bank].tolist(),
            cal_ids=ids[cal].tolist(),later_ids=ids[later].tolist(),script_sha=sha(__file__)))
    settings = {}
    load_env_file(ROOT/'.env',target=settings)
    assert settings['OPENAI_MODEL'] == MODEL
    client = OpenAICompatibleLLMClient(settings['OPENAI_BASE_URL'], MODEL, api_key=settings['OPENAI_API_KEY'],
                 temperature=0,top_p=1,max_tokens=600,extra_payload={'thinking':{'type':'disabled'}},timeout=45)
    args = (bundle,ids,y,forecasts,bank)
    a0_cal = np.array([forecasts[i].argmax() for i in cal])
    base = skill(y[cal],a0_cal,2,SEED)
    print('Calibration A0:',base['kappa'],base['balanced_accuracy'],base['kappa_permutation_p'],flush=True)
    rows = generate(out,'cal',make_jobs(*args,cal,['ordinary'],'cal'),client,workers)
    assert {r['returned_model'] for r in rows} == {'deepseek-v4-1-flash-261017'}
    by_pos = {r['position']:r['prediction'] for r in rows}
    base_llm = np.array([by_pos[i] for i in cal])
    llm = skill(y[cal],base_llm,2,SEED)
    block = max(choose_block(y[cal],base_llm),choose_block(y[cal],a0_cal))
    passed = all(x['kappa'] > 0 and x['kappa_permutation_p'] < .05 for x in (base,llm))
    frozen(out/'skill_lock.json',dict(a0=base,llm=llm,passed=passed,block=block))
    print('Calibration LLM:',llm['kappa'],llm['balanced_accuracy'],llm['kappa_permutation_p'],passed,flush=True)
    if not passed:
        return
    replies = generate(out,'later',make_jobs(*args,later,['ordinary','outcome','correction'],'later'),client,workers)
    assert {r['returned_model'] for r in replies} == {'deepseek-v4-1-flash-261017'}
    frame = pd.DataFrame(dict(id=ids[later],y=y[later],a0=[forecasts[i].argmax() for i in later]))
    for arm in ('ordinary','outcome','correction'):
        group = {r['sample_id']:r for r in replies if r['arm']==arm}
        ordered = [group[s] for s in frame.id]
        frame[arm] = [r['prediction'] ^ (r['a0'] if arm=='correction' else 0) for r in ordered]
    frame.to_csv(out/'predictions.csv',index=False)
    w = weights(len(later),block,np.random.default_rng(SEED),5000)
    labels = frame.y.to_numpy()
    boot = {k:draws(labels,frame[k].to_numpy(),2,w) for k in frame.columns[2:]}
    contrasts = {}
    for k in ('ordinary','outcome','a0'):
        a,b = frame.correction==frame.y,frame[k]==frame.y
        contrasts[k] = contrast({m:boot['correction'][m]-boot[k][m] for m in boot[k]},int((a&~b).sum()),int((~a&b).sum()))
    write(out/'evaluation.json',dict(seconds=time.monotonic()-start,contrasts=contrasts,
            metrics={k:metrics(labels,frame[k].to_numpy(),2) for k in boot},test_used=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,default=3)
    opt = parser.parse_args()
    main(opt.out,opt.workers)
