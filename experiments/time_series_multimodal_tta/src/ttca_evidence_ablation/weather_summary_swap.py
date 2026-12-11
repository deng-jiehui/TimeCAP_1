"""Interleaved same-model classification with generated or deterministic query summaries."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from ablation_stats import ROOT, RUNS, SRC, SUMMARY_ROOT, read, sha, write
from a0_final_train import SOURCE
from a0_llm_hint import MODEL, SEED, generate
from harness import hash_obj, jsonl

PARENT = RUNS / 'timecap_weather_trajectory_k5_pool32_h6_seed2026'
DEFAULT = RUNS / 'timecap_weather_summary_swap_k5_h24-6_seed2026'
CITIES = ('weather_ny', 'weather_hs')
ARMS = ('original', 'fixed')


def render(w):
    if w.shape != (24, 5) or not np.isfinite(w).all():
        raise ValueError('expected 24 complete hourly observations of five variables')
    change = w[-1] - w[[0, -6]]
    change[:, 4] = (change[:, 4] + 180) % 360 - 180
    fields = [('Relative humidity', '%', 'pp'), ('Pressure', 'hPa', 'hPa'),
              ('Temperature', 'K', 'K'), ('Wind speed', 'm/s', 'm/s'), ('Wind direction', 'deg', 'deg')]
    items = [f'{var}: {w[-1,i]:.1f} {unit} ({change[0,i]:+.1f}, {change[1,i]:+.1f} {delta_unit})'
             for i,(var,unit,delta_unit) in enumerate(fields)]
    return 'Latest readings (net changes over the full 24 readings and last 6 readings, respectively). ' + '; '.join(items) + '.'


def frozen(path, obj):
    if path.exists():
        # Compare the JSON representation, which persists tuples as arrays.
        assert read(path) == json.loads(json.dumps(obj, allow_nan=False)), path
    else:
        write(path, obj)


def prepare(out):
    sys.path.insert(0, str(SRC))
    from generate_timecap_deepseek_summaries import SOURCES, digest, load_pickle, weather_messages, PROMPT_VERSION
    lock = read(PARENT/'lock.json')
    assert set(lock['eligible_cities']) == set(CITIES)
    requests = {r['sample_id']:r for r in jsonl(SOURCE/'b_baseline_responses_requests.jsonl')
                if r['dataset'] in CITIES and r['subset']=='select'}
    cached = {r['sample_id']:r for r in jsonl(PARENT/'select_responses.jsonl')
              if r['dataset'] in CITIES and r['arm']=='ordinary'}
    pairs = []; manifest = []
    for ds in CITIES:
        short = ds.split('_')[1]
        raw = load_pickle(ROOT/'dataset'/'weather'/SOURCES[ds].data_file)
        with np.load(SOURCE/f'{ds}.npz') as z:
            ids=z['val_ids']; windows=z['val_windows']; indices=z['select']; train=set(z['train_ids'])
        for i in indices:
            sid=str(ids[i]); r=requests[sid]; prev=cached[sid]; num=int(sid.rsplit('_',1)[1])
            meta=read(SUMMARY_ROOT/'responses'/ds/(f'{short}_{num}.json'))
            window=np.asarray(raw[num:num+24],dtype=float)
            np.testing.assert_allclose(window,windows[i],rtol=0,atol=2e-5)
            assert (meta['window_start'],meta['window_end_exclusive'])==(num,num+24)
            assert digest(dict(prompt_version=PROMPT_VERSION,messages=weather_messages(window,short)))==meta['prompt_hash']
            assert r['prompt_hash']==hash_obj(r['messages'])==prev['prompt_hash']
            assert r['reference_ids']==prev['refs'] and len(set(prev['refs']))==5 and set(prev['refs'])<=train
            assert r['position']==prev['position']==i and prev['returned_model']==lock['version']
            msg=r['messages']; text=msg[-1]['content']; prefix,marker,tail=text.rpartition('The weather of the last 24 hours is summarized as follows:')
            before,body,after=tail.partition(meta['summary'])
            assert marker and before.strip()=='Summary:' and body and after.strip().startswith('Outcome:')
            replacement=render(window)
            alt=[msg[0],dict(role='user',content=prefix+marker+before+replacement+after)]
            group=[]
            for arm,m in zip(ARMS,[msg,alt]):
                group.append(dict(dataset=ds,sample_id=sid,arm=arm,subset='select',position=int(i),refs=prev['refs'],
                                  class_names=r['class_names'],messages=m,prompt_hash=hash_obj(m)))
            pairs.append(group)
            manifest.append(dict(id=sid,refs=prev['refs'],original_hash=group[0]['prompt_hash'],fixed_hash=group[1]['prompt_hash'],
                    generated=body,fixed=replacement,summary_usage=meta['usage'],summary_seconds=meta['elapsed_seconds']))
    assert len(pairs)==len(requests)==len(cached)==376
    protocol=dict(model=MODEL,returned_model=lock['version'],temperature=0,top_p=1,seed=SEED,max_tokens=600,thinking='disabled',
        scope='Historical development only; fresh paired and interleaved LLM calls on 188 common dates for NY and Houston. Other 5 tasks retain archived ordinary LLM output in both policies.',
        contrast='Original query five-sentence summary vs fixed five-field latest reading, first-to-last and sixth-last-to-last deltas; signed shortest angle for wind. Same windows, demos, order, instructions and class parser.',
        main='Equal NY/Houston Macro-F1 difference fixed minus original; noninferiority reference -0.02 absolute from lower two-sided 95% bound. If interval crosses -0.02 unresolved. Accuracy, kappa, BA, corrections, exact McNemar, phase errors secondary.',
        bootstrap=dict(reps=5000,days=max(lock['blocks'][d] for d in CITIES),seed=SEED,synchronized=True),
        cost='Cold query token accounting: original measured archived generating plus fresh predictor, fixed fresh predictor. Warm classifier and cache hits separately. Retrieval IDs fixed; any retrieval cost/reliance on generated query summary excluded. Wall time estimates from different observation times.',
        skills={d:lock['skills'][d] for d in CITIES},script_sha=sha(__file__),parent_lock_sha=sha(PARENT/'lock.json'),
        requests_sha=sha(SOURCE/'b_baseline_responses_requests.jsonl'),manifest_hash=hash_obj(manifest))
    frozen(out/'protocol.json',protocol); frozen(out/'queries.json',manifest)
    rng=np.random.default_rng(SEED)
    return [pairs[i][j] for i in rng.permutation(len(pairs)) for j in rng.permutation(2)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT);p.add_argument('--workers',type=int,default=10)
    args=p.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=True)
    jobs=prepare(out)
    if (out/'generation.json').exists():
        assert read(out/'generation.json')['sha']==sha(out/'select_responses.jsonl')
        return
    from llm_evidence_client import load_env_file,OpenAICompatibleLLMClient
    settings={};load_env_file(ROOT/'.env',target=settings); assert settings['OPENAI_MODEL']==MODEL
    client=OpenAICompatibleLLMClient(settings['OPENAI_BASE_URL'],MODEL,api_key=settings['OPENAI_API_KEY'],
            temperature=0,top_p=1,max_tokens=600,timeout=60,extra_payload={'thinking':{'type':'disabled'}})
    start=time.monotonic(); rows=generate(out,'select',jobs,client,args.workers)
    assert {r['returned_model'] for r in rows}=={read(out/'protocol.json')['returned_model']}
    write(out/'generation.json',dict(n=len(rows),seconds=time.monotonic()-start,sha=sha(out/'select_responses.jsonl')))
    print('complete',len(rows),flush=True)

if __name__=='__main__':main()
