"""Pre-specified transfer of the frozen fifth-case rule with a same-label placebo."""
import argparse
import hashlib
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ablation_stats import ROOT, RUNS, SRC, SEEDS, choose_block, metrics, read, sha, skill, write
from a0_final_score import contrast, draws, weights
from a0_final_train import SOURCE, VARIANTS
from a0_llm_hint import MODEL, SEED, generate
from harness import hash_obj, jsonl, parse_prediction
from residual_case_reader import REPLAY
from single_case_reader import (DatasetBundle, OpenAICompatibleLLMClient, build_user_prompt,
                                load_env_file, system_prompt, unit)
from weather_summary_swap import frozen

OUT = RUNS / 'timecap_frozen_fifth_transfer_k5_pool32_cpuverify_seed2026'
CITIES = ('weather_hs', 'weather_sf')
PIN = 'deepseek-v4-1-flash-261017'
ARMS = ('base', 'semantic', 'random')


def load_bank(city):
    import torch
    sys.path[:0] = [str(SRC), str(SRC/'fnspid')]
    from fnspid.train_structured_only import MyStructuredModel, safe_stats
    torch.set_num_threads(1)
    folder = REPLAY / city
    with np.load(folder/'split.npz') as z:
        fit, cal, later, ids = (z[k] for k in ('fit','cal','later','ids'))
    with np.load(SOURCE/f'{city}.npz') as z:
        np.testing.assert_array_equal(ids, z['train_ids'])
        x = z['train_windows'].astype('float32')
        text = z['train_summary'].astype('float32')
        y = z['train_y']
    indices = [int(s.rsplit('_',1)[1]) for s in ids]
    n, length, channels = x.shape
    assert indices[fit[-1]]+length < indices[cal[0]] and indices[cal[-1]]+length < indices[later[0]]
    center, scale = safe_stats(x[fit].reshape(-1, channels))
    inputs = torch.tensor((x-center)/scale)
    summaries = torch.tensor(text)
    branches, fft, summary = VARIANTS['full']
    cfg = SimpleNamespace(d_model=64,n_heads=4,layers=1,dropout=.1,seq_len=length,evidence_mode='none',
          timeseries_tokenizer='patch',multi_timeseries_tokenizers=branches,frequency_mode=fft,
          fusion_mode='token_transformer',phase_period=5,event_mode='none',summary_text_mode=summary,
          summary_text_embedding_dim=text.shape[1])
    vectors, probabilities = [], []
    for seed in SEEDS:
        model = MyStructuredModel(cfg,1,channels,2)
        model.load_state_dict(torch.load(folder/f'full_seed{seed}.pt',map_location='cpu',weights_only=True))
        model.eval()
        v, p = [], []
        with torch.inference_mode():
            for ix in torch.arange(n).split(128):
                logits, features = model(inputs[ix], {}, {'summary_text_embedding': summaries[ix]},
                                          return_embedding=True, use_retrieval=False)
                p.append(logits.softmax(1).numpy())
                v.append(features.numpy())
        prob = np.concatenate(p)
        with np.load(folder/f'full_seed{seed}.npz') as z:
            for key, ix in [('cal',cal),('later',later)]:
                np.testing.assert_array_equal(z[key].argmax(1), prob[ix].argmax(1))
                np.testing.assert_allclose(z[key], prob[ix], atol=1e-3)
        probabilities.append(prob)
        vectors.append(unit(np.concatenate(v)))
    details = read(SOURCE/f'{city}_inputs.json')
    texts = {int(r['sample_id'].rsplit('_',1)[1]):r['summary'] for r in details['rows'] if r['split']=='train'}
    b = DatasetBundle(city,'weather',city.split('_')[1],indices,[],texts,np.empty((0,0)),fit,cal,
                      np.array([],int),tuple(details['class_names']),24)
    return b, ids, y, fit, cal, later, np.concatenate(vectors,axis=1)/np.sqrt(3), unit(text.astype(float)), np.mean(probabilities,axis=0)


def build(data, city, part):
    b, ids, y, fit, cal, later, vec, text, _ = data
    jobs = {}
    mapping = []
    for i in (cal if part=='cal' else later):
        rank = fit[np.argsort(-(vec[fit]@vec[i]),kind='stable')[:32]]
        orig = rank[:5]
        pool = rank[5:][y[rank[5:]]==y[orig[4]]]
        choices = {'base':orig[4]}
        if part!='cal':
            sid = str(ids[i])
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f'{SEED}/{sid}'.encode()).digest()[:8],'big'))
            choices.update(semantic=pool[np.argmax(text[pool]@text[i])] if len(pool) else orig[4],
                           random=rng.choice(pool) if len(pool) else orig[4])
        row = {'id':str(ids[i]), 'position':int(i),'dataset':city}
        base_text = None
        for arm, j in choices.items():
            assert y[j]==y[orig[4]]
            ref = [*orig[:4],j]
            demos = [dict(rank=t+1,sample_index=b.indices[k],label_id=int(y[k])) for t,k in enumerate(ref)]
            msg = [dict(role='system',content=system_prompt(b)),dict(role='user',content=build_user_prompt(b,i,demos))]
            if arm=='base':
                base_text = msg[1]['content']
            else:
                old = 'Summary #5: '+b.summaries[b.indices[orig[4]]]
                new = 'Summary #5: '+b.summaries[b.indices[j]]
                assert base_text.count(old)==1 and base_text.replace(old,new,1)==msg[1]['content']
            h = hash_obj(msg)
            row[arm]=h
            row[arm+'_fifth']=str(ids[j])
            if h not in jobs:
                jobs[h]=dict(arm=arm,dataset=city,sample_id=str(ids[i]),position=int(i),subset=part,
                         class_names=list(b.class_names),refs=ids[ref].tolist(),prompt_hash=h,messages=msg)
            else:
                assert jobs[h]['sample_id']==ids[i]
        mapping.append(row)
    return list(jobs.values()), mapping


def execute(out, name, jobs, client, workers):
    order = np.random.default_rng(SEED).permutation(len(jobs))
    replies = generate(out,name,[jobs[i] for i in order],client,workers)
    assert len(replies)==len(jobs) and {r['returned_model'] for r in replies}=={PIN}
    for r in replies:
        assert parse_prediction(r['raw'],r['class_names'])==r['prediction']
    return {r['prompt_hash']:r['prediction'] for r in replies}


def main(out, workers):
    start = time.monotonic()
    out.mkdir(exist_ok=True)
    frozen(out/'protocol.json',dict(cities=list(CITIES),verification='Archived GPU vs CPU softmax absolute tolerance .001 and identical predicted labels for each encoder seed; first attempt differed by .000151 before any LLM call.',primary='Frozen semantic replacement minus original five. Directional replication requires positive point estimate. For evidence of improvement require positive lower 95% bound on eligible-city equal mean, also report each city.',
        secondary='Compare semantic to uniformly random same-label replacement from same ranks; identical prompts share the same reply. Seed keyed by sample ID.',
        skill='Use current calendar calibration to require both A0 and ordinary LLM positive kappa and fixed-margin permutation p<.05. Non-skilled cities are negative controls, never method-selection tasks.',
        sample='Two cities outside the earlier New York inner replay. Use original-train 60/20/20 chronological fit/cal/later; fixed 12 epoch inner three-seed A0; only archive training IDs. No official test. Previously used dates for other research.',
        confirm='Both new cities named before seeing these outputs. No threshold or component changes. Evaluation only on eligible cities; no task may substitute for an excluded city.',
        k=5,pool=32,seed=SEED,encoder_seeds=list(SEEDS),model=MODEL,pinned_model=PIN,
        temperature=0,top_p=1,max_tokens=600,bootstrap=5000,source_sha=sha(__file__)))
    settings={}
    load_env_file(ROOT/'.env',target=settings)
    assert settings['OPENAI_MODEL']==MODEL
    cli=OpenAICompatibleLLMClient(settings['OPENAI_BASE_URL'],MODEL,api_key=settings['OPENAI_API_KEY'],
                temperature=0,top_p=1,max_tokens=600,extra_payload={'thinking':{'type':'disabled'}},timeout=50)
    banks={ds:load_bank(ds) for ds in CITIES}
    skills={}
    blocks={}
    for ds,data in banks.items():
        _,ids,y,_,cal,_,_,_,p=data
        jobs,m=build(data,ds,'cal')
        replies=execute(out,ds+'_cal',jobs,cli,workers)
        b=np.array([replies[r['base']] for r in m])
        preds={'a0':p[cal].argmax(1),'base':b}
        skills[ds]={k:skill(y[cal],v,2,SEED) for k,v in preds.items()}
        blocks[ds]=max(choose_block(y[cal],v) for v in preds.values())
        print(ds,'skill',[(k,v['kappa'],v['balanced_accuracy'],v['kappa_permutation_p']) for k,v in skills[ds].items()],flush=True)
    valid=[ds for ds,ss in skills.items() if all(v['kappa']>0 and v['kappa_permutation_p']<.05 for v in ss.values())]
    frozen(out/'locked.json',dict(skills=skills,eligible=valid,calibration_blocks=blocks,block=max((blocks[d] for d in valid),default=1)))
    if not valid:
        write(out/'evaluation.json',dict(eligible=[],reason='Neither city passed joint skill',test_used=False,seconds=time.monotonic()-start))
        return
    per_city={}
    daily=[]
    for ds in valid:
        data=banks[ds]
        _,ids,y,_,_,later,_,_,p=data
        jobs,m=build(data,ds,'later')
        frozen(out/(ds+'_manifest.json'),m)
        replies=execute(out,ds+'_later',jobs,cli,workers)
        columns={a:np.array([replies[r[a]] for r in m]) for a in ARMS}
        columns['a0']=p[later].argmax(1)
        yy=y[later]
        per_city[ds]={a:metrics(yy,v,2) for a,v in columns.items()}
        daily.append(pd.DataFrame(dict(id=ids[later],position=later,dataset=ds,y=yy,**columns)))
    df=pd.concat(daily,ignore_index=True)
    df.to_csv(out/'predictions.csv',index=False)
    block=max(blocks[d] for d in valid)
    w=weights(len(daily[0]),block,np.random.default_rng(SEED),5000)
    boot={}
    for ds,g in df.groupby('dataset'):
        np.testing.assert_array_equal(g.position,daily[0].position)
        for arm in [*ARMS,'a0']:
            boot[ds,arm]=draws(g.y.to_numpy(),g[arm].to_numpy(),2,w)
    paired={}
    for scope,cities in {**{d:[d] for d in valid},'eligible_mean':valid}.items():
        g=df[df.dataset.isin(cities)]
        for other in ('base','random','a0'):
            v={k:np.mean([boot[d,'semantic'][k]-boot[d,other][k] for d in cities],axis=0) for k in boot[cities[0],other]}
            ok=g.semantic==g.y;ref=g[other]==g.y
            paired[scope+'/'+other]=contrast(v,int((ok&~ref).sum()),int((ref&~ok).sum()))
    write(out/'evaluation.json',dict(metrics=per_city,paired=paired,eligible=valid,
                seconds=time.monotonic()-start,test_used=False))
    print(paired['eligible_mean/base'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    main(args.out,args.workers)
