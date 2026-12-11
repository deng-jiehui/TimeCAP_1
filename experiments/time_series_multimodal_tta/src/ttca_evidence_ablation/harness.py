"""Matched TimeCAP baseline and evidence/no-evidence critic ablation, two API workers."""
import argparse
import hashlib
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from ablation_stats import *


def jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def hash_obj(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()


def baseline_jobs(out):
    from run_timecap_faithful_incontext import DatasetBundle,build_user_prompt,system_prompt
    original=read(MANIFEST);jobs=[]
    for ds in DATASETS:
        inputs=read(out/f'{ds}_inputs.json');by_id={r['sample_id']:r for r in inputs['rows']}
        z=np.load(out/f'{ds}.npz');domain,target=ds.split('_',1)
        meta_rows=sorted([r for r in original['samples'] if r['dataset']==ds],key=lambda r:(r['order_value'],r['sample_id']))
        ids=[r['sample_id'] for r in meta_rows];positions={v:i for i,v in enumerate(ids)}
        path=ROOT/'encoder/embeddings'/f'{ds}.pkl'
        with path.open('rb') as f:emb=pickle.load(f).detach().cpu().numpy()
        assert len(emb)==len(ids)
        emb=emb/np.maximum(np.linalg.norm(emb,axis=1,keepdims=True),1e-8)
        train=z['train_ids'].tolist();train_pos=np.array([positions[x] for x in train])
        # No test summaries or labels loaded. P4 prompt builder only needs accessed summaries.
        summaries={int(k.split('_')[-1]):r['summary'] for k,r in by_id.items()}
        bundle=DatasetBundle(ds,domain,target,[int(x.split('_')[-1]) for x in ids],[],summaries,
            emb,train_pos,np.array([positions[x] for x in z['val_ids']]),np.array([],dtype=int),
            tuple(inputs['class_names']),24 if domain=='weather' else 20)
        for subset in ('calibration','select'):
            for pos in z[subset]:
                sid=str(z['val_ids'][pos]);global_pos=positions[sid]
                sim=emb[global_pos]@emb[train_pos].T
                order=np.argsort(-sim,kind='stable')[:5]
                retrieved=[dict(rank=i+1,sample_index=int(train[j].split('_')[-1]),summary=by_id[train[j]]['summary'],
                    label_id=by_id[train[j]]['train_label']) for i,j in enumerate(order)]
                messages=[dict(role='system',content=system_prompt(bundle)),
                          dict(role='user',content=build_user_prompt(bundle,global_pos,retrieved))]
                jobs.append(dict(arm='TimeCAP',dataset=ds,sample_id=sid,position=int(pos),subset=subset,
                    messages=messages,class_names=inputs['class_names'],reference_ids=[train[j] for j in order]))
    return jobs


def parse_prediction(content,names):
    text=content.strip().lower().strip('` .\n')
    if text in names:return names.index(text)
    try:
        obj=json.loads(content.strip().removeprefix('```json').removesuffix('```'))
        label=str(obj['final_label']).lower().strip()
        return names.index(label)
    except (ValueError,KeyError,TypeError):raise ValueError('invalid label response')


def execute(jobs,path,client,seed):
    records=jsonl(path);completed={x['key']:x for x in records if x.get('prediction') is not None}
    requests_path=path.with_name(path.stem+'_requests.jsonl')
    pending=[]
    for job in jobs:
        job['prompt_hash']=hash_obj(job['messages'])
        job['key']=hash_obj(dict(arm=job['arm'],dataset=job['dataset'],id=job['sample_id'],prompt=job['prompt_hash'],
            model=client.model,temperature=client.temperature,top_p=client.top_p,max_tokens=client.max_tokens,seed=seed))
        if job['key'] not in completed:pending.append(job)
    with requests_path.open('a') as f:
        for job in pending:f.write(json.dumps(job,ensure_ascii=False)+'\n')
    def call(job):
        begin=time.time();error=None
        for attempt in range(3):
            try:
                response=client.chat(job['messages'],seed=seed)
                content=response['choices'][0]['message']['content']
                pred=parse_prediction(content,job['class_names'])
                return {k:v for k,v in job.items() if k!='messages'}|dict(prediction=pred,response=content,
                    returned_model=response.get('model'),usage=response.get('usage',{}),runtime_seconds=time.time()-begin,
                    requested_model=client.model,temperature=client.temperature,top_p=client.top_p,
                    max_tokens=client.max_tokens,seed=seed,attempts=attempt+1)
            except Exception as exc:
                error=type(exc).__name__+': '+str(exc)[:160]
                if attempt<2:time.sleep(2)
        return {k:v for k,v in job.items() if k!='messages'}|dict(prediction=None,error=error,runtime_seconds=time.time()-begin)
    with ThreadPoolExecutor(max_workers=2) as pool,path.open('a',buffering=1) as f:
        futures=[pool.submit(call,j) for j in pending]
        for i,future in enumerate(as_completed(futures),1):
            row=future.result();f.write(json.dumps(row,ensure_ascii=False)+'\n')
            if row.get('prediction') is not None:completed[row['key']]=row
            if i%50==0 or i==len(pending):print(path.name,i,'/',len(pending),'complete',flush=True)
    result=[]
    for job in jobs:
        if job['key'] not in completed:raise RuntimeError('Unresolved API errors; rerun generation to resume, never evaluate partial data.')
        result.append(completed[job['key']])
    return result


def baseline_skill(out,rows):
    a_locked=read(out/'a_locked.json');skills={};eligible=[];all_rows={}
    for i,ds in enumerate(DATASETS):
        z=np.load(out/f'{ds}.npz');cal=z['calibration']
        lookup={r['position']:r['prediction'] for r in rows if r['dataset']==ds and r['subset']=='calibration'}
        y=z['val_y'][cal];pred=np.array([lookup[int(j)] for j in cal]);classes=z['base'].shape[-1]
        sk=skill(y,pred,classes,2026+i);skills[ds]=sk
        if ds in a_locked['eligible'] and sk['kappa']>0 and sk['kappa_permutation_p']<.05:eligible.append(ds)
    result=dict(by_dataset=skills,eligible=eligible,negative_controls=[d for d in DATASETS if d not in eligible],
        selection_rule='positive kappa and one-sided permutation p<0.05 for encoder and TimeCAP; finance excluded')
    write(out/'b_baseline_skill.json',result)
    return eligible


def critic_jobs(out,baseline,subset):
    sys.path.insert(0,str(SRC/'fnspid'))
    from run_ttca_encoder_critic_harness import multiscale_signals
    inputs={d:read(out/f'{d}_inputs.json') for d in DATASETS}
    arrays={d:dict(np.load(out/f'{d}.npz')) for d in DATASETS}
    predictions={d:dict(np.load(out/f'{d}_a_predictions.npz')) for d in DATASETS}
    jobs=[]
    for row in baseline:
        if row['subset']!=subset:continue
        ds=row['dataset'];i=row['position'];names=inputs[ds]['class_names']
        probs=predictions[ds]['A4'][:,i].mean(0);enc=int(probs.argmax())
        if enc==row['prediction']:continue
        rr=next(r for r in inputs[ds]['rows'] if r['sample_id']==row['sample_id'])
        packet=dict(encoder_label=names[enc],encoder_probabilities=dict(zip(names,map(float,probs))))
        ext=dict(multiscale_trends=multiscale_signals(arrays[ds]['val_windows'][i],inputs[ds]['feature_names']),
            branch_probabilities={k:dict(zip(names,map(float,predictions[ds][k][i]))) for k in ('domain','memory')},
            neural_base=dict(zip(names,map(float,arrays[ds]['base'][:,i].mean(0)))),
            seed_votes=[names[int(p.argmax())] for p in predictions[ds]['A4'][:,i]],
            margin=float(np.sort(probs)[-1]-np.sort(probs)[-2]),
            entropy=float(-(probs*np.log(np.maximum(probs,1e-8))).sum()/np.log(len(names))))
        for arm in ('B2','B3'):
            content=dict(dataset=ds,current_summary=rr['summary'],first_prediction=names[row['prediction']],
                allowed_labels=names,encoder_evidence=packet if arm=='B2' else packet|ext,
                instruction='Review the first prediction using the supplied evidence. Keep it when evidence is weak or contradictory. '
                'Otherwise revise to an allowed label. Output JSON with final_label only.')
            # Identical baseline prompt/history and decoding; only evidence packet differs.
            baseline_request=next(j for j in BASE_JOBS if j['dataset']==ds and j['sample_id']==row['sample_id'])
            messages=baseline_request['messages']+[dict(role='assistant',content=names[row['prediction']]),
                                                  dict(role='user',content=json.dumps(content,ensure_ascii=False))]
            jobs.append(dict(arm=arm,dataset=ds,sample_id=row['sample_id'],position=i,subset=subset,
                messages=messages,class_names=names,encoder_prediction=enc,first_prediction=row['prediction']))
    return jobs


def lock_static(out,baseline,eligible):
    path=out/'b_locked.json'
    if path.exists():return read(path)
    if not eligible:
        selected=0.;grid=[];note='No skilled datasets; no parameter search, predeclared threshold=0 negative-control only.'
    else:
        grid=[]
        for threshold in (0.,.4,.5,.6,.7,.8,.9,1.01):
            scores=[]
            for ds in eligible:
                z=np.load(out/f'{ds}.npz');p=np.load(out/f'{ds}_a_predictions.npz')['A4'].mean(0);ix=z['calibration']
                lookup={r['position']:r['prediction'] for r in baseline if r['dataset']==ds and r['subset']=='calibration'}
                pred=np.array([lookup[int(i)] for i in ix]);mask=p[ix].max(-1)>=threshold;pred[mask]=p[ix][mask].argmax(-1)
                scores.append(metrics(z['val_y'][ix],pred,p.shape[-1])['macro_f1'])
            grid.append(dict(threshold=threshold,macro_f1=float(np.mean(scores))))
        selected=max(grid,key=lambda x:x['macro_f1'])['threshold'];note='Calibration only'
    locked=dict(static_threshold=selected,grid=grid,eligible=eligible,policy_note=note,
        B2='accept critic label iff equals A4 ensemble; otherwise first prediction',
        B3='same acceptance as B2',B4='reuse B3 responses without encoder-confirmation constraint',
        prompt_and_protocol_sha=sha(out/'b_protocol.json'),a_policy_sha=sha(out/'a_locked.json'))
    write(path,locked);return locked


def finalize(out,baseline,critics,locked):
    for ds in DATASETS:
        z=np.load(out/f'{ds}.npz');p=np.load(out/f'{ds}_a_predictions.npz')['A4'].mean(0)
        b0=p.argmax(-1);first=np.full(len(p),-1,dtype=int)
        for r in baseline:
            if r['dataset']==ds:first[r['position']]=r['prediction']
        result=dict(B0=b0,TimeCAP=first,B1=first.copy(),B2=first.copy(),B3=first.copy(),B4=first.copy(),val_ids=z['val_ids'])
        active=first>=0;mask=(p.max(-1)>=locked['static_threshold'])&active;result['B1'][mask]=b0[mask]
        for r in critics:
            if r['dataset']!=ds:continue
            i=r['position'];arm=r['arm'];pred=r['prediction']
            if pred==b0[i]:result[arm][i]=pred
            if arm=='B3':result['B4'][i]=pred
        np.savez_compressed(out/f'{ds}_b_predictions.npz',**result)
    usage={};returned=set()
    for r in baseline+critics:
        returned.add(r['returned_model']);u=usage.setdefault(r['arm'],dict(calls=0,prompt_tokens=0,completion_tokens=0))
        u['calls']+=1
        for k in ('prompt_tokens','completion_tokens'):u[k]+=r.get('usage',{}).get(k,0)
    write(out/'b_generation_summary.json',dict(usage=usage,returned_models=sorted(returned),
        baseline_count=len(baseline),critic_count=len(critics),parse_errors=0,complete=True))


def main():
    global BASE_JOBS
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--stage',choices=['baseline','critic','all'],default='all')
    args=p.parse_args();out=args.output;sys.path[:0]=[str(SRC)]
    from llm_evidence_client import load_env_files,OpenAICompatibleLLMClient
    load_env_files([ROOT/'.env'])
    protocol=dict(model='deepseek-v4-flash',temperature=0.,top_p=1.,seed=2026,max_tokens=600,thinking='disabled',
        summary='frozen DeepSeek summaries shared with canonical encoder',
        first_round='released TimeCAP vectors, train-only nearest top5, original P4 prompt',
        comparison='matched new validation run, not E021 historical GPT-summary test scores',workers=2,
        B_encoder='A4 fixed before A select evaluation',B3_minus_B2='evidence contents only',
        B4_minus_B3='postprocessing only; reuse identical generated responses')
    if (out/'b_protocol.json').exists():assert read(out/'b_protocol.json')==protocol
    else:write(out/'b_protocol.json',protocol)
    client=OpenAICompatibleLLMClient(os.environ['OPENAI_BASE_URL'],protocol['model'],temperature=0.,top_p=1.,
        max_tokens=600,timeout=90.,extra_payload={'thinking':{'type':'disabled'}})
    BASE_JOBS=baseline_jobs(out)
    if args.stage in ('baseline','all'):
        baseline=execute(BASE_JOBS,out/'b_baseline_responses.jsonl',client,2026)
    else:
        baseline=jsonl(out/'b_baseline_responses.jsonl')
        assert len(baseline)==len(BASE_JOBS) and all(r.get('prediction') is not None for r in baseline)
    eligible=baseline_skill(out,baseline)
    print('Base skill completed. Eligible:',eligible,flush=True)
    if args.stage=='baseline':return
    locked=lock_static(out,baseline,eligible)
    jobs=critic_jobs(out,baseline,'calibration')+critic_jobs(out,baseline,'select')
    critics=execute(jobs,out/'b_critic_responses.jsonl',client,2026)
    finalize(out,baseline,critics,locked)
    print('B generation complete',flush=True)


if __name__=='__main__':main()
