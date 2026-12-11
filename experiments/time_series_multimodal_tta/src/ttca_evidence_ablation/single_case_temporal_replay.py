"""Independent date replay of the one-case supervision design in New York's original train period."""
import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import Ridge

from ablation_stats import ROOT,RUNS,SRC,SEEDS,metrics,skill,choose_block,read,sha,write
from a0_final_score import draws,weights,contrast
from a0_final_train import SOURCE,VARIANTS
from a0_llm_hint import MODEL,SEED,generate
from harness import hash_obj
from prompt_utility_fit import utility
from residual_case_reader import REPLAY
from single_case_reader import FEATURES,unit,DatasetBundle,build_user_prompt,system_prompt,OpenAICompatibleLLMClient,load_env_file
from weather_summary_swap import frozen

OUT=RUNS/'timecap_reader_case5_ny_inner_ep12_ridge10_seed2026'
DS='weather_ny'


def inputs():
    import torch
    sys.path[:0]=[str(SRC),str(SRC/'fnspid')]
    from fnspid.train_structured_only import MyStructuredModel,safe_stats
    torch.set_num_threads(1)
    folder=REPLAY/DS
    with np.load(folder/'split.npz') as z:
        fit,cal,later,ids=(z[k] for k in ('fit','cal','later','ids'))
    with np.load(SOURCE/f'{DS}.npz') as z:
        x=z['train_windows'].astype('float32')
        text=z['train_summary'].astype('float32')
        y=z['train_y']
        np.testing.assert_array_equal(ids,z['train_ids'])
    n,length,channels=x.shape
    center,scale=safe_stats(x[fit].reshape(-1,channels))
    tensor=torch.tensor((x-center)/scale)
    embedding=torch.tensor(text)
    branches,fft,summary=VARIANTS['full']
    cfg=SimpleNamespace(d_model=64,n_heads=4,layers=1,dropout=.1,seq_len=length,evidence_mode='none',
            timeseries_tokenizer='patch',multi_timeseries_tokenizers=branches,frequency_mode=fft,
            fusion_mode='token_transformer',phase_period=5,event_mode='none',summary_text_mode=summary,
            summary_text_embedding_dim=text.shape[-1])
    vecs=[]
    probs=[]
    for seed in SEEDS:
        model=MyStructuredModel(cfg,1,channels,2)
        model.load_state_dict(torch.load(folder/f'full_seed{seed}.pt',map_location='cpu',weights_only=True))
        model.eval()
        v=[]
        p=[]
        with torch.inference_mode():
            for ix in torch.arange(n).split(128):
                logits,vec=model(tensor[ix],{},dict(summary_text_embedding=embedding[ix]),return_embedding=True,use_retrieval=False)
                v.append(vec.numpy())
                p.append(logits.softmax(1).numpy())
        p=np.concatenate(p)
        with np.load(folder/f'full_seed{seed}.npz') as z:
            for key,ix in [('cal',cal),('later',later)]:
                np.testing.assert_allclose(p[ix],z[key],atol=1e-4)
        vecs.append(unit(np.concatenate(v)))
        probs.append(p)
    vec=np.concatenate(vecs,axis=1)/np.sqrt(3)
    assert fit[-1]+1<cal[0] and cal[-1]+1<later[0]
    details=read(SOURCE/f'{DS}_inputs.json')
    index=[int(s.rsplit('_',1)[1]) for s in ids]
    summaries={int(r['sample_id'].rsplit('_',1)[1]):r['summary'] for r in details['rows'] if r['split']=='train'}
    bundle=DatasetBundle(DS,'weather','ny',index,[],summaries,np.empty((0,0)),fit,cal,np.array([],int),tuple(details['class_names']),24)
    return fit,cal,later,ids,y,unit(text.astype(float)),vec,np.mean(probs,axis=0),bundle


def prepare(inp,rows,part):
    bank,_,_,ids,y,text,vec,probs,b=inp
    jobs={}
    records=[]
    for i in rows:
        ranked=bank[np.argsort(-(vec[bank]@vec[i]),kind='stable')[:32]]
        original=ranked[:5]
        candidates=ranked[5:][y[ranked[5:]]==y[original[4]]]
        other=original.copy()
        available=False
        if len(candidates):
            other[4]=candidates[np.argmax(text[candidates]@text[i])]
            available=b.summaries[b.indices[other[4]]]!=b.summaries[b.indices[original[4]]]
        def features(j):
            s=3*(vec[i].reshape(3,-1)*vec[j].reshape(3,-1)).sum(1)
            return np.array([vec[j]@vec[i],text[j]@text[i],s.std(),np.max(vec[original[:4]]@vec[j])])
        case=dict(id=str(ids[i]),position=int(i),available=available,delta=(features(other[4])-features(original[4])).tolist())
        records.append(case)
        for arm,refs in [('base',original),('replacement',other)]:
            if arm=='replacement' and not available:
                continue
            demos=[dict(rank=t+1,sample_index=b.indices[j],label_id=int(y[j])) for t,j in enumerate(refs)]
            msg=[dict(role='system',content=system_prompt(b)),dict(role='user',content=build_user_prompt(b,i,demos))]
            jobs[i,arm]=dict(arm=arm,dataset=DS,sample_id=str(ids[i]),position=int(i),subset=part,
                             class_names=list(b.class_names),refs=ids[refs].tolist(),prompt_hash=hash_obj(msg),messages=msg)
        if available:
            base=jobs[i,'base']['messages'][1]['content']
            alt=jobs[i,'replacement']['messages'][1]['content']
            assert base.replace('Summary #5: '+b.summaries[b.indices[original[4]]],'Summary #5: '+b.summaries[b.indices[other[4]]],1)==alt
    return jobs,records


def main(out,workers):
    start=time.monotonic()
    out.mkdir(exist_ok=True)
    frozen(out/'protocol.json',dict(scope='New York original-training 60/20/20 internal chronological replay. Chosen before seven-task single-slot outcomes. Match the original early-checkpoint A0 retrieval, not a text-only proxy. No official test. Split and training checkpoints pre-exist; the single-slot supervision experiment did not use these evaluation dates for fitting.',
      seed=SEED,encoder_seeds=list(SEEDS),k=5,pool=32,alpha=10,model=MODEL,temperature=0,top_p=1,max_tokens=600,
      sample='Full 226 calibration and 202 later windows. First verify baseline skill. If either baseline is indistinguishable from random on calibration, record as negative control and do not select a method or advance to later comparisons.',
      intervention='Select between original fifth case and highest Qwen summary similarity same-label alternative among ranks 6-32 using paired macro-F1 gain on earlier calibration only, fixed ridge 10. Drop encoder features, shuffle paired targets, always replace, ordinary baseline. Same temporal reconstruction protocol and identical summaries.',
      sha=sha(__file__)))
    inp=inputs()
    _,cal,later,ids,y,_,_,p,_=inp
    settings={}
    load_env_file(ROOT/'.env',target=settings)
    assert settings['OPENAI_MODEL']==MODEL
    cli=OpenAICompatibleLLMClient(settings['OPENAI_BASE_URL'],MODEL,api_key=settings['OPENAI_API_KEY'],temperature=0,
            top_p=1,max_tokens=600,extra_payload={'thinking':{'type':'disabled'}},timeout=60)
    def run(name,jobs):
        jobs=list(jobs)
        order=np.random.default_rng(SEED).permutation(len(jobs))
        rr=generate(out,name,[jobs[i] for i in order],cli,workers)
        assert {r['returned_model'] for r in rr}=={'deepseek-v4-1-flash-261017'}
        return {(r['position'],r['arm']):r['prediction'] for r in rr}
    jobs,records=prepare(inp,cal,'calibration')
    result=run('cal_base',[j for (i,a),j in jobs.items() if a=='base'])
    base=np.array([result[i,'base'] for i in cal])
    skills={k:skill(y[cal],v,2,SEED) for k,v in [('base',base),('a0',p[cal].argmax(1))]}
    passed=all(v['kappa']>0 and v['kappa_permutation_p']<.05 for v in skills.values())
    block=max(choose_block(y[cal],base),choose_block(y[cal],p[cal].argmax(1)))
    frozen(out/'skill_lock.json',dict(passed=passed,skill=skills,block=block))
    print('NY calibration skill',[(a,v['kappa'],v['balanced_accuracy'],v['kappa_permutation_p']) for a,v in skills.items()],flush=True)
    if not passed:
        return
    result.update(run('cal_alt',[j for (i,a),j in jobs.items() if a=='replacement']))
    alt=np.array([result.get((i,'replacement'),result[i,'base']) for i in cal])
    available=np.array([r['available'] for r in records])
    x=np.array([r['delta'] for r in records])[available]
    gain=(utility(y[cal],base,alt,2)-utility(y[cal],base,base,2))[available]
    models={}
    for name,cols in [('reader',list(range(4))),('text_only',[1]),('permuted',list(range(4)))]:
        scale=np.sqrt(np.mean(x[:,cols]**2,axis=0))
        scale=np.where(scale>1e-10,scale,1.)
        target=np.random.default_rng(SEED).permutation(gain) if name=='permuted' else gain
        head=Ridge(alpha=10,fit_intercept=False,solver='svd').fit(x[:,cols]/scale,target)
        models[name]=dict(cols=cols,scale=scale.tolist(),coef=head.coef_.tolist())
    frozen(out/'locked.json',dict(models=models,available=int(available.sum()),changed=int((alt!=base).sum())))
    jobs,records=prepare(inp,later,'select')
    replies=run('later',jobs.values())
    base=np.array([replies[i,'base'] for i in later])
    alt=np.array([replies.get((i,'replacement'),replies[i,'base']) for i in later])
    x=np.array([r['delta'] for r in records])
    available=np.array([r['available'] for r in records])
    pred=dict(base=base,a0=p[later].argmax(1),all_replace=alt,higher_text=np.where(available&(x[:,1]>0),alt,base))
    for arm,m in models.items():
        choose=available & ((x[:,m['cols']]/m['scale'])@m['coef']>0)
        pred[arm]=np.where(choose,alt,base)
    import pandas as pd
    pd.DataFrame(dict(id=ids[later],y=y[later],**pred)).to_csv(out/'predictions.csv',index=False)
    boot={a:draws(y[later],v,2,weights(len(later),block,np.random.default_rng(SEED),5000)) for a,v in pred.items()}
    cmp={}
    for arm in set(pred)-{'reader'}:
        a,b=pred['reader']==y[later],pred[arm]==y[later]
        cmp[arm]=contrast({k:boot['reader'][k]-boot[arm][k] for k in boot[arm]},int((a&~b).sum()),int((b&~a).sum()))
    write(out/'evaluation.json',dict(metrics={a:metrics(y[later],v,2) for a,v in pred.items()},paired=cmp,
            seconds=time.monotonic()-start,test_used=False))
    print(cmp['base'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    main(args.out,args.workers)
