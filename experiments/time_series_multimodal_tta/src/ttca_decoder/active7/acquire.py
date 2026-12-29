"""Two-step offline tool environment. Scores and prompts never include unopened field values."""
from dataclasses import asdict
import argparse, hashlib, json, os
from pathlib import Path
from time import monotonic
import numpy as np
from protocol import (DEFAULT, GPU, LM, TASKS, read, sha, stamp, verify, write, seed_all)
from feeds import load
from memory import Settings, Value

LETTER='ABCDEFG'
INSTRUCTION=('Choose one tool to reduce error in the indicated forecast. Use the current summary, '
             'uncertainty and any returned evidence. A larger estimated gain is better. '
             'When STOP is available, stop if another tool is unlikely to help. '
             'Return only a single letter. Do not give a forecast.')


class Ranker:
    def __init__(self,physical,batch):
        # Server physical 0,1,2,3 -> CUDA logical 2,3,0,1, then local index 0 after masking.
        assert GPU=={0:2,1:3,2:0,3:1} and os.environ['CUDA_VISIBLE_DEVICES']==str(GPU[physical])
        import torch,transformers
        from transformers import AutoModelForCausalLM,AutoTokenizer
        self.t=torch
        torch.manual_seed(2026)
        assert torch.cuda.device_count()==1
        name=torch.cuda.get_device_name(0)
        assert ('3090' if physical<2 else '4090') in name
        self.tok=AutoTokenizer.from_pretrained(LM,local_files_only=True)
        self.net=AutoModelForCausalLM.from_pretrained(LM,local_files_only=True,dtype=torch.float16,
                 attn_implementation='sdpa').eval().to('cuda:0')
        self.batch=batch
        self.letters=[self.tok.encode(k,add_special_tokens=False) for k in LETTER]
        assert all(len(v)==1 for v in self.letters)
        self.letters=[v[0] for v in self.letters]
        self.meta=dict(model=LM.parent.name,revision=LM.name,physical=physical,logical=GPU[physical],name=name,
            generation_seed=2026,temperature=0,top_p=1,max_tokens=1,batch=batch,precision='fp16',
            weights=sha(LM/'model.safetensors'),transformers=transformers.__version__,torch=str(torch.__version__),
            task='constrained action token only',remote_calls=0)
        self.cache={}
        self.tokens=0

    def __call__(self,texts):
        torch=self.t
        unique=list(dict.fromkeys(t for t in texts if t not in self.cache))
        prompts=[self.tok.apply_chat_template([{'role':'system','content':INSTRUCTION},
                   {'role':'user','content':v}],add_generation_prompt=True,tokenize=False) for v in unique]
        if prompts:
            pieces=self.tok(prompts,add_special_tokens=False,return_attention_mask=False)['input_ids']
            self.tokens+=sum(map(len,pieces))
            with torch.inference_mode():
                for l in range(0,len(pieces),self.batch):
                    seq=pieces[l:l+self.batch]
                    last=[len(s)-1 for s in seq]
                    x=torch.full((len(seq),max(last)+1),self.tok.pad_token_id,dtype=torch.long)
                    for i,s in enumerate(seq):x[i,:len(s)]=torch.tensor(s)
                    # Causal attention and right padding. Only the final unpadded token is read.
                    h=self.net.model(input_ids=x.to(self.net.device),use_cache=False).last_hidden_state
                    scores=self.net.lm_head(h[torch.arange(len(seq),device=h.device),last])[:,self.letters]
                    for i,a in enumerate(scores.float().cpu().numpy()):
                        assert np.isfinite(a).all()
                        self.cache[unique[l+i]]=a.astype(float)
        return np.stack([self.cache[t] for t in texts])


def offers(d,value,rows,seen,mode):
    p,gain,se=value.quote(rows,seen)
    pending=[j for j in range(len(d.names)) if j not in seen]
    # No per-task coefficients. All tools have unit access cost. The first read is mandatory.
    scale=np.sqrt(np.mean(se[:,pending]**2,axis=1)).clip(1.e-6)
    actions=pending+([-1] if seen else [])
    hints=np.column_stack([gain[:,j]-value.cfg.price if j>=0 else np.zeros(len(rows)) for j in actions])
    prompts=[]
    for i,r in enumerate(rows):
        state='Current probabilities '+','.join(f'{z:.2f}' for z in p[i])
        if seen:
            state+=' after reading '+d.names[seen[0]]
            state+='. Observed standardized fields '+','.join(f'{z:+.2f}' for z in value.live.tools[seen[0]].open([r])[0,:6])
        lines=[f'Forecast {d.task.replace("_"," ")}. Historical summary {d.texts[r]}',state,
               f'Reads remaining {value.cfg.budget-len(seen)}. Choose one action.']
        for j,k in enumerate(actions):
            desc='STOP' if k<0 else d.names[k]
            tip='' if mode=='unguided' else f' (expected gain {hints[i,j]:+.4f})'
            lines.append(f'{LETTER[j]}. {desc}{tip}')
        prompts.append('\n'.join(lines))
    return actions,hints,scale,p,prompts


def interact(d,value,ranker,mode):
    rows=np.arange(d.c,d.n)
    plans=[() for _ in rows]
    trace=[]
    for step in range(value.cfg.budget):
        for seen in sorted(set(plans)):
            subset=np.array([j for j,a in enumerate(plans) if a==seen])
            rr=rows[subset]
            actions,hints,scale,p,prompts=offers(d,value,rr,seen,mode)
            logits=ranker(prompts)[:,:len(actions)] if mode!='value' else np.zeros_like(hints)
            guided=logits+(hints/scale[:,None] if mode!='unguided' else 0.)
            for i,(idx,r) in enumerate(zip(subset,rr)):
                # The verifier masks previously read sources and forbids a second non-positive offer.
                ok=(hints[i]>0) if step and mode!='unguided' else np.ones(len(actions),bool)
                if step:ok[-1]=True
                choice=actions[int(np.where(ok,guided[i],-np.inf).argmax())]
                if choice>=0:
                    assert choice not in seen
                    plans[idx]=seen+(choice,)
                trace.append(dict(task=d.task,id=d.ids[r],date=d.dates[r],mode=mode,step=step,seen=seen,
                    state=p[i],offers=actions,estimated_gain=hints[i],uncertainty=scale[i],logits=logits[i],
                    valid=ok,choice=choice,request=hashlib.sha256(prompts[i].encode()).hexdigest()))
    assert len(trace)==len(rows)*2 and all(1<=len(a)<=2 for a in plans)
    return plans,trace


def code():return {f.name:sha(f) for f in Path(__file__).parent.glob('*.py') if f.stem in ('protocol','memory','feeds','acquire')}


def run(out,physical,batch):
    tic=monotonic(); seed_all()
    tasks=verify(out)
    settings=Settings()
    folder=out/'plans'
    assert not (out/'design.lock.json').exists()
    folder.mkdir(exist_ok=True)
    config=dict(preflight=sha(out/'preflight.json'),code=code(),settings=asdict(settings),batch=batch,physical=physical)
    f=folder/'config.json'
    if not f.exists():write(f,config)
    assert config==read(f) and not (folder/'done.json').exists()
    ranker=Ranker(physical,batch)
    records={}
    for t in TASKS:
        dest=folder/(t+'.json')
        if not dest.exists():
            start=monotonic();d=load(t,tasks[t]);value=Value(d,settings)
            plans={};trace=[]
            for mode in ('active','unguided','value'):
                plans[mode],items=interact(d,value,ranker,mode)
                trace.extend(items)
            write(dest,dict(names=d.names,ids=d.ids[d.c:],fixed=value.fixed,paths=plans,trace=trace,
                seconds=monotonic()-start,calibration=[int(value.rows[0]),int(value.rows[-1])],lock=sha(f),
                ranker=ranker.meta))
        q=read(dest)
        assert q['lock']==sha(f) and q['ranker']==ranker.meta
        records[t]=sha(dest)
        print(t,len(q['ids']),len(set(map(tuple,q['paths']['active']))),sum(map(len,q['paths']['active'])),
              round(q['seconds'],1),flush=True)
    write(folder/'done.json',dict(time=stamp(),config=sha(f),files=records,model=ranker.meta,
        seconds=monotonic()-tic,new_requests=len(ranker.cache),tokens=ranker.tokens))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=DEFAULT)
    ap.add_argument('--physical',type=int,required=True,choices=GPU)
    ap.add_argument('--batch',type=int,default=12)
    run(**vars(ap.parse_args()))
