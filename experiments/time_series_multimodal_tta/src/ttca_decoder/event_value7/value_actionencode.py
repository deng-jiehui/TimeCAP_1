"""Compare a query to not searching in both answer orders, before revealing its outcome or making a request."""
from value_actionmarket import (DESK,MARKET,STAGES,SEED,SEEDS,TASKS,sha,Path,read,publish,digest,
        TRAIN,CLOSE,utc,np,ArgumentParser,Counter,monotonic,lru_cache,prior,check,catalog,cases)
from value_data import CACHE
from replay_data import Model,hardware,flock,LOCK_EX,LOCK_NB,REVISION,SYSTEM,LIMIT
from query_lora import torch,write_tensor,intercept
from contextlib import ExitStack
import query_lora,value_actionmarket

FULL='full'
ANON='anonymous'
MODES=(FULL,ANON)
ARTICLE=DESK/'actions'
STORE=CACHE/'observation_utility'
LETTERS=('A','B')
BATCH=4
CHOICE='Keep the original forecast. No search.'
PREFACE=('Choose the action that would improve this prediction before any readout is known. '
         'Both actions use the same predictor. Estimates are from earlier replays and can overfit. '
         'If a lookup is not expected to improve forecast accuracy, keep the original.')
INSTRUCTION='Which action has more value? Give only the letter A or B.'


def definitions(r,mode):
    # The common prefix ends with the previous requests. The unobserved return is absent from both conditions.
    if mode not in MODES:raise ValueError(mode)
    name=r['request']if mode==FULL else 'unnamed measurement'
    source=r['content']if mode==FULL else 'details withheld'
    idea=r['query']if mode==FULL else 'details withheld'
    before='An earlier proposal by the search agent: '+idea+'.'
    update=('Historical replay at this decision. Expected net fixes per 100 %+.4f, reduction in probability '
       'loss per 100 %+.5f. Eligible changes %d, could change decisions %d. '
       'Unconditional score %+.4f.'%(100*r['net'],100*r['brier'],r['changes'],r['decision_days'],r['checked']))
    return [before,'Public source: '+source+'.',update],('Request '+name+' and reconsider if relevant.')


def prompt(r,mode,context):
    header,decision=definitions(r,mode)
    first=[*context,*header,PREFACE]
    for a,b in ((decision,CHOICE),(CHOICE,decision)):
        yield '\n'.join([*first,'A. '+a,'B. '+b,INSTRUCTION])


def config(mode):
    return dict(mode=mode,catalog=sha(MARKET),schema=sha(Path(__file__)),version=REVISION,seed=SEED,
       seeds=list(SEEDS),temperature=0.,top_p=1.,limit=LIMIT,action='binary score, no free decoding',
       system=digest(SYSTEM),labels=list(LETTERS),batch=BATCH,engine=sha(Path(query_lora.__file__)),
       source=sha(Path(value_actionmarket.__file__)))


def design(mode):
    values={};index={};stamps={}
    for s in STAGES:
        labels=[]
        for r in catalog(s):
            t=r['t'];event=cases(s)[t][str(r['i'])]
            assert r['id']==event['id']and r['through']<r['time']
            requests=[]
            for msg in prompt(r,mode,event['intro'][:7]):
                k=Model.key(msg,2)
                requests.append(k)
                assert values.setdefault(k,msg)==msg
            assert len(set(requests))==2
            labels.append(requests)
        index[s]=labels
        stamps[s]=digest(catalog(s))
    return values,index,stamps


def mark(mode):return ARTICLE/(mode+'.json')


def file(mode,key):return STORE/mode/(key+'.pt')


def load(path):return torch.load(path,weights_only=True,map_location='cpu')


def pack(m,questions):
    tok=m.tok;net=m.model
    messages=[tok.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=q)],
              tokenize=False,add_generation_prompt=True,enable_thinking=False)for q in questions]
    batch=tok(messages,add_special_tokens=False,padding=True,return_tensors='pt').to(net.lm_head.weight.device)
    assert batch.input_ids.shape[1]+LIMIT<=net.config.max_position_embeddings
    with torch.inference_mode(),intercept(net,collect=True)as state:
        o=net(**batch,use_cache=False,logits_to_keep=1)
        scores=o.logits[:,-1,m.codes[:2]].float().cpu()
        assert torch.isfinite(scores).all()
        return dict(x=state['x'][:,-1].contiguous().cpu().clone(),u=state['u'][:,-1].contiguous().cpu().clone(),
                    base=scores,tokens=batch.attention_mask.sum(1).cpu())


def verify(block,keys):
    assert block['keys']==keys and len(keys)<=BATCH
    assert block['base'].shape==(len(keys),2)
    for k in ('x','u','base','tokens'):
        assert len(block[k])==len(keys)and torch.isfinite(block[k]).all()
    assert torch.all(block['tokens']>0)


@lru_cache(2)
def finished(mode):
    j=read(mark(mode))
    assert j['spec']==config(mode)
    for k,h in j['blocks'].items():assert sha(file(mode,k))==h
    return j


def run(mode,physical):
    f=mark(mode);tick=monotonic()
    if f.exists():finished(mode);return
    defs=config(mode)
    prompt_,labels,stamps=design(mode)
    ids=sorted(prompt_,key=lambda k:(len(prompt_[k]),k))
    root=STORE/mode;root.mkdir(parents=True,exist_ok=True)
    blocks={};tokens=0;generated=0;llm=None;device=None
    print(utc(),mode,len(ids),'distinct of',2*sum(map(len,labels.values())),flush=True)
    with ExitStack()as stack:
        lock=stack.enter_context((root/'active.lock').open('a+'))
        flock(lock,LOCK_EX|LOCK_NB)
        for i in range(0,len(ids),BATCH):
            ks=ids[i:i+BATCH]
            key=digest([defs,ks]);p=file(mode,key)
            if not p.exists():
                if llm is None:
                    # ustc physical 0/1 -> logical CUDA 2/3. Check UUID and RTX 3090 before model load.
                    hardware(physical);llm=Model(root/'agent.sqlite',physical)
                    stack.callback(llm.close);llm.model.requires_grad_(False)
                    device=llm.device
                block=pack(llm,[prompt_[k]for k in ks])
                block['keys']=ks
                verify(block,ks);write_tensor(p,block)
                generated+=len(ks)
            else:
                block=load(p);verify(block,ks)
            tokens+=int(block['tokens'].sum())
            blocks[key]=sha(p)
            if i%(32*BATCH)==0 or i+len(ks)==len(ids):
                print(utc(),mode,i+len(ks),'of',len(ids),'new',generated,'seconds',round(monotonic()-tick,1),flush=True)
    publish(f,dict(spec=defs,blocks=blocks,index=labels,records=stamps,utc=utc(),tokens=tokens,
         count=len(ids),added=generated,device=device,seconds=monotonic()-tick))


def bank(mode):
    d=finished(mode);data={}
    for h in d['blocks']:
        u=load(file(mode,h));verify(u,u['keys'])
        for i,k in enumerate(u['keys']):
            assert k not in data
            data[k]={tag:u[tag][i]for tag in ('x','u','base')}
    assert len(data)==d['count']
    sel={}
    for s in STAGES:
        assert digest(catalog(s))==d['records'][s]
        keys=[k for pair in d['index'][s]for k in pair]
        sel[s]={name:torch.stack([data[k][name]for k in keys])for name in ('x','u','base')}
    return sel


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=MODES);p.add_argument('--physical',choices=(0,1),type=int,required=True)
    a=p.parse_args();run(a.mode,a.physical)
