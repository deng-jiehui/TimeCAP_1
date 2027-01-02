"""Teach the last 9B MLP the reward of a request relative to a free refusal, using date-balanced returns."""
from value_actioncredit import (DESK,MARKET,STAGES,SEED,SEEDS,TASKS,sha,Path,read,publish,digest,
        TRAIN,CLOSE,utc,np,ArgumentParser,Counter,monotonic,lru_cache,prior,check,catalog,cases,ANON,
        FULL,MODES,REVISION,SYSTEM,LIMIT,bank,finished,mark,STORE,SPLIT,GAIN,FIX,PERMUTE,POLICIES,
        readback,observed,targets,group)
from value_actionencode import Model,hardware,flock,LOCK_EX,LOCK_NB,write_tensor,torch,load
from replay_lora import load_adapter,query_lora,HYPER,RANK,LR,BATCH
from contextlib import ExitStack
from torch.nn import functional as F
import value_actioncredit,value_actionencode,random

MODELS=DESK/'learned'
WEIGHTS=STORE/'adapters'
RAW='raw'
LABELS=(RAW,*POLICIES)
EPOCHS=HYPER['epochs']
PARAMS=dict(rank=RANK,lr=LR,batch=BATCH,epochs=EPOCHS,decay=HYPER['decay'],clip=HYPER['clip'],
        alpha=HYPER['alpha'],loss='mean over episodes of within-episode two-order squared errors',
        layer='last MLP down_proj',base='logit difference, A vs B, relative to the untrained 9B')
assert (RANK,LR,BATCH,EPOCHS)==(8,2.e-4,2,3)


def schema(mode):
    assert mode in MODES
    return dict(version=REVISION,system=digest(SYSTEM),temperature=0.,top_p=1.,limit=LIMIT,mode=mode,
         spec=PARAMS,seeds=list(SEEDS),seed=SEED,targets=sha(SPLIT),features=sha(mark(mode)),
         script=sha(Path(__file__)),policies=list(LABELS),
         components=[sha(Path(v.__file__))for v in (query_lora,value_actioncredit,value_actionencode)])


def project(net,weight,u):
    # Only relative logits matter. Accumulate the final two rows in fp32 for both methods.
    return F.linear(net.model.norm(u).float(),weight)


def contrast(scores):
    d=scores[:,0]-scores[:,1]
    return d.reshape(-1,2)*d.new_tensor([[1.,-1.]])


def score(net,weight,data,a=None):
    u=query_lora.apply_update(data['u'],data['x'],a)
    return contrast(project(net,weight,u))


def episode_indices(episodes):
    assert len(episodes)and all(len(x)for x in episodes)
    ids=np.concatenate(episodes)
    w=np.concatenate([np.full(len(h),1./len(h)/len(episodes))for h in episodes])
    return ids,w


def subset(data,ix):
    j=np.asarray(ix)
    rows=(j[:,None]*2+np.arange(2)).reshape(-1)
    return {k:data[k][rows]for k in ('u','x')}


def fit_loss(outputs,reference,target,w):
    reward=(outputs-reference)-target[:,None]
    return (w*reward.square().mean(-1)).sum()


def train(net,weight,encoded,reference,evidence,plan,policy,seed):
    y,unit=targets(plan,evidence,policy,seed)
    np.random.seed(seed);torch.manual_seed(seed);random.seed(seed)
    a=load_adapter(net)
    params=list(a.parameters())
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=PARAMS['decay'])
    rng=np.random.default_rng(seed)
    logs=[]
    for e in range(EPOCHS):
        groups=plan['episodes']
        order=rng.permutation(len(groups))
        total=0.
        for start in range(0,len(order),BATCH):
            b=[groups[i]for i in order[start:start+BATCH]]
            ix,w=episode_indices(b)
            opt.zero_grad(set_to_none=True)
            current=score(net,weight,subset(encoded,ix),a)
            loss=fit_loss(current,reference[ix],current.new_tensor(y[ix]),current.new_tensor(w))
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,PARAMS['clip'],error_if_nonfinite=True)
            opt.step()
            total+=len(b)*float(loss.detach())
        logs.append(total/len(order))
    assert all(p.grad is None for p in net.parameters())
    return a,logs,unit


def sanity(net,weight,d):
    with torch.no_grad():
        v=project(net,weight,d['u'])
        ref=d['base'].float()
        # The full reference logits were rounded to bfloat16. Check the gap at their original precision.
        scale=ref.abs().clamp_min(1.)
        delta=(v-ref).abs()
        assert torch.all(delta<=torch.finfo(torch.bfloat16).eps*scale+2.e-4)
        return dict(max=float(delta.max()),max_scaled=float((delta/scale).max()))


def probe(llm,a,weight):
    sentence='Empty archive. Choose A to keep the forecast or B to search for a missing value. One letter.'
    x,y=query_lora.representation(llm,sentence,'A')
    ids=torch.tensor([x],dtype=torch.long,device=weight.device)
    batch=dict(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)
    net=llm.model
    with torch.no_grad():
        with query_lora.intercept(net,collect=True)as state:
            net.model(**batch)
        simulated=project(net,weight,query_lora.apply_update(state['u'][:,-len(y)],state['x'][:,-len(y)],a))
        with query_lora.intercept(net,a):
            executed=net.model(**batch).last_hidden_state[:,-len(y)]
            live=F.linear(executed.float(),weight)
        gap=float((simulated-live).abs().max())
        torch.testing.assert_close(simulated,live,atol=1.e-4,rtol=1.e-5)
        return gap


def slug(mode,policy,seed,cut):
    return f'{mode}_{policy}_cut{cut}_r{RANK}_lr2e4_bs{BATCH}_ep{EPOCHS}_s{seed}'


def checkpoint(mode,policy,seed,k):
    return WEIGHTS/mode/(slug(mode,policy,seed,k)+'.pt')


def record(mode,policy,seed,k):
    return MODELS/mode/(slug(mode,policy,seed,k)+'.json')


def trained(mode,policy,seed,k,cfg):
    path=record(mode,policy,seed,k)
    d=read(path)
    assert d['spec']==cfg and d['policy']==policy and d['seed']==seed and d['cut']==k
    assert sha(checkpoint(mode,policy,seed,k))==d['hash']
    return d


def fit(llm,weight,mode,policy,seed,plan,cfg,samples,evidence,ref):
    through=plan['cut']
    p=record(mode,policy,seed,through)
    if p.exists():return trained(mode,policy,seed,through,cfg)
    start=monotonic()
    output=checkpoint(mode,policy,seed,through)
    output.parent.mkdir(parents=True,exist_ok=True)
    if not output.exists():
        a,logs,unit=train(llm.model,weight,samples[TRAIN],ref[TRAIN],evidence,plan,policy,seed)
        before={k:q.detach().cpu()for k,q in a.state_dict().items()}
        write_tensor(output,dict(contract=digest([cfg,plan,policy,seed]),model=before,loss=logs,unit=unit))
    v=load(output)
    assert v['contract']==digest([cfg,plan,policy,seed])
    a=load_adapter(llm.model);a.load_state_dict(v['model'],strict=True);a.eval()
    gap=probe(llm,a,weight)
    ix=plan['forecast']
    with torch.no_grad():
        value=score(llm.model,weight,subset(samples[CLOSE],ix),a)-ref[CLOSE][ix]
        assert value.shape==(len(ix),2)and torch.isfinite(value).all()
    publish(p,dict(spec=cfg,seed=seed,policy=policy,cut=through,last=plan['last'],
           dates=len(plan['episodes']),rows=len(plan['actions']),loss=v['loss'],unit=v['unit'],
           hash=sha(output),error=gap,scores=value.cpu().tolist(),device=llm.device,
           seconds=monotonic()-start,utc=utc()))
    print(utc(),mode,through,policy,seed,'loss',np.round(v['loss'],5),'err',gap,
        'seconds',round(monotonic()-start,2),flush=True)
    return trained(mode,policy,seed,through,cfg)


def note(mode):return MODELS/mode/'complete.json'


def run(mode,physical):
    if note(mode).exists():scores(mode);return
    start=monotonic()
    config=schema(mode);plans=readback()['plans']
    evidence=observed();data=bank(mode)
    base=WEIGHTS/mode
    base.mkdir(parents=True,exist_ok=True)
    with ExitStack()as stack:
        lock=stack.enter_context((base/'active.lock').open('a+'))
        flock(lock,LOCK_EX|LOCK_NB)
        # ustc physical 0/1 -> logical 2/3. Verify name, UUID, other processes and free memory.
        hardware(physical)
        llm=Model(base/'training.sqlite',physical)
        stack.callback(llm.close)
        net=llm.model;net.requires_grad_(False)
        weight=net.lm_head.weight.detach()[llm.codes[:2]].float().clone()
        samples={s:{k:t.to(weight.device)for k,t in x.items()}for s,x in data.items()}
        audit={s:sanity(net,weight,d)for s,d in samples.items()}
        print(utc(),mode,audit,flush=True)
        refs={s:score(net,weight,d).detach()for s,d in samples.items()}
        files={}
        for plan in plans:
            k=plan['cut']
            for policy in POLICIES:
                for seed in SEEDS:
                    fit(llm,weight,mode,policy,seed,plan,config,samples,evidence,refs)
                    f=record(mode,policy,seed,k)
                    files[f.name]=sha(f)
        publish(note(mode),dict(spec=config,files=files,original=refs[CLOSE].cpu().tolist(),sanity=audit,
           utc=utc(),seconds=monotonic()-start,device=llm.device))


@lru_cache(2)
def scores(mode):
    d=read(note(mode))
    cfg=schema(mode)
    assert d['spec']==cfg
    base=np.array(d['original'])
    out={RAW:np.broadcast_to(base,(len(SEEDS),*base.shape))}
    seen={}
    for policy in POLICIES:
        x=np.full((len(SEEDS),*base.shape),np.nan)
        for j,seed in enumerate(SEEDS):
            for p in readback()['plans']:
                k=p['cut'];m=trained(mode,policy,seed,k,cfg)
                path=record(mode,policy,seed,k)
                seen[path.name]=sha(path)
                assert m['last']<k
                x[j,p['forecast']]=m['scores']
        assert np.isfinite(x).all()
        out[policy]=x
    assert seen==d['files']
    return out


if __name__=='__main__':
    ap=ArgumentParser();ap.add_argument('mode',choices=MODES);ap.add_argument('--physical',type=int,choices=(0,1),required=True)
    args=ap.parse_args();run(args.mode,args.physical)
