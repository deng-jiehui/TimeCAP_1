"""Train the query preference on past pairwise retrieval outcomes. Score unseen queries without executing them."""
from replay_data import (Path, HERE, OUT, CACHE, SEEDS, SEED, PARTS, FROZEN, digest, sha, utc, publish, read, ready,
    Model, hardware, np, monotonic, ArgumentParser, flock, LOCK_EX, LOCK_NB)
from replay_feedback import CREDIT, lessons, proposals
from replay_plan import PLAN, contract, MAIN, SHUFFLE, INIT, ALT, earlier, histories, key
from replay_retrieve import before, choice_path, actions_path, requests_path
from replay_writer import prompt, generate
from query_lora import (torch, nn, load_adapter, write_tensor, capture, representation, ll, probe, preference,
                       HYPER, RANK, LR, BATCH, toy)
import query_lora
import random

MODEL_DIR=OUT/'weights'
MODEL_MARK=MODEL_DIR/'complete.json'
FEATURES=CACHE/'inputs'
HEREFILE=Path(__file__)
VERSION=sha(HEREFILE)


def model_path(k,policy,seed):
    return MODEL_DIR/(k+'_'+policy+'_r8_lr2e4_b2_s'+str(seed)+'.pt')


def learner_config():
    return dict(credit=sha(CREDIT),protocol=sha(PLAN),hparams=HYPER,code=VERSION,
                layers=sha(Path(query_lora.__file__)),seed=SEED,seeds=list(SEEDS))


def cached(llm,part,jobs):
    """Cache final MLP input and post-residual norm input for exact, low-memory preference training."""
    path=FEATURES/part
    path.mkdir(exist_ok=True,parents=True)
    order=sorted(jobs,key=lambda h:(len(jobs[h][0]),h))
    files={}
    result={}
    for p in range(0,len(order),4):
        keys=order[p:p+4]
        dest=path/(digest([sha(PLAN),VERSION,keys])+'.pt')
        if not dest.exists():
            block=capture(llm,[jobs[h]for h in keys])
            write_tensor(dest,dict(zip(keys,block,strict=True)))
        files[dest.name]=sha(dest)
        items=torch.load(dest,weights_only=True,map_location='cpu')
        assert list(items)==keys
        for h,v in items.items():
            y=representation(llm,*jobs[h])[1]
            assert y==v['y'].tolist()
            for name in ('x','u'):
                assert len(v[name])==len(y) and torch.isfinite(v[name]).all()
            result[h]=v
        if p%80==0 or p+4>=len(order):
            print(utc(),part,'captured',len(result),'/',len(order),flush=True)
    note=OUT/'features'/(part+'.json')
    info=dict(files=files,order=digest(order),code=VERSION,plan=sha(PLAN))
    if not ready(note,info):
        publish(note,dict(spec=info,utc=utc()))
    return result,note


def logprob(net,features,adapter):
    result={}
    order=list(features)
    with torch.no_grad():
        for j in range(0,len(order),BATCH*2):
            keys=order[j:j+BATCH*2]
            values=ll(net,[features[k]for k in keys],adapter)
            assert torch.isfinite(values).all()
            result.update(zip(keys,values.detach().cpu().double().tolist(),strict=True))
    return result


def update(llm,inputs,reference,jobs,lesson,k,policy,seed):
    dest=model_path(k,policy,seed)
    start=monotonic()
    spec=dict(**learner_config(),history=k,policy=policy,train_seed=seed,data=digest(lesson))
    marker=dest.with_suffix('.json')
    if ready(marker,spec):
        assert read(marker)['weights']==sha(dest)
        return sha(marker)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng=np.random.default_rng(seed)
    net=llm.model
    assert not any(p.requires_grad for p in net.parameters())
    adapter=load_adapter(net)
    params=list(adapter.parameters())
    assert sum(p.numel() for p in params)==RANK*(net.config.hidden_size+net.config.intermediate_size)
    pairs=lesson['pairs']
    probe_row=jobs[pairs[0][0]]
    initial=probe(llm,probe_row,adapter)
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=HYPER['decay'])
    log=[]
    for epoch in range(HYPER['epochs']):
        order=rng.permutation(len(pairs))
        loss_sum=0.
        gradients=[]
        for i in range(0,len(order),BATCH):
            keys=[h for j in order[i:i+BATCH] for h in pairs[j]]
            opt.zero_grad(set_to_none=True)
            score=ll(net,[inputs[h]for h in keys],adapter)
            ref=torch.as_tensor([reference[h]for h in keys],device=score.device,dtype=score.dtype)
            loss=preference(score,ref)
            assert torch.isfinite(loss)
            loss.backward()
            gn=nn.utils.clip_grad_norm_(params,HYPER['clip'],error_if_nonfinite=True)
            opt.step()
            loss_sum+=float(loss.detach())*len(keys)/2.
            gradients.append(float(gn))
        log.append(dict(epoch=epoch+1,loss=loss_sum/len(order),mean_grad=float(np.mean(gradients))))
    error=probe(llm,probe_row,adapter)
    assert all(p.grad is None for p in net.parameters())
    values=logprob(net,{h:inputs[h]for pair in pairs for h in pair},adapter)
    margins=[values[a]-reference[a]-values[b]+reference[b] for a,b in pairs]
    assert np.isfinite(margins).all() and np.ptp(margins)>0
    checksum=write_tensor(dest,{n:v.detach().cpu() for n,v in adapter.state_dict().items()})
    other=load_adapter(net,dest)
    for n,p in adapter.state_dict().items():
        torch.testing.assert_close(p,other.state_dict()[n],rtol=0,atol=0)
    publish(marker,dict(spec=spec,weights=checksum,epochs=log,n=len(pairs),origin=digest(lesson['origins']),
           changed=lesson['changed'],latest=lesson['mature'],avg_difference=float(np.mean(margins)),
           preferred=sum(x>0 for x in margins),initial=initial,post=error,seconds=monotonic()-start,utc=utc()))
    print(utc(),k,policy,seed,len(pairs),'pairs, fitted',sum(x>0 for x in margins),flush=True)
    return sha(marker)


def training(llm):
    jobs,plan=lessons()
    start=monotonic()
    cfg=learner_config()
    inputs,note=cached(llm,'fit',jobs)
    reference=logprob(llm.model,inputs,None)
    meta={}
    MODEL_DIR.mkdir(exist_ok=True,parents=True)
    for (k,policy,seed),lesson in plan.items():
        name=model_path(k,policy,seed).name
        meta[name]=update(llm,inputs,reference,jobs,lesson,k,policy,seed)
    assert len(meta)==len(histories())*len(SEEDS)*2
    publish(MODEL_MARK,dict(spec=cfg,weights=meta,captured=sha(note),seconds=monotonic()-start,
                            utc=utc(),gpu=llm.device))


def verified():
    result=read(MODEL_MARK)
    assert result['spec']==learner_config() and result['captured']==sha(OUT/'features/fit.json')
    assert len(result['weights'])==len(histories())*len(SEEDS)*2
    for f,h in result['weights'].items():
        p=MODEL_DIR/f
        assert sha(p.with_suffix('.json'))==h and read(p.with_suffix('.json'))['weights']==sha(p)
    return result


def lookup(s):
    jobs={}
    pos=[]
    for t,i,a,b in proposals(s):
        keys=[]
        # Score both samples against the same prompt under the same final layer, without the second hint.
        if a['status']==b['status']=='search' and a['query']!=b['query']:
            msg=prompt(t,s,i)
            for q in (a['raw'],b['raw']):
                h=digest([msg,q])
                assert jobs.setdefault(h,(msg,q))==(msg,q)
                keys.append(h)
        pos.append(dict(t=t,i=i,id=a['id'],cut=a['cut'],prefix=key(earlier(t,s)),
                        status=[a['status'],b['status']],inputs=keys))
    assert jobs
    return jobs,pos


def assign(r,margin):
    if not r['inputs']:
        return ALT if r['status']==['invalid','search'] else INIT
    return INIT if margin>=0 else ALT


def choice_spec(s):
    return dict(plan=sha(PLAN),requests=before(s),training=sha(MODEL_MARK),code=VERSION,stage=s)


def choose(llm,s):
    start=monotonic()
    assert s in PARTS[1:] and not actions_path(s).exists() and not requests_path(s).exists()
    spec=choice_spec(s)
    jobs,records=lookup(s)
    vectors,features=cached(llm,s,jobs)
    net=llm.model
    reference=logprob(net,vectors,None)
    probs={}
    not_before={}
    for prefix in histories():
        subset={h:vectors[h] for r in records if r['prefix']==prefix for h in r['inputs']}
        for policy in (MAIN,SHUFFLE):
            for seed in SEEDS:
                model=model_path(prefix,policy,seed)
                not_before[prefix,policy,seed]=read(model.with_suffix('.json'))['latest']
                adapter=load_adapter(net,model).eval()
                scores=logprob(net,subset,adapter)
                probs[prefix,policy,seed]={h:v-reference[h]for h,v in scores.items()}
    for r in records:
        chosen={}
        advantages={}
        for g in (MAIN,SHUFFLE):
            picks=[]
            diff=[]
            for seed in SEEDS:
                which=(r['prefix'],g,seed)
                assert not_before[which]<r['cut']
                values=probs[which]
                if r['inputs']:
                    a,b=r['inputs']
                    margin=values[a]-values[b]
                else:
                    margin=0.
                picks.append(assign(r,margin))
                diff.append(margin)
            chosen[g]=picks
            advantages[g]=diff
        chosen['other']=[ALT if x==INIT else INIT for x in chosen[MAIN]] if r['inputs'] else list(chosen[MAIN])
        r.update(choices=chosen,advantage=advantages)
    publish(choice_path(s),dict(spec=spec,rows=records,features=sha(features),seconds=monotonic()-start,
            utc=utc(),gpu=llm.device))
    print(utc(),'query choices sealed',s,len(records),flush=True)


def execute(job,physical):
    contract()
    if job=='fit':
        if MODEL_MARK.exists():
            verified()
            print('verified adapter checksums')
            return
    else:
        verified()
        if ready(choice_path(job),choice_spec(job)):
            print('verified assignment',job)
            return
    assert not FROZEN.exists()
    work=CACHE/'preference'
    work.mkdir(exist_ok=True,parents=True)
    with (work/(job+'.lock')).open('a+') as f:
        flock(f,LOCK_EX|LOCK_NB)
        # The common launcher maps physical RTX 3090 0/1 to CUDA 2/3 on ustc.
        hardware(physical)
        llm=Model(work/(job+'.sqlite'),physical)
        llm.model.requires_grad_(False)
        try:
            if job=='fit':
                training(llm)
            else:
                choose(llm,job)
        finally:
            llm.close()


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=[*PARTS,'test'])
    p.add_argument('--physical',type=int,choices=[0,1])
    arg=p.parse_args()
    if arg.job=='test':
        assert arg.physical is None
        toy()
    else:
        execute(arg.job,arg.physical)
