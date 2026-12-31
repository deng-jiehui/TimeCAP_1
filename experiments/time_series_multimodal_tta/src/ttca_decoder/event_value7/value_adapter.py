"""Update the user's 9B search model on revealed utility, including an explicit outside option."""
from value_data import (OUT,CACHE,SEEDS,SEED,Path,PARTS,read,sha,publish,digest,utc,Counter,
                        monotonic,ArgumentParser,np,lru_cache)
from value_lessons import (ADAPT,MODES,PRICE,phases,curriculum,schedule,schedule_path,EPOCHS)
from value_capture import features,note,examples
from replay_data import Model,hardware,ready,flock,LOCK_NB,LOCK_EX,LIMIT,REVISION,SYSTEM
from replay_lora import (logprob,torch,load_adapter,ll,probe,write_tensor,query_lora,HYPER,LR,RANK,BATCH)
from torch.nn import functional as F
import random,os,gc

OPT=dict(rank=RANK,lr=LR,batch=BATCH,epochs=EPOCHS,beta=HYPER['beta'],clip=HYPER['clip'],
         decay=HYPER['decay'],alpha=HYPER['alpha'],objective='absolute-gain-weighted paired log sigmoid',
         response='mean teacher-forced token log probability minus the frozen 9B reference',
         layer='last MLP down_proj',updates='carry weights only across newly matured batches')
assert (RANK,LR,BATCH)==(8,2.e-4,2)


def weight(stage,mode,seed,k):
    return ADAPT/stage/'models'/(f'{mode}_round{k}_r8_lr2e4_bs2_s{seed}.pt')


def refpath(phase):return ADAPT/'reference'/(phase+'.json')


def settings(stage):
    return dict(source=sha(Path(__file__)),layer=sha(Path(query_lora.__file__)),parameters=OPT,
                policy=sha(schedule_path(stage)),model=REVISION,seed=SEED,training_seeds=list(SEEDS),
                feature_files={s:sha(note(s))for s in (*phases(stage),stage)})


def reference(llm,phase,inputs):
    f=refpath(phase)
    spec=dict(model=REVISION,features=sha(note(phase)),order=digest(list(inputs)),
              system=digest(SYSTEM),tokens=LIMIT)
    if ready(f,spec):
        values=read(f)['values']
        assert set(values)==set(inputs)
        return values
    t0=monotonic()
    values=logprob(llm.model,inputs,None)
    publish(f,dict(spec=spec,values=values,seconds=monotonic()-t0,utc=utc()))
    print(utc(),phase,'reference scores',len(values))
    return values


def loss(score,ref,weights):
    shift=(score-ref).reshape(-1,2)
    assert len(shift)==len(weights)
    return -(F.logsigmoid(OPT['beta']*(shift[:,0]-shift[:,1]))*weights).mean()


def margin_check(net,inputs,ref,adapter,epoch):
    subset={k:inputs[k] for h in epoch for k in h[:2]}
    values=logprob(net,subset,adapter)
    diff=np.array([values[w]-ref[w]-values[l]+ref[l] for w,l,_ in epoch])
    assert np.isfinite(diff).all()
    return dict(n=len(epoch),mean=float(diff.mean()),preferred=int((diff>0).sum()))


def optimize(llm,inputs,ref,jobs,block,stage,mode,seed,k,contract):
    output=weight(stage,mode,seed,k)
    output.parent.mkdir(exist_ok=True,parents=True)
    record=output.with_suffix('.json')
    parent=weight(stage,mode,seed,k-1) if k else None
    selected=block['info'][mode+'_'+str(seed)]
    plan=dict(config=contract,history=block['cut'],parent=sha(parent) if parent else None,
              mode=mode,seed=seed,lesson=selected['training'])
    if ready(record,plan):
        assert sha(output)==read(record)['weights']
        return
    tic=monotonic()
    epochs,stats=curriculum(block['rows'],mode,seed)
    assert stats==selected and all(r['end']<block['cut'] for r in block['rows'])
    # New policy checkpoints see only results that have matured since the last checkpoint.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model=llm.model
    adapter=load_adapter(model,parent)
    params=list(adapter.parameters())
    assert not any(p.requires_grad for p in model.parameters())
    assert sum(p.numel()for p in params)==RANK*(model.config.hidden_size+model.config.intermediate_size)
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=OPT['decay'])
    history=[]
    for n,ep in enumerate(epochs):
        total=0.
        for i in range(0,len(ep),BATCH):
            pairs=ep[i:i+BATCH]
            keys=[k for item in pairs for k in item[:2]]
            opt.zero_grad(set_to_none=True)
            score=ll(model,[inputs[h]for h in keys],adapter)
            base=score.new_tensor([ref[h]for h in keys])
            weights=score.new_tensor([w for a,b,w in pairs])
            objective=loss(score,base,weights)
            assert torch.isfinite(objective)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(params,OPT['clip'],error_if_nonfinite=True)
            opt.step()
            total+=float(objective.detach())*len(pairs)
        history.append(dict(epoch=n+1,n=len(ep),loss=total/len(ep)))
        print(utc(),stage,mode,seed,k,n+1,len(ep),round(total/len(ep),5))
    assert all(p.grad is None for p in model.parameters())
    observed=margin_check(model,inputs,ref,adapter,epochs[-1]) if epochs else None
    # Verify that fitting on cached hidden states and applying the update during a full pass agree.
    err=probe(llm,jobs[epochs[-1][0][0]],adapter) if epochs else None
    state={name:q.detach().cpu() for name,q in adapter.state_dict().items()}
    if output.exists():
        saved=torch.load(output,map_location='cpu',weights_only=True)
        for name,q in state.items():torch.testing.assert_close(q,saved[name],rtol=0,atol=0)
        stamp=sha(output)
    else:stamp=write_tensor(output,state)
    publish(record,dict(spec=plan,weights=stamp,latest=block['latest'],stats=selected,epochs=history,
        final=observed,forward_error=err,seconds=monotonic()-tic,utc=utc(),gpu=llm.device))


def file(stage,mode,seed):
    return ADAPT/stage/'actions'/(mode+'_'+str(seed)+'.json')


def select(llm,inputs,ref,stage,mode,seed,blocks,mapping,contract):
    start=monotonic()
    path=file(stage,mode,seed)
    weights=[weight(stage,mode,seed,k)for k in range(len(blocks))]
    params=dict(config=contract,checkpoints=[sha(p)for p in weights],mode=mode,seed=seed)
    if ready(path,params):return
    selected={}
    for k,block in enumerate(blocks):
        records=[r for r in mapping if r['t']in block['tasks']]
        w=weights[k]
        assert block['latest']==read(w.with_suffix('.json'))['latest']
        model=load_adapter(llm.model,w).eval()
        items={h:inputs[h]for r in records for h in r['keys']}
        scores=logprob(llm.model,items,model)
        for r in records:
            assert block['latest']<block['cut']<=r['cut']
            delta=[scores[h]-ref[h] for h in r['keys']]
            assert np.isfinite(delta).all()
            index=int(np.argmax(delta[:2]))
            if r['keys'][0]==r['keys'][1]:assert index==0
            stop=mode!='topic' and delta[2]>=delta[index]
            selected[r['id']]=dict(id=r['id'],task=r['t'],cut=r['cut'],update=k,
                         gain=delta,forced=index+2,choice=-1 if stop else index+2)
    rows=[selected[r['id']]for r in mapping]
    counts=dict(Counter(r['choice']for r in rows))
    publish(path,dict(spec=params,rows=rows,counts=counts,digest=digest(rows),
                       utc=utc(),seconds=monotonic()-start,gpu=llm.device))
    print(utc(),stage,mode,seed,'pre-search choices',counts)


def run(stage,modes,seedlist,physical):
    assert not (OUT/'frozen.json').exists()
    blocks=schedule(stage)['updates']
    contract=settings(stage)
    needed=[]
    for mode in modes:
        for seed in seedlist:
            p=file(stage,mode,seed)
            if p.exists():
                assert read(p)['spec']['config']==contract
                assert read(p)['digest']==digest(read(p)['rows'])
            else:needed.append((mode,seed))
    if not needed:return
    path=CACHE/'choice'/('adapt_'+stage)
    path.mkdir(parents=True,exist_ok=True)
    with (path/'training.lock').open('a+') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        # Physical 0,1 only. The launcher maps these to logical 2,3 and verifies the UUID before loading.
        hardware(physical)
        llm=Model(path/'learner.sqlite',physical)
        try:
            llm.model.requires_grad_(False)
            inputs={};ref={};jobs={}
            for s in (*phases(stage),stage):
                hidden=features(s)
                ref.update(reference(llm,s,hidden))
                prompt,mapping=examples(s)
                assert not set(prompt).intersection(jobs)
                inputs.update(hidden)
                jobs.update(prompt)
            assert set(inputs)==set(jobs)==set(ref)
            for mode,seed in needed:
                for k,group in enumerate(blocks):
                    optimize(llm,inputs,ref,jobs,group,stage,mode,seed,k,contract)
                select(llm,inputs,ref,stage,mode,seed,blocks,mapping,contract)
                gc.collect()
                torch.cuda.empty_cache()
        finally:llm.close()


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=('cal','review'))
    parser.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    parser.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=list(SEEDS))
    parser.add_argument('--physical',type=int,choices=(0,1),required=True)
    args=parser.parse_args()
    run(args.stage,args.modes,args.seeds,args.physical)
