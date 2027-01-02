"""Immutable A/B evaluations with two prompt orders. Share forward passes across training interventions."""
from value_actionfit import (Path,sha,read,digest,publish,SEED,SEEDS,utc,monotonic,np,SYSTEM,LIMIT,REVISION,
        STORE,MODELS,WEIGHTS,torch,write_tensor,load,Model,hardware,flock,LOCK_EX,LOCK_NB,ExitStack,
        score,sanity,fit,trained,record,note,PARAMS,RAW,TRAIN,CLOSE,STAGES,GAIN,PERMUTE,FIX)
from value_actionencode import pack,BATCH,verify,LETTERS
import value_actionfit,value_actionencode,value_actioncredit,query_lora

FILES=[Path(v.__file__)for v in (value_actionfit,value_actionencode,value_actioncredit,query_lora)]


def indices(groups):
    values={};ids={}
    for s in STAGES:
        rows=[]
        for pair in groups[s]:
            assert len(pair)==2
            keys=[]
            for prompt in pair:
                key=Model.key(prompt,len(LETTERS))
                assert values.setdefault(key,prompt)==prompt
                keys.append(key)
            assert len(set(keys))==2
            rows.append(keys)
        ids[s]=rows
    order=sorted(values,key=lambda k:(len(values[k]),k))
    return [(k,values[k])for k in order],ids


class Store:
    def __init__(self,mode,definition,manifest):
        assert mode.isidentifier()and mode not in value_actionencode.MODES
        self.mode=mode
        self.stamp=manifest
        self.root=STORE/mode
        self.defs=dict(mode=mode,encoder=sha(Path(value_actionencode.__file__)),
            lora=sha(Path(query_lora.__file__)),revision=REVISION,seed=SEED,seeds=list(SEEDS),
            system=digest(SYSTEM),batch=BATCH,temperature=0.,top_p=1.,max_tokens=LIMIT,
            decision='A or B without generation, both orders',labels=list(LETTERS),
            request=definition,store=sha(Path(__file__)))

    def ready(self):
        v=read(self.stamp)
        assert v['spec']==self.defs
        for k,h in v['blocks'].items():assert sha(self.root/(k+'.pt'))==h
        return v

    def capture(self,stream,physical):
        tic=monotonic()
        if self.stamp.exists():self.ready();return
        order,keys=indices(stream)
        self.root.mkdir(parents=True,exist_ok=True)
        model=None;count=0;files={};tokens=0;name=None
        print(utc(),self.mode,len(order),'unique',flush=True)
        with ExitStack()as env:
            lock=env.enter_context((self.root/'active.lock').open('a+'))
            flock(lock,LOCK_EX|LOCK_NB)
            for i in range(0,len(order),BATCH):
                items=order[i:i+BATCH]
                selected=[k for k,v in items]
                block_key=digest([self.defs,selected])
                path=self.root/(block_key+'.pt')
                if path.exists():d=load(path)
                else:
                    if model is None:
                        # ustc only: physical 0 / 1 -> logical 2 / 3. Verify visible RTX 3090 first.
                        hardware(physical)
                        model=Model(self.root/'active.sqlite',physical)
                        env.callback(model.close);model.model.requires_grad_(False);name=model.device
                    d=pack(model,[v for k,v in items])|dict(keys=selected)
                    verify(d,selected);write_tensor(path,d)
                    count+=len(selected)
                verify(d,selected)
                files[block_key]=sha(path);tokens+=int(d['tokens'].sum())
                end=i+len(items)
                if i%(32*BATCH)==0 or end==len(order):
                    print(utc(),self.mode,end,'of',len(order),'new',count,'seconds',round(monotonic()-tic,1),flush=True)
        publish(self.stamp,dict(spec=self.defs,blocks=files,index=keys,count=len(order),added=count,
                  tokens=tokens,device=name,seconds=monotonic()-tic,utc=utc()))

    def tensors(self):
        v=self.ready();samples={};vectors={}
        for key in v['blocks']:
            d=load(self.root/(key+'.pt'));verify(d,d['keys'])
            for i,name in enumerate(d['keys']):
                assert name not in vectors
                vectors[name]={k:d[k][i]for k in ('x','u','base')}
        assert len(vectors)==v['count']
        for s in STAGES:
            keys=[q for row in v['index'][s]for q in row]
            samples[s]={k:torch.stack([vectors[q][k]for q in keys])for k in ('x','u','base')}
        return samples

    def spec(self,plans,returns,objectives):
        return dict(engine=sha(Path(__file__)),request=self.defs,source=sha(self.stamp),params=PARAMS,
            plans=digest(plans),targets=digest(returns),tasks=list(objectives),components=[sha(p)for p in FILES])

    def train(self,plans,returns,objectives,physical):
        mode=self.mode;flag=note(mode)
        if flag.exists():self.scores(plans,returns,objectives);return
        start=monotonic()
        config=self.spec(plans,returns,objectives)
        bank=self.tensors()
        assert bank[TRAIN]['x'].shape[0]==2*len(returns)
        assert sorted(i for d in plans for i in d['forecast'])==list(range(len(bank[CLOSE]['x'])//2))
        root=WEIGHTS/mode;root.mkdir(exist_ok=True,parents=True)
        with ExitStack()as stack:
            lock=stack.enter_context((root/'active.lock').open('a+'));flock(lock,LOCK_EX|LOCK_NB)
            # ustc physical GPU 0/1 maps to logical CUDA 2/3. Verify physical and visible device.
            hardware(physical);llm=Model(root/'model.sqlite',physical)
            stack.callback(llm.close)
            net=llm.model;net.requires_grad_(False)
            weight=net.lm_head.weight.detach()[llm.codes[:2]].float().clone()
            u={s:{k:t.to(weight.device)for k,t in q.items()}for s,q in bank.items()}
            audit={s:sanity(net,weight,d)for s,d in u.items()}
            original={s:score(net,weight,d).detach()for s,d in u.items()}
            files={}
            for d in plans:
                for objective in objectives:
                    for seed in SEEDS:
                        fit(llm,weight,mode,objective,seed,d,config,u,returns,original)
                        path=record(mode,objective,seed,d['cut'])
                        files[path.name]=sha(path)
            publish(flag,dict(spec=config,files=files,original=original[CLOSE].cpu().tolist(),
                    sanity=audit,seconds=monotonic()-start,utc=utc(),device=llm.device))

    def scores(self,plans,returns,objectives):
        mode=self.mode
        cfg=self.spec(plans,returns,objectives)
        v=read(note(mode))
        assert cfg==v['spec']
        raw=np.array(v['original']);files={}
        output={RAW:np.broadcast_to(raw,(len(SEEDS),*raw.shape))}
        for k in objectives:
            scores=np.full(output[RAW].shape,np.nan)
            for i,seed in enumerate(SEEDS):
                for d in plans:
                    cut=d['cut']
                    m=trained(mode,k,seed,cut,cfg)
                    assert m['last']<cut
                    scores[i,d['forecast']]=m['scores']
                    path=record(mode,k,seed,cut)
                    files[path.name]=sha(path)
            assert np.isfinite(scores).all()
            output[k]=scores
        assert files==v['files']
        return output
