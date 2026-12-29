"""Two chronological rounds of pairwise preference updates to the last 9B MLP projection."""
from query_lora import *
from inference import weights
from time import monotonic

FEATURE_DIR=EXTERNAL/"last_layer"
PROGRAMS=("news_setup","news_download","news_health","news_editions","news_print","news_proof","news_corpus",
          "news_writer","news_vectors","news_rank","news_reader","retrieval_credit","query_lora",
          "retrieval_train","retrieval_infer")


def design():
    trial=dict(code={f:sha(HERE/(f+".py"))for f in PROGRAMS},launch=sha(HERE/"run.sh"),
        requirements=sha(HERE/"requirements.txt"),base=sha(MARK),catalogue=sha(LIB),supplement=sha(EXTRA_NOTE),
        qualified=list(scope()),hyper=HYPER,seed=SEED,train_seeds=list(SEEDS),model=REVISION,
        weights=weights(),temperature=0,top_p=1,max_new_tokens=LIMIT,
        response=dict(scale=STRENGTH,cap=LOSS_CAP),
        stages=list(PERIODS),trainer=list(BOTH),final=list(DEPLOY),
        policy="Generate three unrestricted leads per training time. Give higher priority to queries that bring an "
          "answer with an exact extract. Only already resolved training dates in previously skill-screened tasks "
          "may also contribute a preference for the query with higher prior-to-posterior Brier reduction. "
          "Abstain in a comparison if all distinct alternatives caused harm. No pairs for wording changes only. "
          "First round fits three policies. Second round offline retains first-round impact weights and uses "
          "only the initial exploration. Online replaces one lead by what the first updated model would ask. "
          "The two alternative investigations and the count are matched. No posterior prediction parameters trained.",
        split=STRATEGY,comparisons="Keep every policy and seed. No choice of the best outcome or checkpoint.",
        provenance="Archive analysis, original training only. No labels from earlier held-out or paper tests.")
    if not BALLOTS.exists():
        assert not any(preference_file(s).exists()for s in EPOCHS)
        publish(BALLOTS,dict(spec=trial,utc=utc()))
    assert read(BALLOTS)["spec"]==trial
    return sha(BALLOTS)


def programs(s):return BOTH if s=="first" else DEPLOY


def starting(s,kind,seed):
    if s=="first":return None
    return checkpoint("first",PRIZE if kind==FIXED else kind,seed)


def training_set(s):
    book=feedback(s)["pairs"]
    groups={}
    all_jobs={}
    for kind in programs(s):
        for seed in SEEDS:
            contrasts_=pair_for(s,kind,seed,book)
            pairs=[]
            for row in contrasts_:
                assert row["stage"]==s
                q=prompt(row["task"],s,row["i"])
                positive,negative=row["preferred"],row["rejected"]
                keys=[]
                for text in (positive,negative):
                    h=digest([q,text])
                    all_jobs[h]=(q,text)
                    keys.append(h)
                assert keys[0]!=keys[1]
                pairs.append(keys)
            assert pairs  # Independent objectives can support the same pair.
            groups[kind,seed]=(pairs,[c["objective"]for c in contrasts_])
    return all_jobs,groups


def feature_key(s):
    return dict(s=s,design=sha(BALLOTS),feedback=sha(preference_file(s)))


def capture_saved(llm,s,jobs):
    # Store the two final-layer inputs once per question/answer, shared by all fits and all seeds.
    features={}
    folder=FEATURE_DIR/s
    folder.mkdir(exist_ok=True,parents=True)
    files={}
    start=monotonic()
    keys=sorted(jobs,key=lambda h:(len(jobs[h][0]),h))
    identity=feature_key(s)
    for j in range(0,len(keys),4):
        group=keys[j:j+4]
        path=folder/(digest([identity,group])+".pt")
        if not path.exists():
            saved=capture(llm,[jobs[h]for h in group])
            write_tensor(path,dict(zip(group,saved,strict=True)))
        files[path.name]=sha(path)
        item=torch.load(path,weights_only=True,map_location="cpu")
        assert list(item)==group
        for k,v in item.items():
            _,expected=representation(llm,*jobs[k])
            assert v["y"].tolist()==expected
            for fld in ("x","u"):
                assert len(v[fld])==len(expected) and torch.isfinite(v[fld]).all()
            assert set(v)=={"x","u","y"}
            features[k]=v
        if not j%40 or j+4>=len(keys):print(utc(),s,"features",len(features),"/",len(keys),flush=True)
    receipt_=weights_ready(s).parent/"features.json"
    entry=dict(identity=identity,keys=digest(keys),files=files)
    if not receipt_.exists():publish(receipt_,dict(info=entry,seconds=monotonic()-start,utc=utc()))
    assert read(receipt_)["info"]==entry
    return features


def fit(llm,s,policy,seed,pairs,order,features,jobs):
    target=checkpoint(s,policy,seed)
    note=target.with_suffix(".json")
    start=monotonic()
    initial=starting(s,policy,seed)
    spec=dict(phase=s,policy=policy,seed=seed,setup=feature_key(s),source=sha(initial)if initial else "",
         training=digest(pairs),groups=dict(Counter(order)),n=len(pairs),parameters=HYPER)
    if note.exists():
        v=read(note)
        assert v["spec"]==spec and v["weights"]==sha(target)
        return v
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    rng=np.random.default_rng(seed)
    net=llm.model
    assert not any(p.requires_grad for p in net.parameters())
    adapter=load_adapter(net,initial)
    params=list(adapter.parameters())
    count=sum(x.numel()for x in params)
    assert count==RANK*(net.config.hidden_size+net.config.intermediate_size)
    chosen=next(iter(jobs.values()))
    error=probe(llm,chosen,adapter)
    initial_weights={k:v.detach().clone()for k,v in adapter.state_dict().items()}
    opt=torch.optim.AdamW(params,lr=LR,weight_decay=HYPER["decay"])
    track=[]
    with torch.no_grad():
        ref={}
        for j in range(0,len(pairs),BATCH):
            batch=[k for pair in pairs[j:j+BATCH]for k in pair]
            vals=ll(net,[features[k] for k in batch],None)
            ref.update(dict(zip(batch,vals,strict=True)))
    for epoch in range(HYPER["epochs"]):
        schedule=rng.permutation(len(pairs))
        losses=[]
        for j in range(0,len(schedule),BATCH):
            batch=[k for a in schedule[j:j+BATCH]for k in pairs[a]]
            opt.zero_grad(set_to_none=True)
            score=ll(net,[features[k]for k in batch],adapter)
            reference=torch.stack([ref[k]for k in batch])
            loss=preference(score,reference)
            assert torch.isfinite(loss)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(params,HYPER["clip"],error_if_nonfinite=True)
            opt.step()
            losses.append([float(loss.detach()),float(norm)])
        with torch.no_grad():
            margins=[]
            for j in range(0,len(pairs),BATCH):
                batch=[k for pair in pairs[j:j+BATCH]for k in pair]
                after=ll(net,[features[k]for k in batch],adapter)
                step=(after-torch.stack([ref[k]for k in batch])).view(-1,2)
                margins.extend((step[:,0]-step[:,1]).cpu().tolist())
            assert np.isfinite(margins).all()
            track.append(dict(epoch=epoch+1,mean_loss=float(np.mean(losses,axis=0)[0]),
                 mean_grad=float(np.mean(losses,axis=0)[1]),mean_advantage=float(np.mean(margins)),
                 preferred=int((np.array(margins)>0).sum()),total=len(pairs)))
    movement=float(torch.sqrt(sum((v-initial_weights[k]).square().sum()for k,v in adapter.state_dict().items())))
    assert movement>0 and np.isfinite(movement)
    post=probe(llm,chosen,adapter)
    assert all(p.grad is None for p in net.parameters())
    checksum=write_tensor(target,{k:v.detach().cpu() for k,v in adapter.state_dict().items()})
    same=load_adapter(net,target)
    with torch.no_grad():
        for k,v in same.state_dict().items():torch.testing.assert_close(v,adapter.state_dict()[k],rtol=0,atol=0)
    publish(note,dict(spec=spec,weights=checksum,trainable=count,change=movement,initial_check=error,final_check=post,
          training=track,utc=utc(),elapsed=monotonic()-start,used_mib=int(torch.cuda.max_memory_allocated()/1024**2)))
    print(utc(),s,policy,seed,"pairs",len(pairs),"preferred",track[-1]["preferred"],
          "seconds",round(monotonic()-start,1),flush=True)
    return read(note)


def verify_training(s):
    saved=read(weights_ready(s))
    assert saved["plan"]==design() and saved["feedback"]==sha(preference_file(s))
    paths=[]
    for k in programs(s):
        for seed in SEEDS:
            f=checkpoint(s,k,seed)
            assert sha(f.with_suffix(".json"))==saved["outputs"][f.name]
            assert sha(f)==read(f.with_suffix(".json"))["weights"]
            paths.append(f.name)
    assert set(paths)==set(saved["outputs"])
    return saved


def train(s,device):
    if weights_ready(s).exists():return verify_training(s)
    started=monotonic()
    assert not PLAN.exists() and not SEAL.exists()
    version=design()
    if s=="second":verify_training("first")
    jobs,groups=training_set(s)
    print(utc(),s,"unique continuations",len(jobs),flush=True)
    folder=weights_ready(s).parent
    # Physical 0 or 1 maps to logical 2 or 3 on ustc. Base loader verifies UUID and card name before loading.
    hardware(device)
    llm=Model(folder/"training.sqlite",device)
    llm.model.requires_grad_(False)
    outputs={}
    try:
        features=capture_saved(llm,s,jobs)
        for (policy,seed),(pairs,order) in groups.items():
            fit(llm,s,policy,seed,pairs,order,features,jobs)
            file=checkpoint(s,policy,seed)
            outputs[file.name]=sha(file.with_suffix(".json"))
    finally:llm.close()
    publish(weights_ready(s),dict(plan=version,feedback=sha(preference_file(s)),outputs=outputs,device=llm.device,
         utc=utc(),seconds=monotonic()-started,features=sha(folder/"features.json")))
    return verify_training(s)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("stage",choices=(*EPOCHS,"design"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    args=cli.parse_args()
    if args.stage=="design":
        test();toy()
        print(design())
    else:
        folder=weights_ready(args.stage).parent
        folder.mkdir(parents=True,exist_ok=True)
        with (folder/"train.lock").open("a+")as f:
            flock(f,LOCK_EX|LOCK_NB)
            if args.physical is None:print(verify_training(args.stage)["seconds"])
            else:print(train(args.stage,args.physical)["seconds"])
