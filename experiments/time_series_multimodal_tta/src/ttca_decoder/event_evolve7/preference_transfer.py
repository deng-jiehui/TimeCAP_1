"""Can a first-round update improve the relative likelihood of unseen, better second-round questions?
Use the frozen ordinary three-query exploration only. No matter which action was deployed, compare the same pairs.
"""
from retrieval_train import *
from scores import time_blocks
from check_free import BLOCKS,REPS
from study_config import CLOCK as CALENDAR

OUT=RUN/"preference_transfer"
RULE=OUT/"rule.json"
DONE=OUT/"complete.json"
PHASE="second"
ROOT_POLICY="first"
UNCHANGED="untrained"


def register():
    spec=dict(program=sha(Path(__file__)),train=sha(weights_ready(ROOT_POLICY)),candidate_plan=sha(BALLOTS),
         questions=sha(LEADS/PHASE/"complete.json"),seed=SEED,seeds=list(SEEDS),models=list(BOTH),
         phase=PHASE,role="Diagnostic before the second feedback update, never a deployment or a selection rule. "
            "All three baseline investigations from each eligible second-round training time; "
            "use the ordinary preference on actual evidence or outcome. No review, no test. "
            "Use frozen first-round weights only with precomputed second-round features. "
            "Give credit 1 for positive log probability margin, 0 for negative and 1/2 for a tie. "
            "Relative credit uses the improvement over the unadapted 9B. Score separately for entire query "
            "and through its first bar including the separator. Keep abstention in both views.",
         blocks=list(BLOCKS),draws=REPS)
    if not RULE.exists():
        assert not preference_file(PHASE).exists()and not PLAN.exists()
        publish(RULE,dict(spec=spec,utc=utc()))
    assert read(RULE)["spec"]==spec
    return sha(RULE)


def measurements(model,items,adapter,sizes):
    net=model.model
    def cat(k):return torch.cat([f[k] for f in items]).to(net.lm_head.weight.device)
    hidden=apply_update(cat("u"),cat("x"),adapter)
    original=probability(net,hidden,cat("y"))
    parts=original.split([len(x["y"]) for x in items])
    return [dict(complete=float(a.mean()),topic=float(a[:m].mean()))for a,m in zip(parts,sizes,strict=True)]


def stop_at(model,y):
    out=[]
    for token in y.tolist():
        out.append(model.tok.decode([token],skip_special_tokens=False))
        if "|"in out[-1]:return len(out)
    assert model.tok.decode(y,skip_special_tokens=True).strip()=="STOP"
    return len(y)


def compare(model):
    jobs,groups=training_set(PHASE)
    source=weights_ready(PHASE).parent/"features.json"
    assert sha(source)==read(weights_ready(PHASE))["features"]
    features=capture_saved(model,PHASE,jobs)
    pairs,sequence=groups[FIXED,SEEDS[0]]
    assert all(groups[FIXED,s]==(pairs,sequence)for s in SEEDS)
    ordinary=pair_for(PHASE,FIXED,SEEDS[0])
    assert [r["objective"]for r in ordinary]==sequence
    keys=sorted({k for group in pairs for k in group})
    size={k:stop_at(model,features[k]["y"])for k in keys}
    bases={}
    rows=[]
    for method in (UNCHANGED,*BOTH):
        for seed in (SEEDS if method!=UNCHANGED else [None]):
            adapter=None if seed is None else load_adapter(model.model,checkpoint(ROOT_POLICY,method,seed)).eval()
            all_scores={}
            with torch.no_grad():
                for i in range(0,len(keys),BATCH*2):
                    group=keys[i:i+BATCH*2]
                    scores=measurements(model,[features[k]for k in group],adapter,[size[k]for k in group])
                    all_scores.update(dict(zip(group,scores,strict=True)))
            for (x,y),record in zip(pairs,ordinary,strict=True):
                q=prompt(record["task"],PHASE,record["i"])
                assert (jobs[x],jobs[y])==((q,record["preferred"]),(q,record["rejected"]))
                for view in ("complete","topic"):
                    margin=all_scores[x][view]-all_scores[y][view]
                    if seed is None:bases[x,y,view]=margin;continue
                    ref=bases[x,y,view]
                    gain=margin-ref
                    rows.append(dict(task=record["task"],id=record["id"],i=record["i"],model=method,
                        seed=seed,view=view,positive=record["positive"],negative=record["negative"],
                        objective=record["objective"],difference=record["gap"],original=ref,margin=margin,
                        advantage=gain,credit=float(margin>0)+.5*(margin==0),before=float(ref>0)+.5*(ref==0),
                        moved=float(gain>0)+.5*(gain==0)))
            del adapter
            print(utc(),method,seed,len(keys),flush=True)
    return rows


def summarise(rows):
    cal={t:data(t,PHASE)["dates"].tolist()for t in TASKS}
    draws={b:time_blocks(cal,CALENDAR,b,REPS)for b in BLOCKS}
    out=[]
    for view in ("complete","topic"):
        for objective in ("impact","relevance"):
            for model in BOTH:
                group=[r for r in rows if r["view"]==view and r["objective"]==objective and r["model"]==model]
                origins=sorted({(v["task"],v["i"])for v in group})
                if objective=="impact":assert all(t in scope()for t,_ in origins)
                assert len(origins)*len(SEEDS)==len(group) and origins
                for block in BLOCKS:
                    weights=np.stack([draws[block][t][:,i]for t,i in origins],axis=1)
                    den=weights.sum(1);valid=den>0
                    prob=weights[valid]/den[valid,None]
                    entry=dict(model=model,view=view,objective=objective,n=len(origins),block=block,
                          valid=int(valid.sum())-1,stop=sum(v["positive"]=="abstain"for v in group)//len(SEEDS))
                    metrics={}
                    for fld in ("before","credit","moved","advantage"):
                        arr=np.array([[v[fld]for v in group if (v["task"],v["i"])==item]for item in origins])
                        assert arr.shape==(len(origins),len(SEEDS))
                        metrics[fld]=arr
                    metrics["change"]=metrics["credit"]-metrics["before"]
                    for k,a in metrics.items():
                        vals=prob@a.mean(1)
                        lo,hi=np.quantile(vals[1:],[.025,.975])
                        entry.update({k:float(vals[0]),k+"_sd":float(a.mean(0).std(ddof=1)),
                            k+"_lo":float(lo),k+"_hi":float(hi)})
                    out.append(entry)
    return out


def run(physical):
    rule=register()
    verify_training(ROOT_POLICY)
    verify_training(PHASE)
    if not DONE.exists():
        t0=monotonic()
        # Load the frozen 9B down projection and output head on an allowed and idle RTX 3090.
        # No prompt generation. All trunk states are read from the original training cache.
        hardware(physical)
        model=Model(OUT/"no_generation.sqlite",physical)
        model.model.requires_grad_(False)
        try:rows=compare(model)
        finally:model.close()
        summary=summarise(rows)
        publish(DONE,dict(design=rule,measurements=table(OUT/"pairs.csv",rows),
            aggregate=table(OUT/"summary.csv",summary),inputs=sha(preference_file(PHASE)),
            cache=sha(weights_ready(PHASE).parent/"features.json"),utc=utc(),seconds=monotonic()-t0,
            device=model.device,generated=0,labels="training assignment preferences only"))
    meta=read(DONE)
    assert meta["design"]==rule and meta["inputs"]==sha(preference_file(PHASE))
    assert meta["measurements"]==sha(OUT/"pairs.csv")and meta["aggregate"]==sha(OUT/"summary.csv")
    return meta["seconds"]


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("job",choices=("design","probe","verify"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    opt=cli.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"probe.lock").open("a+")as handle:
        flock(handle,LOCK_EX|LOCK_NB)
        if opt.job=="design":print(register())
        else:
            if opt.job=="verify":assert DONE.exists()
            print(run(opt.physical))
