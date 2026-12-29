"""The supplemental 2x2 contrast shares the very same read of retained historical training outcomes."""
from topic_read import *
import retrieval_result as core
import evaluate_free as ev
from scores import correct_test
from retrieval_analysis import fs

DEST=FACTOR/"analysis"
RECEIPT=DEST/"complete.json"
DRY=DEST/"simulation.json"
BL=core.BLOCKS


def extra(phase,dummy=False):
    assert phase==S
    groups={}
    if not dummy:freeze_extra()
    for t in TASKS:
        z=data(t,S)
        if dummy:
            p=np.stack([z["p"],z["p"][:,:,::-1],np.roll(z["p"],1,axis=-1)])
            shape=p.shape[:-1]
            groups[t]=dict(p=p,pred=p.argmax(-1),replies=np.full(shape,"simulation"),docs=np.full(shape,""),
                          slot=np.full(shape,-1),arms=NEW,seeds=SEEDS,ids=z["ids"])
        else:
            with np.load(FACTOR/(t+".npz"),allow_pickle=False) as a:groups[t]=dict(a)
        x=groups[t]
        np.testing.assert_array_equal(x["ids"],z["ids"])
        assert tuple(x["arms"])==NEW and tuple(x["seeds"])==tuple(SEEDS)
    return groups


def append_out(out,t,block,summary):
    panel,individual,correct=summary
    with patch.multiple(ev,ARMS=FACETS,PRIMARY=PRINCIPAL,PAIRS=PAIRED,VARIANTS=("fixed",)):
        ev.record(out,t,block,panel,individual,correct)
    base,full_,head,suffix=(panel[:,FACETS.index(k),0] for k in (BASIC,PRIZE,TOPIC,TERMS))
    for name,v in (("topic",((head-base)+(full_-suffix))/2),("terms",((suffix-base)+(full_-head))/2),
                   ("interaction",full_-head-suffix+base)):
        lo,hi,valid=ev.bounds(v)
        adj_lo,adj_hi,_=ev.bounds(v,3)
        out["factorial"].append(dict(task=t,block=block,n=correct.shape[1],effect=name,f1=float(v[0]),
                    low=lo,high=hi,adjusted_low=adj_lo,adjusted_high=adj_hi,valid=valid))


def audit(out,original,extended,truth):
    # Keep identities, per-seed probability changes, vote corrections, abstentions and null searches.
    for t in TASKS:
        orig=original[t];ex=extended[t]
        labels=truth[t]
        lookup_={a:(orig,j)for j,a in enumerate(orig["arms"])}
        lookup_.update({a:(ex,j)for j,a in enumerate(ex["arms"])})
        def series_(a,k):
            z,j=lookup_[a]
            return z[k][j]
        pred={a:vote(series_(a,"pred"),orig["p"].shape[-1])for a in FACETS}
        for a,b in PAIRED:
            d=(series_(a,"docs")!=series_(b,"docs"))
            slot=(series_(a,"slot")!=series_(b,"slot"))
            p=(series_(a,"p")!=series_(b,"p")).any(-1)
            out["movements"].append(dict(task=t,left=a,right=b,n=len(labels),assigned=d.size,missing=0,
                    different_documents=d.sum(),different_passages=(d|slot).sum(),probabilities=p.sum(),
                    changed=(series_(a,"pred")!=series_(b,"pred")).sum(),votes=(pred[a]!=pred[b]).sum(),
                    **correct_test(pred[a]==labels,pred[b]==labels)))
        for a in NEW:
            for j,seed in enumerate(SEEDS):
                for i,uid in enumerate(orig["ids"]):
                    pred_=series_(a,"pred")[j,i]
                    ref=series_("regular","pred")[j,i]
                    reason=series_(a,"replies")[j,i]
                    moved=not np.array_equal(series_(a,"p")[j,i],series_("regular","p")[j,i])
                    assert reason=="simulation" or moved==(reason=="updated")
                    out["cases"].append(dict(task=t,id=uid,arm=a,seed=seed,reason=reason,updated=moved,
                        doc=series_(a,"docs")[j,i],slot=series_(a,"slot")[j,i],original=ref,action=pred_,
                        correction=int(pred_==labels[i])-int(ref==labels[i]),vote=pred[a][i],
                        vote_versus_regular=int(pred[a][i]==labels[i])-int(pred["regular"][i]==labels[i])))


def joint(original_call,bank,truth,records,values,reps,extended):
    # Keep the main computation intact. Reuse its exact calendar weights and already computed predictions
    # for all reference arms. Only the additional interventions require extra scores.
    out=defaultdict(list)
    audit(out,bank,extended,truth)
    parts={}
    original_estimate=ev.estimates
    calls=[]
    def simultaneous(z,y,w):
        k=len(calls)
        t=TASKS[k%len(TASKS)]
        block=BL[k//len(TASKS)]
        calls.append((block,t))
        assert z is bank[t] and y is truth[t]
        np.testing.assert_array_equal(z["ids"],extended[t]["ids"])
        ref=original_estimate(z,y,w)
        new=original_estimate(extended[t],y,w)
        use=[list(z["arms"]).index(a)for a in FACETS if a not in NEW]
        sub=[ref[0][:,use],ref[1][use],ref[2][use]]
        entries=tuple(np.concatenate([sub[i],new[i]],axis=j)for i,j in enumerate((1,0,0)))
        parts[t]=entries
        append_out(out,t,block,entries)
        if len(parts)==len(TASKS):
            for name,tasks in (("equal7",TASKS),("screened",scope())):
                first,second,third=zip(*(parts[u]for u in tasks),strict=True)
                append_out(out,name,block,(np.mean(first,axis=0),np.mean(second,axis=0),np.concatenate(third,axis=1)))
            parts.clear()
        return ref
    with patch.object(ev,"estimates",simultaneous):
        regular=original_call(S,bank,truth,records,values,reps)
    assert len(calls)==len(BL)*len(TASKS)
    assert sum(int(r["primary"])for r in out["paired"])==len(PRINCIPAL)
    assert len(out["cases"])==sum(len(a)for a in truth.values())*len(NEW)*len(SEEDS)
    # All shared rows must be identical to the original protocol, including intervals and undefined metrics.
    match={(r["task"],r["arm"]):r for r in regular["metrics"]}
    for r in out["metrics"]:
        if r["arm"] not in NEW:assert r==match[r["task"],r["arm"]]
    return regular,out


def fake_y():
    y={t:np.arange(len(phases(t,S)))%len(SPEC[t]["classes"]) for t in TASKS}
    y[TASKS[-1]][:]=0
    return y


def simulate(dummy):
    start=monotonic()
    if dummy:
        checked("archive")
        verify_appendix()
        bank,records,values=core.practice_run(S)
    else:
        if DRY.exists():return read(DRY)["outputs"]
        assert not FINAL.exists() and read(core.MIMIC)["frozen"]==sha(SEAL)
        bank,records,values=core.verified(S),confirm(S)["rows"],all_replies(S)
    _,result=joint(core.evaluate,bank,fake_y(),records,values,41,extra(S,dummy))
    shapes={k:len(v)for k,v in result.items()}
    if not dummy:
        publish(DRY,dict(outputs=shapes,scope=sha(CLOSED),design=sha(CONTRACT_TOPIC),utc=utc(),seconds=monotonic()-start))
    return shapes


def checks():
    receipt=core.checks()
    frozen=freeze_extra()
    extra_note=read(RECEIPT)
    assert extra_note["simulation"]==sha(DRY) and read(DRY)["scope"]==sha(CLOSED)
    assert extra_note["predictions"]==sha(CLOSED) and frozen["parent"]==receipt["predictions"]
    for k,h in extra_note["files"].items():assert sha(DEST/k)==h
    assert not receipt["endpoint_answers"]
    return dict(cases=receipt["counts"],extra_arms=NEW,paired=len(PAIRED),primary=PRINCIPAL)


def once():
    if FINAL.exists():return checks()
    start=monotonic()
    assert read(DRY)["scope"]==sha(CLOSED) and read(DRY)["design"]==plan()
    extended=extra(S)
    main=core.evaluate
    def combined(s,bank,truth,records,values,reps):
        if s!=S:return main(s,bank,truth,records,values,reps)
        ordinary,tables=joint(main,bank,truth,records,values,reps,extended)
        assert {k:len(v)for k,v in tables.items()}==read(DRY)["outputs"]
        files={k+".csv":table(DEST/(k+".csv"),v)for k,v in tables.items()}
        if not RECEIPT.exists():
            publish(RECEIPT,dict(files=files,predictions=sha(CLOSED),simulation=sha(DRY),utc=utc(),
                        seconds=monotonic()-start,scope=scope(),n=read(CONTRACT_TOPIC)["spec"]["cases"]))
        else:assert read(RECEIPT)["files"]==files
        return ordinary
    with patch.object(core,"evaluate",combined):core.assess()
    return checks()


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("job",choices=("dry","simulate","assess","verify"))
    opt=cli.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    with (RUN/"scoring.lock").open("a+")as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        if opt.job in ("simulate","dry"):print(simulate(opt.job=="dry"))
        if opt.job=="assess":print(once())
        if opt.job=="verify":print(checks())
