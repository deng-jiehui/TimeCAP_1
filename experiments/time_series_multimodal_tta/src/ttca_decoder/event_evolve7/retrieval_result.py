"""Freeze both development slices before a single comparison. No route to targets outside the fit partition."""
from retrieval_analysis import *
from retrieval_infer import verify_training,design as training_design,ensure,families,previous
from zipfile import ZipFile
import retrieval_eval as eval_engine

MIMIC=RUN/"comparison/synthetic.json"
PREFLIGHT=RUN/"comparison/dry_run.json"
CONTRACT=("retrieval_eval","retrieval_analysis","retrieval_result")


def comparisons():
    return {s:dict(arms=names(s),count=len(names(s)),pairs=paired(s),main=primary(s))for s in TARGETS}


def version():
    return dict(code={k:sha(HERE/(k+".py")) for k in CONTRACT},training=training_design(),
            settings=comparisons(),base=sha(MARK),new_documents=sha(EXTRA_NOTE),scope=list(scope()),
            decoder_seed=SEED,train_seeds=SEEDS,budget=1,blocks=BLOCKS,reps=REPS,temperature=0,top_p=1,tokens=LIMIT,
            primary_policy="Two rounds, genuine outcome preferences, a new lead per origin on second pass. "
             "One article or record. Use exactly the same posterior estimator as in training. Frozen clip and scale.",
            validation="Practice retains the 107 historical development positions. Later uses 114 previous fit positions. "
              "Not a new holdout evaluation. No pooling or tuning. Paired by tasks and calendar dates including failures.")


def configuration():
    v=dict(protocol=version(),check=sha(PREFLIGHT),trained={s:sha(weights_ready(s))for s in EPOCHS},
             learned=experience(),outcomes={s:sha(preference_file(s)) for s in EPOCHS})
    if not PLAN.exists():
        for s in EPOCHS:verify_training(s)
        assert read(PREFLIGHT)["protocol"]==digest(version())
        assert not SEAL.exists() and not FINAL.exists()
        publish(PLAN,dict(spec=v,utc=utc()))
    assert digest(read(PLAN)["spec"])==digest(v)
    return sha(PLAN)


def identifiers():
    for s in TARGETS:
        for t in TASKS:
            ix=phases(t,s)
            assert ix==list(range(min(ix),max(ix)+1))
            np.testing.assert_array_equal(prefix(baseline.get_input(t),"ids",max(ix)+1).ravel()[ix],data(t,s)["ids"])
            if s=="later":
                assert min(ix)==split(t)[0] and len(ix)==length(t)
            else:assert all(i in index(t,"learn") for i in ix)


def practice_run(s,offset=0):
    records=[]
    values={}
    for t,i in queries(s):
        q=auto(t,data(t,s),i)
        records.extend(lead(t,s,i,"auto",q,"","search"))
        records.append(rowmeta(t,s,i,"historical",q,"","search"))
        block=[BASIC]+[new_tag(k,b)for k in routes(s) if k in LEARNED for b in SEEDS]
        for index_,tag in enumerate(block):
            status=("invalid","stop","search","search")[(i+index_+offset)%4]
            request=q if status=="search" else ""
            if tag==BASIC or tag.split("_")[0]==PRIZE:
                records.extend(lead(t,s,i,tag,request,"development",status))
            else:records.append(rowmeta(t,s,i,tag,request,"development",status))
    for r in records:
        keys={}
        for k,(message,n) in unit_jobs(r):
            h=Model.key(message,n)
            if n:
                g=np.random.default_rng(int(h[:12],16)).random(n)+.01
                v=(g/g.sum()).tolist()
            else:v="NONE"
            values[h]=v
            keys[k]=h
        r["keys"]=keys
    payload=lookup(s,records)
    bank={t:assemble(t,s,payload,values) for t in TASKS}
    return bank,records,values


def simulate(dummy=True):
    assert not FINAL.exists()
    start=monotonic()
    checked("archive")
    verify_appendix()
    identifiers()
    path=PREFLIGHT if dummy else MIMIC
    if path.is_file():
        assert read(path)["protocol"]==digest(version())
        return
    tables={}
    for s in TARGETS:
        if dummy:bank,records,values=practice_run(s)
        else:bank,records,values=verified(s),confirm(s)["rows"],all_replies(s)
        for t,v in bank.items():consistency(t,s,v)
        truth={t:np.arange(len(phases(t,s)))%len(SPEC[t]["classes"])for t in TASKS}
        truth[TASKS[-1]][:]=0
        out=evaluate(s,bank,truth,records,values,41)
        tables[s]={k:len(rows)for k,rows in out.items()}
        print(utc(),s,tables[s],flush=True)
    publish(path,dict(protocol=digest(version()),frozen=None if dummy else sha(SEAL),simulation=True,tables=tables,
               seconds=monotonic()-start,utc=utc()))


def origin(s):
    return dict(spec=configuration(),leads=sha(SELECTED/s/"complete.json"),input=sha(rawfile(s)),
               outputs={mode:sha(jobfile(s,mode))for mode in JOBS},vectors=sha(manifest(s)))


@lru_cache(maxsize=2)
def verified(s):
    meta=read(SEAL)
    assert meta["spec"]==configuration() and meta["inputs"][s]==origin(s)
    bank={}
    for t,h in meta["outputs"][s].items():
        file=SEAL.parent/(s+"_"+t+".npz")
        assert sha(file)==h
        with np.load(file,allow_pickle=False)as arrays:bank[t]=dict(arrays)
        consistency(t,s,bank[t])
    assert tuple(bank)==tuple(TASKS)
    return bank


def freeze():
    if not SEAL.exists():
        assert not FINAL.exists()
        start=monotonic()
        token=configuration()
        identifiers()
        inputs={}
        outputs={}
        for s in TARGETS:
            for tag in families(s):ensure(s,tag)
            checked(s)
            inputs[s]=origin(s)
            rows=confirm(s)["rows"]
            expected=final_rows(s)
            assert [{k:v for k,v in r.items()if k!="keys"}for r in rows]==expected
            groups=lookup(s,rows)
            values=all_replies(s)
            outputs[s]={}
            for t in TASKS:
                z=assemble(t,s,groups,values)
                consistency(t,s,z)
                outputs[s][t]=save_npz(SEAL.parent/(s+"_"+t+".npz"),**z)
                print(utc(),"frozen",s,t,len(z["ids"]),flush=True)
        publish(SEAL,dict(spec=token,inputs=inputs,outputs=outputs,utc=utc(),seconds=monotonic()-start,
                       comparison_labels=False,paper_labels=False))
    return {s:len(verified(s))for s in TARGETS}


def load_outcomes(t,s):
    # Seek to the requested range, not a prefix containing intervening historical reviews.
    assert SEAL.exists() and not FINAL.exists() and read(MIMIC)["frozen"]==sha(SEAL)
    ix=phases(t,s)
    assert ix==list(range(min(ix),max(ix)+1))
    assert max(ix)<split(t)[0]+length(t)
    with ZipFile(baseline.get_input(t))as archive,archive.open("train_y.npy")as f:
        assert np.lib.format.read_magic(f)==(1,0)
        (n,),_,dtype=np.lib.format.read_array_header_1_0(f)
        assert max(ix)<n and dtype==np.int64
        f.seek(f.tell()+dtype.itemsize*min(ix))
        y=np.frombuffer(f.read(dtype.itemsize*len(ix)),dtype=dtype).copy()
    assert len(y)==len(ix) and set(y)<=set(range(len(SPEC[t]["classes"])))
    return y


def checks():
    receipt=read(FINAL)
    assert receipt["design"]==configuration() and receipt["predictions"]==sha(SEAL)
    assert receipt["simulation"]==sha(MIMIC) and receipt["missing"]==0
    for s,files in receipt["files"].items():
        assert sum(len(v["ids"])for v in verified(s).values())==receipt["counts"][s]
        for k,h in files.items():assert sha(FINAL.parent/s/k)==h
    return receipt


def assess():
    if FINAL.exists():return checks()
    start=monotonic()
    version_=configuration()
    mimic=read(MIMIC)
    assert mimic["protocol"]==digest(version()) and mimic["frozen"]==sha(SEAL)
    counts={}
    result={}
    for s in TARGETS:verified(s)
    for s in TARGETS:
        folder=FINAL.parent/s
        marker=folder/"receipt.json"
        folder.mkdir(exist_ok=True,parents=True)
        counts[s]=sum(len(phases(t,s)) for t in TASKS)
        if not marker.exists():
            rows=confirm(s)["rows"]
            values=all_replies(s)
            truth={t:load_outcomes(t,s)for t in TASKS}
            out=evaluate(s,verified(s),truth,rows,values,REPS)
            assert {k:len(v)for k,v in out.items()}==mimic["tables"][s]
            hashes={k+".csv":table(folder/(k+".csv"),v)for k,v in out.items()}
            publish(marker,dict(design=version_,frozen=sha(SEAL),files=hashes,utc=utc(),elapsed=monotonic()-start))
        saved=read(marker)
        assert saved["design"]==version_ and saved["frozen"]==sha(SEAL)
        result[s]=dict(saved["files"],**{"receipt.json":sha(marker)})
    publish(FINAL,dict(design=version_,predictions=sha(SEAL),simulation=sha(MIMIC),files=result,counts=counts,
                missing=0,utc=utc(),seconds=monotonic()-start,seed=SEED,training_seeds=SEEDS,blocks=BLOCKS,reps=REPS,
                scope=list(scope()),prior_training_only=True,independent_replication=False,endpoint_answers=False))
    return checks()


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("action",choices=("dry","lock","freeze","simulate","assess","verify"))
    opt=cli.parse_args()
    FINAL.parent.mkdir(parents=True,exist_ok=True)
    with (RUN/"scoring.lock").open("a+") as handle:
        flock(handle,LOCK_EX|LOCK_NB)
        if opt.action=="dry":simulate()
        if opt.action=="lock":print(configuration())
        if opt.action=="freeze":print(freeze())
        if opt.action=="simulate":simulate(False)
        if opt.action=="assess":print(assess()["counts"])
        if opt.action=="verify":print(checks()["counts"])
