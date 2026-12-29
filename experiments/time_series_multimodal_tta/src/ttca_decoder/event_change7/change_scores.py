"""Freeze 60 policies without feedback. Forward subset of a past fitting period. One descriptive review only."""
from change_audit import *
import fact_scores as fs

CHECKED=FINISHED.parent/"synthetic.json"


def mock():
    # The mock ties equal inputs to identical arrays, including the original and reversed unchanged pairs.
    prob=defaultdict(dict)
    for t,i,mode,key,h in read(QUEST)["spec"]["mapping"]:
        size=3 if mode=="check" else len(SPEC[t]["classes"])
        rng=np.random.default_rng(int(h[:12],16))
        value=rng.random(size)+.01
        prob[t,i][mode,key]=value/value.sum()
    return prob


def diagnostics(bank,results,raw,truth,reps):
    lookup=read(CHECKS)["data"]["traces"]
    for t in TASKS:
        record_requests(results,t,lookup)
        evidence_tests(results,t,lookup,raw)
        detail(results,t,bank[t],truth[t])
    n=screen()["totals"]["forward"]
    assert len(results["requests"])==n*len(AGENTS)
    assert len(results["reads"])==n*len(NAMES)
    assert len(results["counterfactual"])==sum(read(CHECKS)["data"]["shape"].values())
    assert len({(x["task"],x["id"])for x in results["matched"]})==n
    with patch.multiple(fs,ARMS=NAMES,MAIN=MAIN,COMPARE=COMPARE,SCOPE=tuple(screen()["both"])):
        fs.aggregate(results,bank,truth,reps)
    for values in results.values():
        assert all(list(row)==list(values[0])for row in values)
    return {k:len(v) for k,v in results.items()}


def simulate(synthetic=True):
    assert not FINISHED.exists()
    start=monotonic()
    if synthetic:
        lookup=read(CHECKS)["data"]["traces"]
        raw=mock()
        bank={t:assemble(t,lookup,raw) for t in TASKS}
        for t in TASKS:validate_one(t,bank[t])
    else:
        if CHECKED.is_file():
            assert read(CHECKED)["sealed"]==sha(PREDICTION)
            return
        bank=verified_prediction()
        raw=response_data()
    dummy={t:np.arange(len(index(t,"forward")))%len(SPEC[t]["classes"]) for t in TASKS}
    dummy[TASKS[-1]][:]=0
    sizes=diagnostics(bank,defaultdict(list),raw,dummy,41)
    print(sizes,flush=True)
    if not synthetic:
        publish(CHECKED,dict(sealed=sha(PREDICTION),rows=sizes,dummy=True,seconds=monotonic()-start,utc=utc()))


def verify_scores():
    v=read(FINISHED)
    assert v["configuration"]==schema() and v["sealed"]==sha(PREDICTION)
    assert v["simulation"]==sha(CHECKED) and v["n"]==screen()["totals"]["forward"]
    assert v["missing"]==0 and v["arms"]==len(NAMES) and v["pairs"]==len(COMPARE)
    assert sha(PREFLIGHT.parent/"prior_measurements.csv")==v["early"]
    for name,h in v["files"].items():assert sha(FINISHED.parent/name)==h
    verified_prediction()
    return v


def assess():
    if FINISHED.exists():return verify_scores()
    start=monotonic()
    assert read(CHECKED)["dummy"] and read(CHECKED)["sealed"]==sha(PREDICTION)
    bank=verified_prediction()
    scores=defaultdict(list)
    raw=response_data()
    before=sha(PREFLIGHT.parent/"prior_measurements.csv")
    # This is the only routine with access to the inner development outcomes. Never loads a full data array.
    truth={}
    for t in TASKS:
        ix=index(t,"forward")
        assert ix[-1]+1==parts(t)[0] and max(index(t,"learn"))+2==min(ix)
        truth[t]=prefix(baseline.get_input(t),"train_y",ix[-1]+1).reshape(-1)[ix].astype(int)
    shapes=diagnostics(bank,scores,raw,truth,REPS)
    assert shapes==read(CHECKED)["rows"]
    files={k+".csv":table(FINISHED.parent/(k+".csv"),v)for k,v in scores.items()}
    publish(FINISHED,dict(files=files,configuration=sha(PACKAGE),sealed=sha(PREDICTION),simulation=sha(CHECKED),
           early=before,n=screen()["totals"]["forward"],missing=0,scope=screen()["both"],seed=SEED,seeds=SEEDS,
           arms=len(NAMES),pairs=len(COMPARE),primary=len(MAIN),blocks=BLOCKS,bootstrap=REPS,
           seconds=monotonic()-start,utc=utc(),contains_test_labels=False,
           note="Earlier fitting observations only. One training exploration, not an independent evaluation."))
    return verify_scores()


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("action",choices=("dry","design","freeze","simulate","assess","verify"))
    action=parser.parse_args().action
    FINISHED.parent.mkdir(parents=True,exist_ok=True)
    with (DEST/"scoring.lock").open("a+") as handle:
        flock(handle,LOCK_EX|LOCK_NB)
        if action=="dry":simulate()
        if action=="design":print(schema())
        if action=="freeze":print("tasks",len(freeze()))
        if action=="simulate":simulate(False)
        if action=="assess":print("reviewed",assess()["n"])
        if action=="verify":print("verified",verify_scores()["n"])
