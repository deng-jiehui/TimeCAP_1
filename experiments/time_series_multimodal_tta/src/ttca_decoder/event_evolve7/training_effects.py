"""Summarize how already frozen probability changes affect classification in the eligible training slice."""
from fresh_report import *
import evaluate_free as ev

AUD=DRIFT/"prediction_diagnostics"
FIX=AUD/"plan.json"
BIND=AUD/"bound.json"
DONE=AUD/"complete.json"
DIRECT=tuple(g+"_"+v for g,v in CASES)
CHOSEN=tuple(g+"_"+v for g in MODEL_NAMES for v in (COLD_CHOICE,TRAINED_CHOICE))
ROUTINE="routine"
ORDER=(ROUTINE,)+DIRECT+CHOSEN
REFERENCE="auto_"+CURRENT


def competing():
    pairs=[(g,ROUTINE)for g in ORDER if g!=ROUTINE]
    pairs.extend((g,REFERENCE)for g in ORDER if g not in (ROUTINE,REFERENCE))
    for g in MODEL_NAMES:
        pairs.extend(((g+"_"+TRAINED_CHOICE,g+"_"+COLD_CHOICE),
                      (g+"_"+TRAINED_CHOICE,g+"_"+CURRENT),(g+"_"+COLD_CHOICE,g+"_"+CURRENT)))
    for model in SLATE:
        pairs.extend((model+"_"+CURRENT,model+"_"+v)for v in (PREVIOUS,FIRST))
    pairs.extend(((SUPPORT+"_"+CURRENT,SHUFFLE+"_"+CURRENT),(SUPPORT+"_"+CURRENT,ADD+"_"+CURRENT),
                  (ADD+"_"+TRAINED_CHOICE,"auto_"+TRAINED_CHOICE),(ADD+"_"+COLD_CHOICE,"auto_"+COLD_CHOICE)))
    return list(dict.fromkeys(pairs))


@lru_cache(maxsize=2)
def scope_(create=False):
    law()
    eligible=registered()["use_labels"]
    assert set(eligible)==set(scope()) and eligible
    spec=dict(code=sha(Path(__file__)),scope=eligible,stage=B,
              dependencies={k:sha(HERE/(k+".py"))for k in ("choice_report","fresh_report","stable_report")},
              measurement=sha(Path(ev.__file__)),time=sha(REGISTRY),base=sha(MARK),arms=list(ORDER),
              pairs=[list(p)for p in competing()],seeds=list(SEEDS),draws=er.DRAWS,blocks=list(er.LENGTHS),
              note="Post hoc training diagnostic. Earlier opening outcomes have already been seen. "
               "Use all assigned training rows eligible for reward, no policy selection, no model calls or "
               "test scoring. With the original probability argmax decision, report per-training-seed metrics, "
               "equal seed average, calendar-block differences, exact McNemar test on majority votes. "
               "Disclose all arms. Do not report this as seven-task or independent validation performance.")
    if not FIX.exists():
        assert create and not BIND.exists()
        AUD.mkdir(exist_ok=True,parents=True)
        publish(FIX,dict(spec=spec,utc=utc()))
    assert read(FIX)["spec"]==spec
    return spec


def anchored():
    scope_()
    return dict(protocol=sha(FIX),current=sha(DECIDED),openings=sha(srp.cr.BOUND),control=sha(srp.BASELINE),
                completed=[sha(k)for k in (CHECKED,srp.cr.CLOSED,srp.SIGNED)])


def from_bound():
    # Read only the assigned probabilities, never model weights or archived test labels.
    evaluate(True)
    srp.result(True)
    srp.cr.report(True)
    available=scope_()["scope"]
    files=(DECIDED,srp.cr.BOUND,srp.BASELINE)
    replies={}
    for path in files:
        for r in read(path)["rows"]:
            t,i=r["task"],r["i"]
            assert t in TASKS and r["id"]==str(data(t,B)["ids"][i])
            if t not in available:
                assert r["p"]==[]
                continue
            assert r["p"]
            arm=r["arm"]
            if path==srp.BASELINE:arm+="_"+CURRENT
            elif arm.endswith("_top"):arm=arm[:-4]+"_"+CURRENT
            assert arm in ORDER
            key=(t,arm,r["seed"],i)
            if key in replies:np.testing.assert_array_equal(replies[key],r["p"])
            else:replies[key]=r["p"]
    panels={}
    for t in available:
        z=data(t,B)
        n=len(z["ids"])
        p=np.array([z["p"].tolist()]+[[[replies[t,g,b,i]for i in range(n)]for b in SEEDS]for g in ORDER[1:]])
        assert p.shape==(len(ORDER),len(SEEDS),n,z["p"].shape[-1])and np.isfinite(p).all()and np.all(p>=0)
        np.testing.assert_allclose(p.sum(-1),1.,atol=1e-10,rtol=0.)
        panels[t]=dict(ids=z["ids"].tolist(),p=p.tolist())
    return panels


def freeze_motion():
    if not BIND.exists():
        spec=anchored()
        t0=monotonic()
        matrix=from_bound()
        publish(BIND,dict(spec=spec,data=matrix,utc=utc(),seconds=monotonic()-t0))
    entry=read(BIND)
    assert entry["spec"]==anchored()
    return entry["data"]


def summarize_motion(out,t,p,y,weights,block):
    pred=p.argmax(-1)
    with patch.multiple(ev,ARMS=ORDER,PAIRS=competing(),PRIMARY=(),VARIANTS=("fixed",),BLOCKS=er.LENGTHS):
        panel,individual,correct=ev.estimates(dict(p=p,pred=pred),y,weights)
        ev.record(out,t,block,panel,individual,correct)
    if block!=er.LENGTHS[0]:return
    exact=np.eye(p.shape[-1])[y]
    loss=.5*((p-exact)**2).sum(-1)
    for a,b in competing():
        left,right=ORDER.index(a),ORDER.index(b)
        p_change=(p[left]!=p[right]).any(-1)
        c_change=pred[left]!=pred[right]
        assert np.all(c_change<=p_change)
        gain=loss[right]-loss[left]
        x,y_=vote(pred[left],p.shape[-1]),vote(pred[right],p.shape[-1])
        v=correct_test(x==y,y_==y)
        rounded=np.isclose(gain,0.,rtol=0.,atol=1e-12)
        out["changes"].append(dict(task=t,arm=a,reference=b,origins=len(y),n=gain.size,missing=0,
                        identical=int((~p_change).sum()),moved=int(p_change.sum()),class_moved=int(c_change.sum()),
                        improved=int(((gain>0)&~rounded).sum()),harmed=int(((gain<0)&~rounded).sum()),
                        tied=int(rounded.sum()),gain=float(gain.mean()),vote_changes=int((x!=y_).sum()),**v))


def validate_credits(out):
    src=[(DRIFT/"metrics.csv",CHECKED),(SEARCH/"metrics.csv",srp.cr.CLOSED)]
    results={(r["task"],r["arm"]):r["brier"]for r in out["metrics"]}
    checked=0
    for file,note in src:
        assert sha(file)==read(note)["files"]["metrics"]
        with file.open()as f:
            for r in csv.DictReader(f):
                if not r["value"]:continue
                t,g=r["task"],r["arm"]
                if g.endswith("_top"):g=g[:-4]+"_"+CURRENT
                np.testing.assert_allclose(results[t,ROUTINE]-results[t,g],float(r["value"]),atol=1e-12,rtol=0.)
                checked+=1
    assert checked==len(scope_()["scope"])*(len(DIRECT)+len(srp.cr.PANELS))
    return checked


def estimator_test():
    rng=np.random.default_rng(SEED)
    out=defaultdict(list)
    for k in (2,3):
        n=k*6
        records=rng.uniform(.01,1.,size=(len(ORDER),len(SEEDS),n,k))
        records=records/records.sum(-1,keepdims=True)
        records[1]=records[0]
        y=np.arange(n)%k
        w=np.vstack([np.ones(n,dtype=int)]+[np.bincount(rng.integers(n,size=n),minlength=n)for _ in range(32)])
        summarize_motion(out,"mock_"+str(k),records,y,w,er.LENGTHS[0])
    assert len(out["metrics"])==2*len(ORDER)
    same=[r for r in out["changes"]if r["arm"]==ORDER[1]and r["reference"]==ROUTINE]
    assert len(same)==2 and all(r["moved"]==0 and r["mcnemar_p"]==1. for r in same)
    assert all(r["moved"]>0 for r in out["changes"]if r["arm"]==ORDER[1]and r["reference"]!=ROUTINE)
    return {k:len(v)for k,v in out.items()}


def audit(verify=False):
    assert BIND.exists()and read(BIND)["spec"]==anchored()
    if verify:assert DONE.exists()
    if not DONE.exists():
        t0=monotonic()
        moments=freeze_motion()
        allowed=scope_()["scope"]
        assert set(moments)==set(allowed)and B=="second"
        times={t:data(t,B)["dates"].tolist()for t in TASKS}
        truth={t:raw(t,B)for t in allowed}
        out=defaultdict(list)
        for block in er.LENGTHS:
            weights=er.time_blocks(times,er.CALENDAR,block,er.DRAWS)
            for t in allowed:
                assert moments[t]["ids"]==data(t,B)["ids"].tolist()
                summarize_motion(out,t,np.array(moments[t]["p"]),truth[t],weights[t],block)
        assert len(out["paired"])==len(allowed)*len(competing())*len(er.LENGTHS)
        assert len(out["metrics"])==len(allowed)*len(ORDER)
        n=validate_credits(out)
        hashes={name:table(AUD/(name+".csv"),rows)for name,rows in out.items()}
        publish(DONE,dict(source=sha(BIND),files=hashes,reproduced=n,seconds=monotonic()-t0,utc=utc()))
    v=read(DONE)
    assert v["source"]==sha(BIND)
    for name,h in v["files"].items():assert sha(AUD/(name+".csv"))==h
    return v["utc"]


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=("dry","register","freeze","report","verify"))
    opt=parser.parse_args()
    with protect("motion"):
        if opt.mode=="dry":print(estimator_test())
        elif opt.mode=="register":print(scope_(True)["scope"])
        elif opt.mode=="freeze":print({k:len(v["ids"])for k,v in freeze_motion().items()})
        else:print(audit(opt.mode=="verify"))
