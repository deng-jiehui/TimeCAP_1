"""Choose the automatic reference, then evaluate a single predeclared two-step replacement rule."""
from opportunity import *
from scores import permutation,matrices
from calibrate import BINARY
from argparse import ArgumentParser
DONE=EVAL/"complete.json"


def base_scores():
    from release_index import pool
    pool()  # Validate the historical inventories before binding the extended clock for retrieval.
    by_task=[]
    for t in qualified():
        z=state(t)
        y=labels(t,"cal")
        ix=locations(t,"cal")
        routes=[offers(t,int(i),"cal",True,training(t)) for i in ix]
        for arm in AUTOMATIC:
            p=np.stack([infer(t,"cal",int(i),arm,r[arm])[0] for i,r in zip(ix,routes,strict=True)],axis=1)
            s=vector(y,p,p.argmax(-1)).mean(0)
            by_task.append(dict(task=t,arm=arm,**dict(zip(BINARY,s.tolist(),strict=True))))
    results=[]
    for name in AUTOMATIC:
        rows=[v for v in by_task if v["arm"]==name]
        vals={k:float(np.mean([r[k] for r in rows])) for k in BINARY}
        results.append(dict(arm=name,objective=(vals["macro_f1"]+vals["auroc"])/2,**vals))
    chosen=max(results,key=lambda r:(r["objective"],r["macro_f1"],r["auroc"],-r["brier"]))
    return chosen["arm"],results


def qualify():
    if DONE.exists():return
    assert not FROZEN.exists()
    activate()
    started=monotonic()
    selected,automatic=base_scores()
    print("Selected automatic",selected,flush=True)
    by_task,report,counts=[],[],[]
    for t in TASKS:
        verify_queries(t,"cal")
        z,records=predictions(t,"cal",selected)
        counts.append(dict(task=t,n=len(records),
                **{key:sum(int(r[key]) for r in records) for key in ("eligible","ask","different","replace")}))
        print(utc(),t,counts[-1],flush=True)
        if t not in qualified():continue
        y=labels(t,"cal")
        for j,arm in enumerate(ARMS):
            s=vector(y,z["p"][j],z["pred"][j]).mean(0)
            by_task.append(dict(task=t,arm=arm,**dict(zip(BINARY,s.tolist(),strict=True))))
    for arm in ARMS:
        group=[x for x in by_task if x["arm"]==arm]
        values={k:float(np.mean([v[k] for v in group])) for k in BINARY}
        if arm in AUTOMATIC:
            ref=next(x for x in automatic if x["arm"]==arm)
            np.testing.assert_allclose([values[k] for k in BINARY],[ref[k] for k in BINARY])
        report.append(dict(arm=arm,**values))
    files={k+".csv":table(EVAL/(k+".csv"),r) for k,r in (
        ("by_task",by_task),("automatic",automatic),("routes",counts),("mean",report))}
    publish(DONE,dict(source={p:sha(CODE/(p+".py")) for p in ("offer","requests9","opportunity","qualify",
                   "release_effect","release_index","local_history")},files=files,automatic=selected,scope=qualified(),
             n=sum(len(locations(t,"cal")) for t in qualified()),utc=utc(),seconds=monotonic()-started,late_used=False))


if __name__=="__main__":qualify()
