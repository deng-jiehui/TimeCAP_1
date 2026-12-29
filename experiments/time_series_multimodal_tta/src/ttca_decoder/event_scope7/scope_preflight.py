"""Chronological 80/10/10 within the previous fitting prefix, two additional one-origin gaps.
No labels from the preceding 643-row diagnosis or later studies enter these fits.
"""
from time import monotonic
from pathlib import Path
import numpy as np
from scope_io import (HERE, PRE, OUT, PRIOR, TASKS, SEEDS, SEED, AUDIT, FREEZE, LOCK, SCORE,
                      sha, read, parents, verify_files, digest, publish, utc, table, vote)
from audit_fit import prefix
from delta_config import time_indices, split, matrix, receipt, WINDOWS
from prior_adjust import adjusted
from batch_decision import Engine
from scores import permutation, matrices
from check_base import stats


def parts(t):
    assert t in TASKS
    start = split(t)[0]
    length = len(time_indices(t, "learn"))
    assert int(read(PRIOR/"policy/background"/(t+".json"))["fit"]) == start-1
    n = start + length
    c = 8*n//10 - start
    v = 9*n//10 - start
    assert 1 < c < v-1 < length-1
    return dict(fit=np.arange(c-1), cal=np.arange(c,v-1), check=np.arange(v,length))


def describe(t):
    groups = parts(t)
    z = matrix("policy", t, "background")
    assert z["arms"][0] == "semantic"
    assert tuple(z["seeds"]) == SEEDS
    with receipt("policy", t) as ref:
        np.testing.assert_array_equal(z["ids"],ref["ids"])
        np.testing.assert_array_equal(z["times"],ref["times"])
        assert np.all(np.diff(z["times"]) >= 0)
        for before, after in (("fit","cal"),("cal","check")):
            assert ref["reveal"][groups[before]].max() < z["times"][groups[after]].min()
    assert not set(z["ids"][groups["check"]]) & set(z["ids"][time_indices(t,"check")])
    pre = split(t)[0]-1
    row = {name:dict(n=len(ix), first=str(z["dates"][ix[0]]), last=str(z["dates"][ix[-1]]),
                     ids=digest(z["ids"][ix].tolist())) for name,ix in groups.items()}
    row.update(pilot=pre, gaps=3, length=pre+1+len(time_indices(t,"learn")))
    return row


def truth(t, stage):
    """Only explicit prefix reads. 'check' opens once after all paired forecasts are frozen."""
    if stage not in ("fit","cal","check"):
        raise ValueError(stage)
    if stage == "check":
        assert FREEZE.is_file() and not SCORE.exists()
        f = verify_files(FREEZE)
        assert f["protocol"] == sha(LOCK) and f["n"] == 256
    else:
        assert not FREEZE.exists()
    ix = parts(t)[stage]
    start = split(t)[0]
    end = start+int(ix[-1])+1
    assert end <= start + len(time_indices(t,"learn"))
    src = WINDOWS/"encoder"/(t+".npz")
    assert sha(src) == read(WINDOWS/"preflight.json")["tasks"][t]["sha256"]
    with receipt("policy",t) as ref:
        np.testing.assert_array_equal(prefix(src,"ids",end).ravel()[start+ix],ref["ids"][ix])
    return prefix(src,"train_y",end).ravel()[start+ix].astype(int)


def common(b, support, ix, y):
    # All historical labels must have matured before the first row of ix.
    assert max(support) < min(ix)-1 and len(support) == len(y)
    p = b["p"][0][:,ix]
    h = b["p"][0][:,support]
    hist = h.mean(0)[-64:]
    model = dict(history=h,labels=y,beta=np.zeros((len(SEEDS),p.shape[-1]+1)))
    base, warm = adjusted(p,hist,model,"local")
    return base,warm,hist


def baseline(t):
    ix = parts(t)
    b = matrix("policy",t,"background")
    prior, warm, hist = common(b,ix["fit"],ix["cal"],truth(t,"fit"))
    raw = b["p"][0][:,ix["cal"]]
    y = truth(t,"cal")
    rows = []
    for arm, p, history in (("semantic",raw,hist), ("base",prior,warm)):
        a = Engine(history,p).decide(p[None])[0]
        v = vote(a,p.shape[-1])
        f,k,ba,acc = matrices(y,v[None],p.shape[-1],np.ones((1,len(y))))[0,0]
        detail = stats(y,a,p)
        rows.append(dict(task=t, arm=arm, n=len(y), f1=f,kappa=k,balanced_accuracy=ba,accuracy=acc,
                         train_seed_f1=detail[:,0].mean(), train_seed_sd=detail[:,0].std(ddof=1),
                         **permutation(y,v,p.shape[-1])))
    return rows


def main():
    start = monotonic()
    if PRE.exists():
        note = verify_files(PRE)
        assert note["code"] == sha(Path(__file__))
        print("Verified preflight",note["utc"])
        return
    a = verify_files(AUDIT)
    assert a["parents"] == parents()
    for name,val in a["code"].items():
        assert sha(HERE/name)==val
    splits = {t:describe(t) for t in TASKS}
    sizes = {q:sum(r[q]["n"] for r in splits.values()) for q in ("fit","cal","check")}
    assert sum(r["length"] for r in splits.values()) == 2544
    assert sizes["check"] == 256
    print("chronological",sizes)
    rows = []
    for t in TASKS:
        rows.extend(baseline(t))
        z = rows[-1]
        print(t,z["n"], "kappa", round(z["kappa"],4),"BA",round(z["balanced_accuracy"],4),
              "p",round(z["permutation_p"],5),z["role"])
    files = {"preflight.csv":table(OUT/"preflight.csv",rows)}
    publish(PRE,dict(parts=splits, sizes=sizes, parent=sha(AUDIT), files=files, code=sha(Path(__file__)),
        utc=utc(), seconds=monotonic()-start, seed=SEED, seeds=SEEDS, comparison_labels_loaded=False,
        scope="chronological replay of previous fit only; no task used to select a model; negative controls retained"))


if __name__ == "__main__":
    main()
