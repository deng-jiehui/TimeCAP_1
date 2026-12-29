"""Paired evaluation only on the already used 881-row historical prefix."""
import csv
from pathlib import Path
from time import monotonic

import numpy as np

from sources import RESULT, OUT, REF, TASKS, WINDOWS, SEEDS, sha, read, publish, utc
from scores import matrices, time_blocks, correct_test, table, METRICS


def labels(data):
    result = {}
    for t, info in TASKS.items():
        path = WINDOWS / "encoder" / (t + ".npz")
        assert sha(path) == read(WINDOWS / "preflight.json")["tasks"][t]["sha256"]
        with np.load(path, allow_pickle=False) as z:
            m = len(z["tr"])
            assert z["ids"][m:].tolist() == data[t]["ids"]
            assert z["dates"][m:].tolist() == data[t]["dates"]
            assert len(data[t]["ids"]) == len(set(data[t]["ids"]))
            y = z["valid_y"].astype(int)
            assert y.shape == (len(data[t]["ids"]),) and np.all((0 <= y) & (y < len(info["classes"])))
            result[t] = y
    return result


def reference(file, arm):
    with file.open(encoding="utf-8-sig") as f:
        return {r["dataset"]:r for r in csv.DictReader(f) if r["arm"] == arm}


def grade():
    start = monotonic()
    seal = read(RESULT / "seal.json")
    assert sha(RESULT / "plan.json") == seal["plan"]
    assert sha(RESULT / "forecasts.json") == seal["predictions"]
    plan = read(RESULT / "plan.json")
    for name, fp in plan["files"].items():
        assert sha(Path(__file__).with_name(name)) == fp
    for name, fp in plan["inputs"].items():
        assert sha(RESULT.parent / name) == fp
    marker = RESULT / "scored.json"
    if marker.exists():
        receipt = read(marker)
        assert receipt["seal"] == sha(RESULT / "seal.json")
        assert all(sha(RESULT / name) == code for name,code in receipt["files"].items())
        print("Already graded. Checked hashes only.")
        return
    data = read(RESULT / "forecasts.json")
    assert list(data) == list(TASKS) and sum(len(r["ids"]) for r in data.values()) == plan["n"] == 881
    arms = plan["arms"]
    positions = {name:i for i,name in enumerate(arms)}
    dates = {t:g["dates"] for t,g in data.items()}
    calendars = {t:v["calendar"] for t,v in TASKS.items()}
    predictions = {}
    for t,g in data.items():
        a = []
        for key in arms:
            v = np.array(g["actions"][key])
            expected = 1 if key.startswith("direct") else len(SEEDS)
            assert v.shape == (expected, len(g["ids"])) and v.dtype.kind == "i"
            assert v.min() >= 0 and v.max() < len(TASKS[t]["classes"])
            # Broadcasting only permits a vectorized comparison. The direct
            # classifier has one run and never gets a seed standard deviation.
            a.append(np.broadcast_to(v, (len(SEEDS), v.shape[-1])))
        predictions[t] = np.stack(a)
    assert sha(RESULT / "forecasts.json") == seal["predictions"]
    truth = labels(data)
    correct, voted, counts = {}, {}, []
    for t,y in truth.items():
        k = len(TASKS[t]["classes"])
        x = predictions[t]
        voted[t] = (np.eye(k)[x].sum(axis=1) + 0.1*np.eye(k)[x[:,0]]).argmax(-1)
        correct[t] = voted[t] == y
        for arm, e in data[t]["evidence"].items():
            i,j = positions[arm], positions["base"]
            counts.append(dict(dataset=t, arm=arm, n=len(y), **e,
                               changed_vote=int((voted[t][i]!=voted[t][j]).sum()),
                               **correct_test(correct[t][i],correct[t][j])))
    correct["equal7"] = np.concatenate(list(correct.values()), axis=1)
    metrics, paired, seeds = [], [], []
    refs = {"base":reference(REF / "grade/metrics.csv", "history_only"),
            "direct":reference(OUT / "history/metrics.csv", "agent")}
    for block in plan["blocks"]:
        weights = time_blocks(dates, calendars, block, plan["reps"])
        all_draws = {}
        for t,y in truth.items():
            k = len(TASKS[t]["classes"])
            a = predictions[t].reshape(-1,len(y))
            vals = matrices(y, a, k, weights[t])
            all_draws[t] = vals.reshape(len(vals), len(arms), len(SEEDS), len(METRICS))
        all_draws["equal7"] = np.mean(list(all_draws.values()), axis=0)
        for t,draws in all_draws.items():
            avg = draws.mean(axis=2)
            n = correct[t].shape[1]
            if block == plan["blocks"][0]:
                for i, name in enumerate(arms):
                    single = name.startswith("direct")
                    row = dict(dataset=t, arm=name, n=n, fits=1 if single else len(SEEDS))
                    for j,item in enumerate(METRICS):
                        row[item] = avg[0,i,j]
                        row[item+"_sd"] = None if single else draws[0,i,:,j].std(ddof=1)
                        if name in refs:
                            np.testing.assert_allclose(row[item], float(refs[name][t][item]), atol=1e-10, rtol=0)
                    metrics.append(row)
                    if not single:
                        for idx, seed in enumerate(SEEDS):
                            seeds.append(dict(dataset=t, arm=name, seed=seed,
                                              **dict(zip(METRICS,draws[0,i,idx],strict=True))))
            for left,right in plan["primary"]+plan["extra"]:
                i,j = positions[left], positions[right]
                diff = avg[:,i]-avg[:,j]
                alpha = 0.025/len(plan["primary"])
                lo,hi,sim_lo,sim_hi = np.quantile(diff[1:], [0.025,0.975,alpha,1-alpha],axis=0)
                test = correct_test(correct[t][i], correct[t][j])
                for m,item in enumerate(METRICS):
                    main = [left,right] in plan["primary"] and item == "f1" and t=="equal7"
                    paired.append(dict(dataset=t, left=left, right=right, n=n, block=block,
                                       metric=item, delta=diff[0,m], low=lo[m], high=hi[m],
                                       sim_low=sim_lo[m] if main else None, sim_high=sim_hi[m] if main else None,
                                       **test))
        print("Checked reference arms and block", block)
    files = {name:table(RESULT / name, obj) for name,obj in
             [("metrics.csv",metrics), ("paired.csv",paired), ("seeds.csv",seeds), ("counts.csv",counts)]}
    publish(marker,dict(n=881, files=files, seal=sha(RESULT / "seal.json"), utc=utc(), seconds=monotonic()-start))
    for r in metrics:
        if r["dataset"] == "equal7":
            print(r["arm"], round(100*r["f1"],5), r["f1_sd"])


if __name__ == "__main__":
    grade()
