"""Post hoc description of previously assessed rows. No fitting, new predictions, or model scoring."""
import numpy as np
from batch_decision import kernel
from scope_io import PRIOR, SEEDS, SCORE, vote, csvrows
from scope_preflight import parts


def historical_terms(warm, pre, recorded):
    """Read the original rolling decision margin along the saved path. Do not rerun the decoder."""
    h = 63
    f, b = kernel(warm, pre, h + 1)
    previous = np.r_[np.full(max(0, h-len(warm)), -1), warm[-h:].argmax(1), recorded]
    offset, slope = np.zeros_like(pre), np.zeros_like(pre)
    for i, k in np.ndindex(pre.shape):
        mask = previous[i:i+h] == k
        n = int(mask.sum())
        offset[i, k] = b[i, k, n, mask].sum()
        slope[i, k] = f[i, k, n] + b[i, k, n+1, mask].sum() - offset[i, k]
    np.testing.assert_array_equal((offset + slope * pre).argmax(1), recorded)
    return offset, slope


def attribution(t, a, z, y):
    """Symmetric accounting of the margin of the new class over the old one, only where they differ."""
    ix = parts(t)
    with np.load(PRIOR/"policy/background"/(t+".npz"), allow_pickle=False) as old:
        p = old["p"][0]
        warm = p[:, np.r_[ix["fit"], ix["cal"]]].mean(0)[-64:]
        np.testing.assert_array_equal(p[:, ix["check"]], z["p"][0])
    p0, p1 = z["p"][:2]
    r0, r1 = z["pred"][:2]
    np.testing.assert_array_equal((a["off"] + a["slope"] * p1).argmax(-1), r1)
    results = []
    for s, seed in enumerate(SEEDS):
        b0, w0 = historical_terms(warm, p0[s], r0[s])
        b1, w1 = a["off"][s], a["slope"][s]
        # Exact symmetric finite difference of offset + slope * probability.
        direct = (w0 + w1) * .5 * (p1[s] - p0[s])
        hist = (b1-b0) + (w1-w0) * .5 * (p0[s] + p1[s])
        old, new = b0 + w0*p0[s], b1 + w1*p1[s]
        np.testing.assert_allclose(direct+hist, new-old, rtol=0, atol=2e-15)
        for i in np.flatnonzero(r0[s] != r1[s]):
            left, right = r0[s, i], r1[s, i]
            def pair(x):
                return float(x[i, right] - x[i, left])
            assert pair(old) <= 0 <= pair(new)
            results.append(dict(task=t, id=z["ids"][i], date=z["dates"][i], seed=seed,
                old_class=left, new_class=right, old_p=p0[s,i].tolist(), new_p=p1[s,i].tolist(),
                same_top=int(p0[s,i].argmax() == p1[s,i].argmax()),
                old_margin=pair(old), new_margin=pair(new), current=pair(direct), history=pair(hist),
                gain=int(right == y[i])-int(left == y[i])))
    return results


def explain(bank, out):
    # Already published historical cases only. No truth() call, no new assessment.
    cases = csvrows(SCORE.parent/"cases.csv")
    assert len(set(x["id"] for x in cases)) == len(cases) == 256
    metrics = {(r["task"], r["arm"]):r for r in csvrows(SCORE.parent/"metrics.csv")}
    for t, (a, z) in bank.items():
        truth = [r for r in cases if r["task"] == t]
        np.testing.assert_array_equal([x["id"] for x in truth], z["ids"])
        np.testing.assert_array_equal([x["date"] for x in truth], z["dates"])
        y = np.array([int(x["target"]) for x in truth])
        k = z["p"].shape[-1]
        for j, arm in enumerate(z["arms"]):
            np.testing.assert_array_equal([int(x[arm]) for x in truth], vote(z["pred"][j], k))
        moved = attribution(t, a, z, y)
        out["margin_changes"].extend(moved)
        p0, p1 = z["p"][:2]
        r0, r1 = z["pred"][:2]
        m0, m1 = [metrics[t, name] for name in ("semantic", "base")]
        assert all(v["auroc"] for v in (m0, m1)) == (len(set(y)) == k)
        out["calibration"].append(dict(task=t, origins=len(y), decisions=r0.size,
           raw_f1=m0["f1"], calibrated_f1=m1["f1"], f1_pp=100*(float(m1["f1"])-float(m0["f1"])),
           raw_auc=m0["auroc"], calibrated_auc=m1["auroc"], raw_brier=m0["brier"], calibrated_brier=m1["brier"],
           observed=np.eye(k)[y].mean(0).tolist(), raw_mean=p0.mean((0,1)).tolist(), adjusted_mean=p1.mean((0,1)).tolist(),
           mean_tv=np.abs(p1-p0).sum(2).mean()*.5, top_changes=int((p0.argmax(-1)!=p1.argmax(-1)).sum()),
           raw_decisions=np.bincount(r0.ravel(), minlength=k).tolist(),
           adjusted_decisions=np.bincount(r1.ravel(), minlength=k).tolist(),
           changed=len(moved), same_top=sum(q["same_top"] for q in moved),
           history_larger=sum(q["history"] > q["current"] for q in moved),
           current_larger=sum(q["current"] > q["history"] for q in moved),
           fixed=sum(q["gain"] > 0 for q in moved), harmed=sum(q["gain"] < 0 for q in moved),
           both_wrong=sum(q["gain"] == 0 for q in moved),
           vote_fixes=sum(q["semantic"]!=q["target"]==q["base"] for q in truth),
           vote_harms=sum(q["base"]!=q["target"]==q["semantic"] for q in truth)))
        def arm(name):
            return z["arms"].tolist().index(name)
        active = arm("scoped_active")
        first = arm("scoped_first")
        for s, i in np.ndindex(r0.shape):
            def prob(j):
                return z["p"][j, s, i]
            def pred(j):
                return z["pred"][j, s, i]
            def gain(j, h):
                # Existing per-row change in half Brier loss. No counterfactual matching to targets.
                return .5 * ((prob(j)-prob(h)) @ (prob(j)+prob(h)-2*np.eye(k)[y[i]]))
            def different(j, h):
                return int(not np.array_equal(prob(j), prob(h)))
            used, kept = a["documents"][0,s,i] >= 0, z["after"][0,s,i] == 4
            assert used[0] or not used[1]
            assert used[1] or not different(first, active)
            assert kept[1] or not different(first, active)
            assert kept.any() or not different(1, active)
            key = dict(task=t, id=z["ids"][i], date=z["dates"][i], seed=SEEDS[s])
            row = dict(**key, read=int(used.sum()), kept=int(kept.sum()), first_kept=int(kept[0]),
                follow_kept=int(kept[1]), changed_first=different(1, first), changed_second=different(first, active),
                exact_return=1-different(1, active), first_gain=gain(1,first), second_gain=gain(first,active),
                first_tv=np.abs(prob(first)-prob(1)).sum()*.5, second_tv=np.abs(prob(active)-prob(first)).sum()*.5,
                raw=prob(0).tolist(), adjusted=prob(1).tolist(), first=prob(first).tolist(), active=prob(active).tolist())
            for name in ("semantic","base","strong_auto","scoped_first","scoped_equal","scoped_masked","scoped_same","scoped_auto"):
                j = arm(name)
                row[name+"_p_diff"] = different(j, active)
                row[name+"_class_diff"] = int(pred(j) != pred(active))
                row[name+"_gain"] = gain(j, active)
                if name.startswith("scoped_"):
                    plan = a["plans"].tolist().index(name[7:])
                    row[name+"_read_diff"] = int(not np.array_equal(a["documents"][0,s,i], a["documents"][plan,s,i]))
            out["decisions"].append(row)
    assert len(out["decisions"]) == 768 and len(out["margin_changes"]) == 42
    # Verify archived seven-way losses without treating seeds as independent observations.
    pairs = csvrows(SCORE.parent/"paired.csv")
    for pair in pairs:
        if pair["block"] == "8" and pair["task"] == "equal7" and pair["left"] == "scoped_active":
            name = pair["right"] + "_gain"
            if name in out["decisions"][0]:
                diff = np.mean([np.mean([r[name] for r in out["decisions"] if r["task"] == t]) for t in bank])
                np.testing.assert_allclose(-diff, float(pair["brier"]), atol=1.e-13, rtol=0)
