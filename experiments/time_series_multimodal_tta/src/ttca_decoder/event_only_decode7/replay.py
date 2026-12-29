"""Restore historical prediction, corrected-report and 64-step decisions.

No ordinary order, value or weight is an input. Only the ordered interaction
requires a new fit, because the archived one was conditioned on all feeds.
"""
from contextlib import nullcontext
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from sources import (RESULT, REF, SEEDS, TASKS, SEARCH, sealed, prepare, archive,
                     SOURCE, OUT, WINDOWS, read, publish, sha, utc, SEED)
from protocol import prefix
import paper_inputs
from paper_common import H
from reader_core import Reader, Density, CONFIG
from ordered_effect import A, B, design, fit
from conditional_trust import condition
from evidence import centered, adjustment, combine
from gain import solve

ARMS = ("direct", "direct_roll", "plain_base", "plain_agent", "base", *SEARCH)
PRIMARY = (("agent", "base"), ("agent", "automatic"), ("agent", "blind"))
EXTRA = (("agent", "direct"), ("direct_roll", "direct"), ("agent", "plain_agent"),
         ("base", "plain_base"), ("plain_agent", "plain_base"))


def fit_state(t, g, value, cal):
    """Build the old Reader.state for an empty tool list on fit rows only."""
    path = WINDOWS / "encoder" / (t + ".npz")
    k = len(TASKS[t]["classes"])
    with np.load(path, allow_pickle=False) as z:
        m = len(z["tr"])
        size = 3 * m // 5 - 1
        assert z["ids"][size + 1:4*m//5].tolist() == cal["ids"]
        assert z["ids"][m:].tolist() == g["ids"] and z["dates"][m:].tolist() == g["dates"]
        # Keep only the embargo row needed to recover the last fit increment.
        ix = np.r_[0:size + 1, m:len(z["ids"])]
        fields = {name: z[name][ix] for name in ("ids", "x", "dates")}
        fields.update(tr=np.arange(size), train_y=prefix(path, "train_y", size),
                      logits=np.empty((0, k)))
    # Use the original target definitions, including gaps in weekly observations.
    with patch.object(paper_inputs, "history", return_value=nullcontext(fields)):
        d = paper_inputs.base(t, short=True)
    vector = H / "vectors" / (t + "_history.npz")
    note = read(vector.with_suffix(".json"))
    assert note["model"] == "Qwen3-Embedding-0.6B" and note["output"] == sha(vector)
    np.testing.assert_array_equal(prefix(vector, "ids", int(ix[-1]+1))[ix], d.ids)
    d.words = prefix(vector, "vector", int(ix[-1]+1))[ix].astype(float)
    d.tools = ()
    rows = np.arange(3 * size // 5, size)
    assert rows[0] == value["note"]["policy_start"] and len(rows) == len(value["prior"])
    assert value["note"]["last"] < min(cal["cutoffs"]) <= max(cal["cutoffs"]) < min(g["cutoffs"])
    # Reuse earlier_p(()) and the three archived predictions. Only previously
    # unavailable similarity weights are needed for the empty path.
    state = NS(live=Density(d, size, None, CONFIG),
               past=Density(d, int(rows[0])-1, None, CONFIG),
               rows=rows, earlier_p=lambda _: value["prior"], external=False)
    w = Reader.state(state, np.arange(size+1, len(ix)), ())
    np.testing.assert_allclose(w.sum(1), 1)
    return w, np.eye(k)[d.y[rows]]


def order_models(values, truth, cal):
    result, by_pool = {}, {}
    for t, spec in TASKS.items():
        group = tuple(s for s, r in TASKS.items() if r["classes"] == spec["classes"]
                      and values[s]["note"]["last"] < min(cal[t]["cutoffs"]))
        assert list(group) == read(SOURCE / "ordered" / (t+".json"))["members"]
        if group not in by_pool:
            xs, ys = [], []
            for s in group:
                a = values[s]
                x = np.broadcast_to(a["first"][:, :, None, :], a["second"].shape)
                assert x.shape[1:3] == (A, B)
                # The old feedback/prior depended on current measurements.
                # Substitute the genuinely earlier empty-path probability.
                feats = design(x, a["second"], np.broadcast_to(a["prior"][:, None, None, :], x.shape))
                xs.append(feats.reshape(-1, x.shape[-1], feats.shape[-1]))
                ys.append(np.broadcast_to(truth[s][:,None,None,:], x.shape).reshape(-1, x.shape[-1]))
            y = np.concatenate(ys)
            offset = np.broadcast_to((1+y.sum(0))/(len(y)+y.shape[1]), y.shape)
            by_pool[group] = fit(np.concatenate(xs), y, offset, 6.0)
        result[t] = by_pool[group]
    return result


def signals(g, value, vec):
    v = dict(zip(value["names"], zip(value["mu"], value["w"], strict=True), strict=True))
    s = np.zeros((len(SEARCH), len(g["ids"]), 2, value["prior"].shape[-1]))
    counts = np.zeros(s.shape[:2], dtype=int)
    for i, row in enumerate(g["trace"]):
        for a, name in enumerate(SEARCH):
            for j, article in enumerate(row["articles"][name]):
                if article is None:
                    continue
                counts[a, i] += 1
                if article["source"] in v:
                    mu, coef = v[article["source"]]
                    s[a, i, j] = np.tanh(4 * centered((vec[article["token"]]-mu) @ coef))
    return s, counts


def corrected(s, pre, value, w, y, order):
    # Algebra of conditional_trust.Panel.effect with acquired=0. Each old
    # observation now has exactly one forecast, the no-read prior.
    def mean_active(x):
        return x.sum(-2) / np.maximum(1, (np.ptp(x, axis=-1) > 1e-9).sum(-1, keepdims=True))

    changed = condition(w, mean_active(s), mean_active(value["first"]))
    residual = np.einsum("aij,jk->aik", changed-w, y-value["prior"])
    residual = np.tanh(2.5 * centered(residual))
    features = design(s[..., 0, :], s[..., 1, :], np.broadcast_to(pre.mean(0), residual.shape))
    return 0.5 * (residual + np.tanh(features @ order))


def decisions(t, g, cal, value, vec, state, order):
    note, b = archive(SOURCE / "history/regular", t, "archive",
                      ("ids", "times", "dates", "seeds", "history", "warm"))
    _, z = archive(REF / "history/issued", t, "sha",
                   ("ids", "times", "dates", "seeds", "prob", "act", "arms"))
    assert TASKS[t]["classes"] == note["classes"]
    for src in (b, z):
        for k, expected in (("ids", g["ids"]), ("dates", g["dates"]),
                            ("times", g["cutoffs"]), ("seeds", SEEDS)):
            np.testing.assert_array_equal(src[k], expected)
    j = list(z["arms"]).index("history_only")
    pre, warm = z["prob"][j], b["warm"]
    np.testing.assert_allclose(pre, b["history"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(warm, value["prior"][-64:], rtol=0, atol=1e-10)
    s, hits = signals(g, value, vec)
    effects = corrected(s, pre, value, *state, order)
    assert np.all(effects[hits == 0] == 0)
    post = combine(pre, adjustment(effects, np.log(5.)))
    assert np.isfinite(post).all() and post.min() >= 0
    np.testing.assert_allclose(post.sum(-1), 1.)
    direct = np.array(g["probs"]["agent"])
    roll = solve(np.array(cal["probs"]["base"]), np.array(g["probs"]["base"]),
                 direct, memory=64, bound=1e12).pred
    act = dict(direct=direct.argmax(-1)[None], direct_roll=roll[None],
               plain_base=pre.argmax(-1), plain_agent=post[-1].argmax(-1), base=z["act"][j])
    detail = {}
    for name, n, p in zip(SEARCH, hits, post, strict=True):
        np.testing.assert_array_equal(p[:, n == 0], pre[:, n == 0])
        act[name] = np.stack([solve(warm, a, b, memory=64, bound=5.).pred
                              for a, b in zip(pre, p, strict=True)])
        changed = np.any(np.abs(p-pre) > 1.e-10, axis=(0, 2))
        detail[name] = dict(hits=int((n > 0).sum()), documents=int(n.sum()),
                            changed=int(changed.sum()), no_material=int((n == 0).sum()))
    assert tuple(act) == ARMS
    return dict(ids=g["ids"], dates=g["dates"], actions={k:v.tolist() for k,v in act.items()},
                order=order.tolist(), evidence=detail, history_only=pre.tolist(), post=post.tolist())


def main():
    tick = monotonic()
    np.random.seed(SEED)
    if (RESULT / "seal.json").exists():
        assert read(RESULT / "seal.json")["predictions"] == sha(RESULT / "forecasts.json")
        print("Frozen. No recomputation.")
        return
    history, values, vectors = prepare()
    cal = sealed("cal")
    choice = read(SOURCE / "choices.json")["spec"]["targeted"]
    assert choice["model"] == "corrected-report" and choice["cap"] == 5.
    assert CONFIG.history == 64
    print("Matched event cache, training basis and calibration receipts.")
    states = {t:fit_state(t, history[t], values[t], cal[t]) for t in TASKS}
    print("Empty-path states checked for all tasks.")
    if sys.argv[1:] == ["prepare"]:
        return
    folder = Path(__file__).resolve().parent
    plan = dict(arms=ARMS, primary=PRIMARY, extra=EXTRA, memory=64, cap=5., reg=6., seeds=SEEDS,
                seed=SEED, blocks=[4, 8, 16], reps=20000, n=881, no_ordinary=True,
                method="corrected-report with empty path and history-only interaction fit",
                files={p.name:sha(p) for p in sorted(folder.glob("*.py"))},
                inputs={str(p.relative_to(RESULT.parent)):sha(p) for p in
                        (OUT/"history/seal.json", OUT/"cal/seal.json", SOURCE/"choices.json",
                         SOURCE/"value/complete.json", SOURCE/"history/regular/complete.json",
                         REF/"history/issued/complete.json", RESULT/"excerpts.json")})
    sig = publish(RESULT / "plan.json", plan)
    models = order_models(values, {t:z[1] for t,z in states.items()}, cal)
    results = {}
    for t in TASKS:
        results[t] = decisions(t, history[t], cal[t], values[t], vectors, states[t], models[t])
        print(t, results[t]["evidence"]["agent"])
    assert sum(len(x["ids"]) for x in results.values()) == 881
    fp = publish(RESULT / "forecasts.json", results)
    publish(RESULT/"seal.json", dict(plan=sig, predictions=fp, utc=utc(), seconds=monotonic()-tick))
    print("Sealed", fp)


if __name__ == "__main__":
    main()
