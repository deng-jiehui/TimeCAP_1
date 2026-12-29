"""Trace the frozen training-only comparisons without recomputing any predictions or scores."""
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

import numpy as np

from gate_io import (OUT, HISTORY, AUDIT, SCORE, LOCK, FREEZE, TASKS, SEEDS, PRIOR,
                     csvrows, sha, read, publish, prediction, table, verify_score, vote, utc)
from replay import validate, PLANS, ARMS, NEW, OLD
from evidence_bound import ACCEPTED, UNRELATED, CONTRADICTED

DIR = OUT / "review"
DONE = DIR / "complete.json"
INDEX = HISTORY / "index" / "docs.json"
SELF = Path(__file__).resolve()


def integrity():
    meta = verify_score()
    assert meta["matched"] == 643 and not meta["endpoint_access"] and not meta["comparison_outcomes_access"]
    assert read(FREEZE)["lock"] == sha(LOCK)
    a = read(AUDIT)
    assert a["assessment"] == sha(PRIOR / "assessment" / "complete.json")
    for key, h in a["files"].items():
        assert sha(OUT / key) == h
    assert sha(INDEX) == read(INDEX.parent / "complete.json")["files"][INDEX.name]
    protocol = validate()
    for t in TASKS:
        pred = OUT / "predictions" / (t + ".json")
        early = OUT / "early" / (t + ".json")
        assert sha(pred) == read(FREEZE)["receipts"][t]
        assert read(pred)["lock"] == sha(LOCK) and read(pred)["early"] == sha(early)
        assert read(early)["data"] == sha(early.with_suffix(".npz"))
        locks = {sha(LOCK)}
        if protocol.get("api_fix"):
            locks.add(protocol["api_fix"]["parent"])
        assert read(early)["lock"] in locks
    return dict(code=sha(SELF), score=sha(SCORE), index=sha(INDEX), freeze=sha(FREEZE))


def article_check(z, records):
    # The archive timestamp is the availability time, not necessarily the time of the event.
    for j, s, i, slot in zip(*np.nonzero(z["documents"] >= 0), strict=True):
        k = (j, s, i, slot)
        d = records[z["documents"][k]]
        cut = int(z["times"][i])
        hours = (cut - d["ts"]) / 3600
        assert hours == z["age"][k] and 0 < hours <= 336
        if d.get("origin") is not None:
            assert int(d["origin"]) == cut
    np.testing.assert_array_equal(z["documents"][0] >= 0, z["documents"][1] >= 0)
    np.testing.assert_array_equal(z["documents"][0] >= 0, z["documents"][5] >= 0)
    for j in (3, 4, 5):
        np.testing.assert_array_equal(z["documents"][0, :, :, 0], z["documents"][j, :, :, 0])


def detail(z, records, index, s, i):
    src = z["documents"][index, s, i]
    answer = {}
    for side, num in enumerate(src):
        if num < 0:
            continue
        d = records[num]
        pos = (index, s, i, side)
        answer[side + 1] = dict(
            document=int(num), uid=d["uid"], issuer=d["issuer"], stream=d["stream"],
            available_utc=datetime.fromtimestamp(d["ts"], timezone.utc).isoformat(),
            age_hours=z["age"][pos], action_slot=z["columns"][pos],
            reader="ABCD"[z["choice"][pos]], margin=z["margin"][pos],
            old_projection=z["value"][pos], cap=z["cap"][pos],
            applied=z["strength"][pos], reason=z["reason"][pos])
    return answer


def review(t, z, records, cases, flow, differences):
    article_check(z, records)
    assert list(z["arms"]) == list(ARMS) and list(z["plans"]) == list(PLANS)
    k = z["p"].shape[-1]
    base = ARMS.index("base")
    active = ARMS.index("bounded_active")
    new = [ARMS.index(name) for name in NEW]
    votes = {j: vote(z["pred"][j], k) for j in [base, *new]}
    for j, arm in enumerate(PLANS):
        # Compare reports as sets within a seed and date, even when the order changes.
        other = 1 if j == 0 else 0
        own = z["documents"][j]
        opposite = z["documents"][other]
        available = own >= 0
        fresh = available & (z["age"][j] <= 24)
        exclusive = available & ~(own[..., None] == opposite[..., None, :]).any(-1)
        accepted = z["reason"][j] == ACCEPTED
        directional = z["reason"][j] >= CONTRADICTED
        novel = exclusive & accepted
        prob_diff = abs(z["p"][new[j]] - z["p"][new[other]]).max(-1) > 1.e-10
        pred_diff = z["pred"][new[j]] != z["pred"][new[other]]
        vote_diff = votes[new[j]] != votes[new[other]]
        clipped = accepted & (z["value"][j] > z["cap"][j])
        flow.append(dict(
            task=t, plan=arm, reference=PLANS[other], n=len(z["ids"]), draws=available.shape[1]*len(SEEDS),
            reads=available.sum(), fresh=fresh.sum(), directional=directional.sum(),
            fresh_directional=(fresh & directional).sum(), accepted=accepted.sum(),
            fresh_accepted=(fresh & accepted).sum(), capped=clipped.sum(),
            exclusive=exclusive.sum(), exclusive_accepted=novel.sum(),
            exclusive_unrelated=(exclusive & (z["reason"][j] == UNRELATED)).sum(),
            exclusive_fresh=(exclusive & fresh).sum(), exclusive_fresh_accepted=(novel & fresh).sum(),
            first_diff=(own[..., 0] != opposite[..., 0]).sum(),
            second_diff=(own[..., 1] != opposite[..., 1]).sum(),
            read_diff=(own != opposite).any(-1).sum(), prob_diff=prob_diff.sum(),
            class_diff=pred_diff.sum(), vote_diff=vote_diff.sum()))
        if not j:
            continue
        for s, i in zip(*np.nonzero(pred_diff), strict=True):
            uid = str(z["ids"][i])
            case = cases[t, uid]
            assert int(case["bounded_vote"]) == votes[active][i]
            assert int(case["base_vote"]) == votes[base][i]
            # Attach existing scored case information only. No labels are read from a data split.
            for plan in (0, j):
                now, before = new[plan], ARMS.index(OLD[plan])
                evidence = detail(z, records, plan, s, i)
                for slot, article in evidence.items():
                    differences.append(dict(
                        task=t, id=uid, date=case["date"], seed=SEEDS[s], comparator=arm,
                        target=case["target"], plan=PLANS[plan], vote_diff=bool(vote_diff[i]),
                        base_vote=votes[base][i], plan_vote=votes[now][i],
                        base_class=z["pred"][base, s, i], old_class=z["pred"][before, s, i],
                        bounded_class=z["pred"][now, s, i],
                        prior=z["p"][base, s, i].tolist(), old=z["p"][before, s, i].tolist(),
                        bounded=z["p"][now, s, i].tolist(), slot=slot, **article))


def main():
    start = monotonic()
    deps = integrity()
    if DONE.exists():
        note = read(DONE)
        assert note["inputs"] == deps
        for f, value in note["files"].items():
            assert sha(DIR / f) == value
        for t in TASKS:
            prediction(t)
        print("Verified existing review", note["utc"])
        return
    cases = {(c["task"], c["id"]): c for c in csvrows(SCORE.parent / "cases.csv")}
    assert len(cases) == 643
    records = read(INDEX)
    flow, differences = [], []
    for t in TASKS:
        review(t, prediction(t), records, cases, flow, differences)
    totals = {}
    for j, arm in enumerate(PLANS):
        matches = [row for row in flow if row["plan"] == arm]
        assert len(matches) == len(TASKS)
        sums = {k: sum(int(row[k]) for row in matches) for k in matches[0]
                if k not in ("task", "plan", "reference")}
        assert sums["n"] == 643 and sums["draws"] == 1929
        totals[arm] = sums
        flow.append(dict(task="all", plan=arm, reference=matches[0]["reference"], **sums))
    for k in ("reads", "exclusive", "prob_diff", "class_diff", "vote_diff"):
        assert totals["active"][k] == totals["equal"][k]
    files = {"flow.csv": table(DIR / "flow.csv", flow),
             "differences.csv": table(DIR / "differences.csv", differences)}
    publish(DONE, dict(inputs=deps, files=files, totals=totals, seconds=monotonic()-start, utc=utc(),
                       scope="Descriptive audit of frozen development outputs only. No re-scoring."))
    for arm in ("active", "equal", "masked", "same"):
        print(arm, totals[arm])


if __name__ == "__main__":
    main()
