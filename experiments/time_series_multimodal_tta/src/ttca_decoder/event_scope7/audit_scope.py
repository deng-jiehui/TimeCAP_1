"""Describe the previously scored 643 training rows. No forecasts or labels are regenerated."""
from collections import Counter
from time import monotonic
import numpy as np

from scope_io import (HERE, TASKS, SEEDS, AUDIT, PAST_SCORE, csvrows, sha, publish, table,
                      utc, earlier_prediction, parents, docs, verify_files, vote)
from archive_facts import areas, extract, location, timing

REASONS = ("absent", "unrelated", "ambiguous", "opposite_or_zero", "accepted")
PLANS = ("active", "equal", "masked", "same")
FLAGS = ("rejected", "unrelated", "ambiguous", "opposite_or_zero", "accepted", "fresh",
         "past", "fresh_past", "disjoint", "overlap", "outside", "unrelated_unknown",
         "fresh_past_outside", "unspecified", "prob_same", "better", "worse", "fix", "harm",
         "old_better", "old_worse", "old_fix", "old_harm")


def category(reason, time, place):
    # Partition prior rejections by their observed reason before describing overlaps.
    if reason != "unrelated":
        return reason
    if place == "outside":
        return "unrelated_outside"
    if time in ("past_observation", "disjoint"):
        return "unrelated_past_or_disjoint"
    return "unrelated_unspecified_cause"


def contrast(z, articles, case, plan):
    """First vs prior, second vs same first. Compare frozen paths only, not hypothetical readings."""
    idx = list(z["plans"]).index(plan)
    other = list(z["plans"]).index("equal" if plan == "active" else "active")
    arms = list(z["arms"])
    target = areas(case["task"])
    i = case["i"]
    cut = int(z["times"][i])
    y = int(case["target"])
    real = np.eye(z["p"].shape[-1])[y]
    for s, seed in enumerate(SEEDS):
        read = z["documents"][idx, s, i]
        for slot, key in enumerate(read):
            if key < 0:
                continue
            pos = (idx, s, i, slot)
            e = articles[int(key)]
            place = location(e, target)
            time = timing(e, cut, cut + 86400)
            age = z["age"][pos]
            assert 0 < age <= 336 and age == (cut - e.available) / 3600
            reason = REASONS[z["reason"][pos]]
            shared_first = z["documents"][idx, s, i, 0] == z["documents"][0, s, i, 0]
            comparable = (plan == "active" or (shared_first and slot == 1))
            row = dict(task=case["task"], id=case["id"], date=case["date"], seed=seed,
                       plan=plan, slot=slot+1, doc=key, hours=age, source_type=e.kind,
                       latest_observation=e.newest_date, place=place, time=time, reason=reason,
                       exclusive=int(key not in z["documents"][other, s, i]),
                       margin=z["margin"][pos], strength=z["strength"][pos],
                       category=category(reason, time, place), comparable=int(comparable))
            past, outside = time == "past_observation", place == "outside"
            row.update(rejected=reason != "accepted", fresh=age <= 24, past=past, outside=outside,
                       disjoint=time == "disjoint", overlap=time == "overlap", fresh_past=age <= 24 and past,
                       fresh_past_outside=age <= 24 and past and outside,
                       unrelated_unknown=reason == "unrelated" and time == "unknown" and place == "unknown",
                       unspecified=time == "unknown")
            for name in REASONS[1:]:
                row[name] = reason == name
            for prefix, tag in (("bounded_", ""), ("legacy_", "old_")):
                if not comparable:
                    continue
                before = arms.index("base" if slot == 0 else prefix+"first")
                after = arms.index(prefix+("first" if slot == 0 else plan))
                p, q = z["p"][[before, after], s, i]
                u, v = z["pred"][[before, after], s, i]
                gain = .5 * (((real-p)**2).sum() - ((real-q)**2).sum())
                row.update({tag+"prob_same": np.max(np.abs(q-p)) <= 1.e-10,
                            tag+"better": gain > 1.e-10, tag+"worse": gain < -1.e-10,
                            tag+"fix": u != y and v == y, tag+"harm": u == y and v != y,
                            tag+"gain": float(gain)})
            for name in FLAGS:
                row[name] = int(row[name]) if name in row else ""
            for name in ("gain", "old_gain", "old_prob_same"):
                row.setdefault(name, "")
            yield row


def summary(rows, **labels):
    pairs = [x for x in rows if x["comparable"]]
    fields = {k: sum(int(x[k]) for x in rows if x[k] != "") for k in FLAGS}
    return dict(**labels, reads=len(rows), paired=len(pairs), **fields)


def main():
    past = parents()
    code = {name:sha(HERE/name) for name in ("audit_scope.py", "scope_io.py", "archive_facts.py")}
    if AUDIT.exists():
        note = verify_files(AUDIT)
        assert note["parents"] == past and note["code"] == code
        print("verified existing diagnosis", note["utc"])
        return
    start = monotonic()
    saved = csvrows(PAST_SCORE.parent / "cases.csv")
    cases = {(x["task"], x["id"]): x for x in saved}
    assert len(cases) == 643
    records = docs()
    rows, flips = [], []
    for t in TASKS:
        z = earlier_prediction(t)
        articles = {k:extract(records[k]) for k in np.unique(z["documents"]) if k >= 0}
        votes = {name:vote(z["pred"][list(z["arms"]).index(name)], z["p"].shape[-1])
                 for name in ("base", "bounded_active", "bounded_equal", "bounded_first")}
        for i, uid in enumerate(z["ids"]):
            case = dict(cases[t, uid], i=i)
            assert votes["bounded_active"][i] == int(case["bounded_vote"])
            assert votes["base"][i] == int(case["base_vote"])
            for plan in PLANS:
                detail = list(contrast(z, articles, case, plan))
                rows.extend(detail)
                if plan != "active":
                    continue
                if any(v[i] != votes["bounded_active"][i] for v in votes.values()):
                    keep = [x for x in detail if x["accepted"]]
                    flips.append(dict(task=t, id=uid, date=case["date"], target=case["target"],
                                      **{name:v[i] for name,v in votes.items()},
                                      retained=len(keep), past=sum(x["past"] for x in keep),
                                      outside=sum(x["outside"] for x in keep),
                                      reports=sorted(set(int(x["doc"]) for x in keep))))
    totals = []
    for plan in PLANS:
        plan_rows = [x for x in rows if x["plan"] == plan]
        for view in ("all","exclusive","second","rejected","fresh_rejected","accepted"):
            group = [x for x in plan_rows if view == "all" or
                     (view == "second" and x["slot"] == 2) or
                     (view == "fresh_rejected" and x["fresh"] and x["rejected"]) or
                     (view in ("exclusive","rejected","accepted") and x[view])]
            for k in ("all", *sorted(set(x["category"] for x in group))):
                subset = [x for x in group if k == "all" or x["category"] == k]
                totals.append(summary(subset, plan=plan, view=view, category=k))
    allrows = [x for x in rows if x["plan"] == "active"]
    assert len(allrows) == 2933 and sum(x["accepted"] for x in allrows) == 439
    assert sum(x["exclusive"] for x in allrows) == 1349
    assert sum(x["accepted"] * x["exclusive"] for x in allrows) == 156
    assert sum(x["rejected"] and not x["prob_same"] for x in allrows) == 0
    bytask = [summary([x for x in allrows if x["task"]==t], task=t) for t in TASKS]
    out = dict(reads=rows, totals=totals, tasks=bytask, flips=flips)
    files = {k+".csv":table(AUDIT.parent/(k+".csv"), v) for k,v in out.items()}
    publish(AUDIT, dict(parents=past, code=code, files=files, utc=utc(), seconds=monotonic()-start,
            scope="only 643 archived calibration origins; no new labels or predictions",
            timing="issue and observation differ; no claim of zero indirect predictive value",
            comparison="active and matched first controls only, first vs base, next vs first; no causal attribution"))
    for row in totals:
        if row["plan"]=="active" and row["view"]=="all":
            print(row["category"], *(row[k] for k in ("reads","fresh_past","outside","better","worse",
                    "fix","harm","old_better","old_worse","old_fix","old_harm")))


if __name__ == "__main__":
    main()
