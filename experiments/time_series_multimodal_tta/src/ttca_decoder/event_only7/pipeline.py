"""Build matched forecasts using only the direct 9B and the as-of event archive."""

from collections import Counter
import json
import sqlite3

import numpy as np

from events import ARMS, MAX_HOURS, align, directory, find, predict, render, request
from inference import Model
from inputs import digest, publish, read, sha, utc


class Replay:
    """Fail on a missing request. Never import torch or generate a new answer."""

    def __init__(self, path):
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        self.cache = {k: json.loads(v) for k, v in db.execute("SELECT key,result FROM replies")}
        db.close()

    def run(self, title, requests):
        keys = [Model.key(s, n) for s, n in requests]
        return [(k, self.cache[k]) for k in keys]


def searches(model, tag, rows, archive):
    pools = [archive.open(r.info.question, r.key, r.cutoff) for r in rows]
    menus = [directory(p, archive.names) for p in pools]
    first_ids = [i for i, m in enumerate(menus) if m]
    ask = [(request(rows[i].info, menus[i]), 0) for i in first_ids]
    start = dict(zip(first_ids, model.run(tag + "/first", ask), strict=True))
    steps = []
    follow = {}
    for i, (r, pool) in enumerate(zip(rows, pools, strict=True)):
        key, cmd = start.get(i, (None, None))
        first, status = find(pool, cmd)
        steps.append((key, cmd, first, status))
        if status not in ("empty", "stop"):
            for arm in ("agent", "blind"):
                follow[i, arm] = (request(r.info, menus[i], cmd, first, hide=arm == "blind"), 0)
    replies = dict(zip(follow, model.run(tag + "/second", list(follow.values())), strict=True))
    for i, (r, pool) in enumerate(zip(rows, pools, strict=True)):
        key, cmd, first, status = steps[i]
        # A deterministic, non-agentic two-result baseline with the same search API.
        auto = f"FIND ANY {MAX_HOURS} {r.info.question} {r.info.summary}"
        a, astat = find(pool, auto)
        b, bstat = find(pool, auto, a)
        groups = {"automatic": (a, b)}
        trace = dict(
            first=dict(prompt=key, answer=cmd, status=status),
            automatic=dict(status=[astat, bstat]),
            candidates=len(pool),
        )
        for arm in ("agent", "blind"):
            prompt, answer = replies.get((i, arm), (None, None))
            second, kind = find(pool, answer, first)
            groups[arm] = (first, second)
            trace[arm] = dict(prompt=prompt, answer=answer, status=kind)
        trace["articles"] = {}
        for arm, pair in groups.items():
            for p in pair:
                if p:
                    assert p in pool and p.ts < r.cutoff and p.ts + p.age == r.cutoff
            trace["articles"][arm] = [p.receipt() if p else None for p in pair]
        shown = {arm: render(pair) for arm, pair in groups.items()}
        shown["equal_agent"], shown["equal_auto"] = align(groups["agent"], groups["automatic"])
        assert len(shown["equal_agent"]) == len(shown["equal_auto"])
        trace["words"] = {
            arm: [len(x.split("\n", 1)[1].split()) for x in texts] for arm, texts in shown.items()
        }
        assert trace["words"]["equal_agent"] == trace["words"]["equal_auto"]
        yield shown, trace


def task(model, tag, rows, archive=None):
    historical = archive is not None
    roles = ARMS if historical else ("base",)
    prompts = {}
    traces = []
    for i, r in enumerate(rows):
        k = len(r.info.labels)
        prompts[i, "base"] = (predict(r.info), k)
        if historical:
            prompts[i, "series"] = (predict(r.info, summary=False), k)
    if historical:
        for i, (shown, trace) in enumerate(searches(model, tag, rows, archive)):
            h = rows[i].info
            for role, text in shown.items():
                prompts[i, role] = (predict(h, text), len(h.labels))
            traces.append(trace)
        assert len(traces) == len(rows)
    outputs = dict(zip(prompts, model.run(tag + "/forecast", list(prompts.values())), strict=True))
    assert len(outputs) == len(roles) * len(rows)
    keys = {role: [outputs[i, role][0] for i in range(len(rows))] for role in roles}
    probs = {role: [outputs[i, role][1] for i in range(len(rows))] for role in roles}
    for i, trace in enumerate(traces):
        for arm in trace["words"]:
            if not trace["words"][arm]:
                assert keys[arm][i] == keys["base"][i] and probs[arm][i] == probs["base"][i]
        if trace["articles"]["agent"] == trace["articles"]["blind"]:
            assert keys["agent"][i] == keys["blind"][i] and probs["agent"][i] == probs["blind"][i]
    return dict(
        ids=[r.uid for r in rows],
        dates=[r.date for r in rows],
        cutoffs=[r.cutoff for r in rows],
        prompts=keys,
        probs=probs,
        trace=traces,
    )


def counts(data):
    stats = Counter(missing_predictions=0, missing_answers=0)
    for result in data.values():
        p = result["probs"]
        for values in p.values():
            assert len(values) == len(result["ids"])
            stats["missing_predictions"] += sum(int(not np.isfinite(v).all()) for v in values)
        for i, trace in enumerate(result["trace"]):
            stats["assigned"] += 1
            stats["empty"] += int(not trace["candidates"])
            for key in ("first", "agent", "blind"):
                q = trace[key]
                stats[key + "_" + q["status"]] += 1
                stats[key + "_requested"] += int(q["prompt"] is not None)
                if q["prompt"] is not None:
                    stats["missing_answers"] += int(not isinstance(q["answer"], str))
            for arm in ("agent", "blind", "automatic"):
                stats[arm + "_no_documents"] += int(not trace["words"][arm])
                stats[arm + "_read"] += len(trace["words"][arm])
                stats[arm + "_words"] += sum(trace["words"][arm])
            for arm in ("agent", "blind"):
                invalid = any(trace[k]["status"] in ("scope", "format") for k in ("first", arm))
                stats[arm + "_any_invalid"] += int(invalid)
                stats[arm + "_invalid_and_no_documents"] += int(invalid and not trace["words"][arm])
            stats["different_queries"] += int(trace["agent"]["answer"] != trace["blind"]["answer"])
            stats["different_second_document"] += int(
                trace["articles"]["agent"][1] != trace["articles"]["blind"][1]
            )
            for arm in ("base", "automatic", "blind"):
                stats["class_changes_vs_" + arm] += int(np.argmax(p["agent"][i]) != np.argmax(p[arm][i]))
                stats["prob_changes_vs_" + arm] += int(p["agent"][i] != p[arm][i])
    assert stats["missing_predictions"] == stats["missing_answers"] == 0
    return dict(stats)


def issue(folder, stage, groups, model, archive, plan, preflight=None):
    assert (stage == "history") == (archive is not None) == (preflight is not None)
    folder.mkdir(exist_ok=True, parents=True)
    data = {}
    for name, rows in groups.items():
        file = folder / "tasks" / (name + ".json")
        if file.exists():
            part = read(file)
        else:
            part = task(model, stage + "/" + name, rows, archive)
            publish(file, part)
        assert part["ids"] == [r.uid for r in rows]
        data[name] = part
        print(utc(), stage, name, len(rows), "issued", flush=True)
    # Re-render all prompts and replay the durable cache, without any labels.
    replay = Replay(folder.parent / "cache.sqlite")
    for name, rows in groups.items():
        assert task(replay, stage + "/" + name, rows, archive) == data[name], name
    results = publish(folder / "forecasts.json", data)
    details = publish(folder / "counts.json", counts(data))
    seal = dict(
        stage=stage,
        plan=plan,
        preflight=preflight,
        forecast=results,
        counts=details,
        n=sum(len(v["ids"]) for v in data.values()),
    )
    publish(folder / "seal.json", seal)
    return seal


def validate(folder, stage, plan, preflight=None):
    seal = read(folder / "seal.json")
    assert seal["plan"] == plan and seal["stage"] == stage and seal["preflight"] == preflight
    assert (
        sha(folder / "forecasts.json") == seal["forecast"] and sha(folder / "counts.json") == seal["counts"]
    )
    if (folder / "scored.json").exists():
        scored = read(folder / "scored.json")
        assert scored["seal"] == digest(seal) and scored["n"] == seal["n"]
        for name, expected in scored["files"].items():
            assert sha(folder / name) == expected
    return seal
