"""Event-only experiment. Execution is resumable and frozen outputs are never overwritten."""

import argparse
import csv
import fcntl
import json
import time

import numpy as np

from inputs import (
    HERE,
    OUT,
    PINS,
    REVISION,
    SEED,
    LIMIT,
    WORDS,
    MAX_HOURS,
    check_sources,
    publish,
    read,
    sha,
    utc,
    windows,
)
from events import ARMS, PRIMARY, EXTRA, Archive, predict
from inference import ALLOWED, MAX_BATCH, TOKEN_BUDGET, Model, weights
from pipeline import Replay, task, issue, validate, counts
from scores import BLOCKS, REPS, grade

NAMES = {
    "series": "纯时序",
    "base": "时序和摘要",
    "automatic": "自动检索",
    "blind": "追问时遮蔽首条正文",
    "agent": "自主搜索",
    "equal_agent": "等量自主搜索",
    "equal_auto": "等量自动检索",
}


def design():
    files = sorted(
        [p for p in HERE.glob("*.py") if not p.name.startswith("test_")]
        + [HERE / "run.sh", HERE / "requirements.txt", HERE / "PROTOCOL.md"]
    )
    return dict(
        model="Qwen/Qwen3.5-9B",
        revision=REVISION,
        weights=weights(),
        seed=SEED,
        decode=dict(
            temperature=0,
            top_p=1,
            thinking=False,
            classification="one constrained letter",
            max_query_tokens=LIMIT,
            batch=MAX_BATCH,
            token_budget=TOKEN_BUDGET,
        ),
        arms=ARMS,
        primary=PRIMARY,
        diagnostics=EXTRA,
        scope="public events only",
        search_limit=2,
        hours=MAX_HOURS,
        words=WORDS,
        calibration=1067,
        historical_validation=881,
        test=False,
        selection=False,
        bootstrap=REPS,
        blocks=BLOCKS,
        regular_inputs=False,
        sources={str(k): v for k, v in PINS.items()},
        code={p.name: sha(p) for p in files},
    )


def probe(physical):
    dest = OUT / "probe_series"
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "complete.json").exists():
        print(read(dest / "complete.json"))
        return
    now = time.monotonic()
    cases = [rows[i] for rows in windows("cal").values() for i in (0, len(rows) // 2, -1)]
    model = Model(dest / "cache.sqlite", physical)
    answers = model.run(
        "series-check", [(predict(r.info, summary=False), len(r.info.labels)) for r in cases]
    )
    assert all(
        np.isfinite(v).all() and len(v) == len(r.info.labels) and abs(sum(v) - 1) < 1e-10
        for r, (_, v) in zip(cases, answers, strict=True)
    )
    import torch

    note = dict(
        n=len(answers),
        hardware=model.device,
        maximum_mib=torch.cuda.max_memory_allocated() / 2**20,
        seconds=time.monotonic() - now,
        utc=utc(),
        labels_read=False,
    )
    publish(dest / "complete.json", note)
    print(note)
    model.close()


def report(folder):
    def sheet(name):
        with (folder / name).open() as f:
            return [r for r in csv.DictReader(f) if r["dataset"] == "equal7"]

    rows = sheet("metrics.csv")
    diffs = sheet("paired.csv")
    records = read(folder / "counts.json")
    content = [
        "# 仅检索外部事件的 9B 消融",
        "",
        "原七项 881 条历史验证样本全部配对。该段曾被早期研究使用。未打开原论文测试或锁定选择段。",
        "同一模型读取原始时序，除纯时序诊断外均附同一历史摘要。所有方案均不接入常规外部读数。",
        "各任务等权，除 κ 外为百分数。确定性解码只计一次。",
        "",
        "| 方法 | 宏 F1 | κ | 平衡准确率 | 准确率 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        f, k, b, a = [float(r[x]) for x in ("f1", "kappa", "ba", "accuracy")]
        content.append(f"| {NAMES[r['arm']]} | {100 * f:.3f} | {k:.3f} | {100 * b:.3f} | {100 * a:.3f} |")
    content += [
        "",
        "差值为左侧减右侧的宏 F1，单位为百分点。主块长 4，配对时间块重采样 20,000 次。"
        "三项主比较同时校正。精确 McNemar 检验仅反映分类正确与否。",
        "",
        "| 比较 | 差值 | 95% 区间 | 校正区间 | 改对 / 改错 | p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    passed = []
    for d in diffs:
        if int(d["block"]) != BLOCKS[0] or d["metric"] != "f1":
            continue

        def ci(prefix):
            if not d[prefix + "low"]:
                return "—"
            return f"[{100 * float(d[prefix + 'low']):+.3f}, {100 * float(d[prefix + 'high']):+.3f}]"

        if d["sim_low"]:
            passed.append(float(d["sim_low"]) > 0)
        content.append(
            f"| {NAMES[d['left']]} − {NAMES[d['right']]} | {100 * float(d['center']):+.3f} | {ci('')} | {ci('sim_')} | {d['fixes']} / {d['harms']} | {float(d['mcnemar_p']):.5g} |"
        )
    assert len(passed) == len(PRIMARY)
    verdict = (
        "三项主比较在本段的校正下界均高于零。结论仅限所列对照和本段样本。"
        if all(passed)
        else "三项主比较未同时通过，数据不足以证明自主搜索具有独立且稳定的精度收益。"
    )
    content += [
        "",
        verdict,
        "",
        f"全部 {records['assigned']} 条中，目录为空 {records['empty']} 条。"
        f"自主搜索有 {records['agent_any_invalid']} 条存在无效指令，{records['agent_no_documents']} 条无材料，"
        f"其中 {records['agent_invalid_and_no_documents']} 条同时存在无效指令。无材料时使用同一无事件预测。"
        f"自动检索和遮蔽组分别有 {records['automatic_no_documents']} 条、{records['blind_no_documents']} 条无材料。",
        "",
        f"遮蔽只隐藏追问时的首条正文，保留首问、命中状态、来源和相对时间，最终预测照常读取两次命中的正文。"
        f"两组有 {records['different_queries']} 条第二次指令不同，{records['different_second_document']} 条第二条材料不同，"
        f"{records['class_changes_vs_blind']} 条最终预测类别不同。",
        "",
        "完整表含校准预检标记的负对照任务，不据此筛选方法。单一类别的任务无法估计 AUROC。"
        "分组和来源均以历史档案为限，不能据此推断实时联网表现。",
        "",
        "[校准预检](../cal/metrics.csv) · [逐任务指标](metrics.csv) · [差值与敏感性](paired.csv) · [实际调用统计](counts.json)",
    ]
    return publish(folder / "结果.md", "\n".join(content) + "\n")


def run(physical, audit):
    plan = design()
    if audit:
        assert read(OUT / "plan.json") == json.loads(json.dumps(plan))
    else:
        publish(OUT / "plan.json", plan)
        publish(OUT / "PROTOCOL.md", (HERE / "PROTOCOL.md").read_text())
        for name, pin in plan["code"].items():
            assert publish(OUT / "implementation" / name, (HERE / name).read_text()) == pin
    signature = sha(OUT / "plan.json")
    model = None
    preflight = None
    for stage in ("cal", "history"):
        tick = time.monotonic()
        folder = OUT / stage
        groups = windows(stage)
        done = (folder / "seal.json").exists()
        if audit or done:
            seal = validate(folder, stage, signature, preflight)
        if audit:
            assert (folder / "scored.json").is_file()
            data = read(folder / "forecasts.json")
            assert counts(data) == read(folder / "counts.json")
            archive = Archive() if stage == "history" else None
            replay = Replay(OUT / "cache.sqlite")
            for name, rows in groups.items():
                assert task(replay, name, rows, archive) == data[name]
        else:
            if not done:
                if model is None:
                    model = Model(OUT / "cache.sqlite", physical)
                archive = Archive() if stage == "history" else None
                seal = issue(folder, stage, groups, model, archive, signature, preflight)
                assert validate(folder, stage, signature, preflight) == seal
            if stage == "history" and model is not None:
                model.close()
                model = None
            grade(folder, stage, groups, seal)
            validate(folder, stage, signature, preflight)
        print(
            utc(),
            stage,
            "verified",
            seal["n"],
            "stage seconds",
            round(time.monotonic() - tick, 1),
            flush=True,
        )
        if stage == "cal":
            preflight = sha(folder / "scored.json")
    if not audit:
        summary = report(OUT / "history")
        publish(
            OUT / "complete.json",
            dict(plan=signature, cal=preflight, history=sha(OUT / "history/scored.json"), report=summary),
        )
    final = read(OUT / "complete.json")
    assert final == dict(
        plan=signature,
        cal=preflight,
        history=sha(OUT / "history/scored.json"),
        report=sha(OUT / "history/结果.md"),
    )
    print(utc(), "complete", OUT / "history/结果.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "probe", "run", "audit"))
    parser.add_argument("--physical", type=int, choices=ALLOWED, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    check_sources()
    print(utc(), "source files verified", flush=True)
    if args.action == "check":
        design()
        pools = Archive()
        for stage in ("cal", "history"):
            groups = windows(stage)
            sizes = [len(pools.open(r.info.question, r.key, r.cutoff)) for v in groups.values() for r in v]
            print(stage, "assigned", len(sizes), "empty", sizes.count(0), "largest pool", max(sizes))
        return
    if args.action == "audit":
        run(args.physical, True)
        return
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "probe":
            probe(args.physical)
        else:
            begin = time.monotonic()
            run(args.physical, False)
            print(utc(), "run seconds", round(time.monotonic() - begin, 1), flush=True)


if __name__ == "__main__":
    main()
