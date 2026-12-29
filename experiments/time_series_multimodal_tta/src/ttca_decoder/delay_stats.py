"""Paired summaries for an already aligned, chronological event and case replay."""
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.stats import binomtest

import ground_data as gd
from eventcap_report import TASK, fmt, table
from ground_finish import holm
from ground_reader import metadata
from ground_score import METRICS, evaluate
from guard_decode import majority


NAMES = dict(
    llm="DeepSeek 原五例", lr="领域与原外部回归", domain="领域回归",
    static_guard="原回归受限改票", neural_guard="原残差编码器改票",
    adaptive="按事件检索并迁移案例结果", eventcap="增强摘要 TimeCAP", original="原摘要 TimeCAP",
    history_llm="原摘要仅语言票", direct_llm="直附外部证据仅语言票",
    expanded="全量新数值回归", compact="同字段精简回归", compact_guard="精简回归改票",
    expanded_guard="新数值回归改票", cases="学习距离检索", no_metric="固定距离检索",
    old_events="仅原事件字段", no_events="去检索外部字段", stale="外部字段滞后七步",
    no_encoder="去检索编码器表示",raw_labels="照搬相同案例原类别",top5="原五例频率",
    cosine="编码器余弦前32例",no_anchor="去参照量",only_anchor="只看参照量",
    all_cases="全库等权",contrast="按类各取五例", no_llm="去语言票",
    direct="直接阈值判断", direct_guard="直接阈值与语言票",fixed="仅固定距离与全库",
    learned="仅学习距离与全库",local="禁用全库",supported="仅检索分支通过技能检查时改票",
    no_transfer="保留检索与融合只取消结果迁移",without_new="去新增外源",without_external="去检索全部显式外源",
    permuted="检索外源滞后七步",simple="固定距离单独校准", old_fixed="固定距离仅原事件",
    raw_tuned="照搬原类别独立校准",lr_full="精简回归与全量回归择优",
    prior="原摘要加两组数值", encoder="仅增强编码器", fixedgate="固定距离使用主阈值",
    globalgate="全库使用主阈值", recalc="取消新增外源后重校准",
    five="五例频率同规则",transfer_all="全库迁移独立校准", cases_guard="学习距离独立校准",
    cosine_guard="余弦前32独立校准", contrast_guard="按类各五例独立校准",
    recent="仅迁移不使用外源",direct_guarded="跨阈值规则与精简回归",
)
KEYS = dict(f1="macro_f1", kappa="kappa", ba="balanced_accuracy")


def _name(key):
    return NAMES.get(key, key)


def _validate(tasks):
    main = {}
    for ds, t in tasks.items():
        ids = np.asarray(t["ids"])
        y = np.asarray(t["y"])
        if ids.ndim != 1 or ids.shape != y.shape or len(np.unique(ids)) != len(y):
            raise ValueError(f"{ds}: require one distinct ID per target")
        if not {"llm", "lr", "adaptive"} <= t["pred"].keys():
            raise ValueError(f"{ds}: missing baseline or adaptive predictions")
        k = t["n_classes"]
        main[ds] = {}
        for arm, values in t["pred"].items():
            p = np.asarray(values)
            if p.shape != (3, len(y)) or not np.isin(p, np.arange(k)).all():
                raise ValueError(f"{ds}/{arm}: invalid predictions")
            main[ds][arm] = majority(p.astype(np.int64), k)
    return main


def _summary(ds, arm, seed, a, b, y):
    correct = b == y
    changed = a != b
    fix = int((~correct & (a == y)).sum())
    hurt = int((correct & (a != y)).sum())
    return dict(dataset=ds, arm=arm, ref="llm", seed=seed, n=len(y),
                ref_correct=int(correct.sum()), changed=int(changed.sum()),
                corrected=fix, hurt=hurt, net=fix-hurt,
                wrong_to_other_wrong=int(changed.sum())-fix-hurt,
                hurt_rate=hurt/int(correct.sum()) if correct.any() else None,
                rescue_rate=fix/int((~correct).sum()) if not correct.all() else None)


def _changes(tasks, main):
    rows = []
    for ds in [*tasks, "pooled"]:
        members = [ds] if ds != "pooled" else list(tasks)
        y = np.concatenate([tasks[d]["y"] for d in members])
        for i, seed in enumerate((*gd.SEEDS, "majority")):
            def get(arm):
                return np.concatenate([main[d][arm] if seed == "majority"
                                       else tasks[d]["pred"][arm][i] for d in members])
            ref = get("llm")
            for arm in main[members[0]]:
                if arm != "llm":
                    rows.append(_summary(ds, arm, seed, get(arm), ref, y))
    return rows


def _check(result, tasks, main, pairs):
    """Cross-check point estimates and discordance counts with independent formulas."""
    agg = result["config"]["aggregate"]
    for ds, t in tasks.items():
        y = np.asarray(t["y"], dtype=int)
        for arm, p in t["pred"].items():
            direct = [gd.metrics(y, q, t["n_classes"]) for q in np.asarray(p, dtype=int)]
            for j in METRICS:
                np.testing.assert_allclose(result["scores"][ds][arm][j]["seeds"],
                                           [v[KEYS[j]] for v in direct], atol=1e-12)
    for arm, r in result["scores"][agg].items():
        for j in METRICS:
            expected = np.mean([result["scores"][d][arm][j]["seeds"] for d in tasks], axis=0)
            np.testing.assert_allclose(r[j]["seeds"], expected, atol=1e-12)
    for a, b in pairs:
        key = a + "-" + b
        counts = np.zeros(2, dtype=int)
        for ds in [*tasks, agg]:
            r = result["pairs"][ds][key]
            s = result["scores"][ds]
            for j in METRICS:
                np.testing.assert_allclose(r[j]["seeds"], np.subtract(s[a][j]["seeds"], s[b][j]["seeds"]),
                                           atol=1e-12)
            if ds == agg:
                good, bad = map(int, counts)
                m = result["pairs"]["pooled"][key]["mcnemar"]["primary"]
            else:
                y = tasks[ds]["y"]
                a_ok, b_ok = main[ds][a] == y, main[ds][b] == y
                good, bad = int((a_ok & ~b_ok).sum()), int((b_ok & ~a_ok).sum())
                counts += (good, bad)
                m = r["mcnemar"]["primary"]
            p = binomtest(good, good + bad).pvalue if good + bad else 1.
            if (good, bad, p) != (m["corrected"], m["hurt"], m["p"]):
                raise ValueError(f"McNemar mismatch on {ds}/{key}")


def _headline(result, primary):
    config = result["config"]
    agg = config["aggregate"]
    blocks = "、".join(f"{dict(weather='天气', finance='金融', healthcare='医疗').get(g,g)} {r['block']}"
                      for g, r in config["groups"].items())
    lines = ["# 外部事件检索与案例结果迁移", "",
             "[各项指标](metrics.csv) · [配对区间与检验](pairs.csv) · [逐种子改票统计](changes.csv)", "",
             "宏 F1 和平衡准确率采用百分制，κ 为原值。先按任务计分，再按任务等权。"
             "均值与样本标准差来自三个训练种子，固定语言票的差异只反映上游训练及检索变化。"
             "相同的 DeepSeek 判断只展示一次，不将生成种子视为重复试验。"
             "宏 F1 固定类别集合，平衡准确率只对实际出现的类别求平均，κ 无定义时记零。", "",
             f"差值按前者减后者，区间为 {config['reps']:,} 次配对循环时间块抽样的 95% 百分位区间。"
             f"同领域日期同步，块长按日期数计算，{blocks}。"
             "区间仅反映固定预测在样本时间轴上的不确定性。"
             "精确 McNemar 按三个训练种子的多数判决计对错，平票取首个训练种子。"
             "等权行的检验按样本合并，与任务等权的宏 F1 估计对象不同。"
             f"只对 {len(primary)} 组主比较的合并检验做 Holm 校正。", "",
             "## 自适应融合对 DeepSeek 正确判断的影响", "",
             "改错率以 DeepSeek 原本答对的样本为分母。两个不同错误类别之间的变化单独列出。"
             "此表使用三种子的多数判决，差值区间仍按三个种子的平均指标计算。", "",
             "| 任务 | 样本 | 宏 F1 差及区间 | 改对 | 改错 | 净改对 | 错转另一错 | 改错率 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in result["changes"]:
        if row["seed"] != "majority" or row["arm"] != "adaptive":
            continue
        ds = row["dataset"]
        pair = result["pairs"][agg if ds == "pooled" else ds].get("adaptive-llm")
        diff = fmt(pair, "f1", True) if pair else "—"
        rate = "—" if row["hurt_rate"] is None else f"{row['hurt_rate']:.2%}"
        name = "汇总" if ds == "pooled" else TASK.get(ds, ds)
        lines.append(f"| {name} | {row['n']} | {diff} | {row['corrected']} | {row['hurt']} | "
                     f"{row['net']:+d} | {row['wrong_to_other_wrong']} | {rate} |")
    return lines


def _tables(result, pairs, primary):
    config = result["config"]
    agg = config["aggregate"]
    scores, comparisons = [], []
    lines = _headline(result, primary)
    for ds in [agg, *config["tasks"]]:
        if ds == agg:
            n = sum(v["n"] for v in config["tasks"].values())
            title = TASK.get(ds, f"{len(config['tasks'])} 任务等权")
            support = ""
        else:
            info = config["tasks"][ds]
            n = info["n"]
            title = TASK.get(ds, ds)
            support = "，各类样本数 " + " / ".join(map(str, info["counts"]))
        lines += ["", f"## {title}，{n} 条{support}", "",
                  "| 方案 | 宏 F1 | κ | 平衡准确率 |", "|---|---:|---:|---:|"]
        estimates = result["scores"][ds]
        fixed = result["config"]["identical_llm"][ds]
        for arm in dict.fromkeys(["adaptive", "llm", "lr", *estimates]):
            r = estimates[arm]
            item = dict(dataset=ds, n=n, arm=arm, name=_name(arm))
            cells = []
            for j in METRICS:
                same = arm == "llm" and fixed
                item.update({j: r[j]["mean"], j+"_sd": None if same else r[j]["std"],
                             j+"_seeds": r[j]["seeds"]})
                value = fmt(r, j)
                cells.append(value.split(" ± ")[0] if same else value)
            scores.append(item)
            lines.append("| " + " | ".join([_name(arm), *cells]) + " |")
        lines += ["", "| 对照 | 宏 F1 差 | κ 差 | 平衡准确率差 | 改对 / 改错 | 精确 p | 校正 p |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for a, b in pairs:
            key = a + "-" + b
            r = result["pairs"][ds][key]
            m = result["pairs"]["pooled" if ds == agg else ds][key]["mcnemar"]["primary"]
            item = dict(dataset=ds, new=a, ref=b, primary=(a, b) in primary, n=n,
                        corrected=m["corrected"], hurt=m["hurt"], p=m["p"], holm=m.get("holm_p"))
            for j in METRICS:
                item.update({j: r[j]["mean"], j+"_sd": r[j]["std"], j+"_lo": r[j]["ci"][0],
                             j+"_hi": r[j]["ci"][1]})
            comparisons.append(item)
            cells = [_name(a)+" − "+_name(b), *[fmt(r, j, True) for j in METRICS],
                     f"{m['corrected']} / {m['hurt']}", f"{m['p']:.6g}",
                     f"{m['holm_p']:.6g}" if "holm_p" in m else "—"]
            lines.append("| " + " | ".join(cells) + " |")
    return scores, comparisons, lines


def report(out, tasks, pairs, primary, blocks, seed=2026, reps=5000):
    """Compute inference on frozen decisions only. No model fitting or label-file reads."""
    start = monotonic()
    out = Path(out)
    pairs, primary = list(map(tuple, pairs)), list(map(tuple, primary))
    if len(primary) != len(set(primary)) or not set(primary) <= set(pairs) or not pairs:
        raise ValueError("Primary comparisons must be distinct members of a nonempty panel")
    main = _validate(tasks)
    result = evaluate(tasks, pairs, blocks, reps=reps, seed=seed, seeds=gd.SEEDS, primary=main)
    holm(result, primary)
    config = result["config"]
    config["primary_pairs"] = primary
    config["primary"] = "majority, tie broken by first training seed"
    fixed = {}
    for ds, t in tasks.items():
        ids = np.asarray(t["ids"]).astype(str).tolist()
        config["tasks"][ds]["ids_sha256"] = sha256(json.dumps(ids).encode()).hexdigest()
        votes = np.asarray(t["pred"]["llm"])
        fixed[ds] = bool((votes == votes[0]).all())
    fixed[config["aggregate"]] = all(fixed.values())
    config["identical_llm"] = fixed
    result["changes"] = _changes(tasks, main)
    _check(result, tasks, main, pairs)
    scores, comparisons, lines = _tables(result, pairs, primary)
    result["seconds"] = monotonic()-start
    directory = out/"tables"
    destination = out/"scores"/"results.json"
    directory.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for path in [destination, *(directory/p for p in ("REPORT.md","metrics.csv","pairs.csv","changes.csv"))]:
        if path.exists():
            raise FileExistsError(path)
    metadata(destination, result)
    for name, rows in (("metrics", scores), ("pairs", comparisons), ("changes", result["changes"])):
        table(directory/(name+".csv"), rows)
    with (directory/"REPORT.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(lines)+"\n")
    return result
