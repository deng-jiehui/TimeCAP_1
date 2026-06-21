import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

import evaluate_released_predictions as released_eval
from encoder.result_utils import classification_metrics


EXPECTED_ENCODER_DATASETS = [
    "weather_hs",
    "weather_ny",
    "weather_sf",
    "finance_nikkei",
    "finance_sp500",
    "healthcare_mortality",
    "healthcare_positive",
]

RELEASED_METHODS = ["time", "text", "in_context"]
COMBINED_METHODS = ["time", "text", "in_context", "encoder"]

PAPER_ITEM_NOTES = {
    "released_prediction_metrics.csv": "Closest paper item: Table 2 (main results). This is a derived offline re-evaluation of the released GPT prediction files, not a direct copy of the paper table.",
    "encoder_metrics.csv": "Closest paper item: Table 2 (main results). This is a derived summary of the reproduced encoder runs on the TEST split when available.",
    "encoder_all_metrics.csv": "No direct paper table counterpart. This keeps the ALL-split encoder metrics for diagnostic/reference use.",
    "combined_metrics.csv": "Closest paper item: Table 2 (main results). This is a custom combined summary across released prediction files and reproduced encoder runs.",
    "released_f1_macro.png": "Closest paper item: Table 2. Custom bar chart derived from released prediction files; no direct paper figure counterpart.",
    "encoder_f1_macro.png": "No direct paper figure counterpart. Custom summary of reproduced encoder results.",
    "combined_f1_macro.png": "Closest paper item: Table 2. Custom comparison figure; not a direct paper figure.",
    "combined_f1_micro.png": "Closest paper item: Table 2. Custom comparison figure; not a direct paper figure.",
    "confusion_matrices": "No direct paper figure counterpart. These are custom diagnostic figures for the reproduced runs.",
}

PAPER_TABLE2_TIMECP_F1 = {
    "weather_ny": 0.625,
    "weather_sf": 0.603,
    "weather_hs": 0.544,
    "finance_sp500": 0.330,
    "finance_nikkei": 0.364,
    "healthcare_mortality": 0.842,
    "healthcare_positive": 0.949,
}

PAPER_TABLE2_TIMECAP_F1 = {
    "weather_ny": 0.676,
    "weather_sf": 0.632,
    "weather_hs": 0.614,
    "finance_sp500": 0.398,
    "finance_nikkei": 0.428,
    "healthcare_mortality": 0.947,
    "healthcare_positive": 0.962,
}

PAPER_TABLE3_PROMPT_TIME_TEXT_F1 = {
    "weather_ny": 0.641,
    "weather_sf": 0.626,
    "weather_hs": 0.578,
    "finance_sp500": 0.341,
    "finance_nikkei": 0.401,
    "healthcare_mortality": 0.947,
    "healthcare_positive": 0.961,
}


def _released_rows(root: Path):
    specs = [
        ("weather_hs", lambda method: released_eval._weather_entries(root, method, "hs")),
        ("weather_ny", lambda method: released_eval._weather_entries(root, method, "ny")),
        ("weather_sf", lambda method: released_eval._weather_entries(root, method, "sf")),
        ("finance_nikkei", lambda method: released_eval._finance_entries(root, method, "nikkei")),
        ("finance_sp500", lambda method: released_eval._finance_entries(root, method, "sp500")),
        ("healthcare_mortality", lambda method: released_eval._healthcare_entries(root, method, "mortality")),
        ("healthcare_positive", lambda method: released_eval._healthcare_entries(root, method, "positive")),
    ]

    rows = []
    for dataset, loader in specs:
        for method in RELEASED_METHODS:
            metrics = released_eval._collect_dataset_metrics(list(loader(method)))
            rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "n": metrics["n"],
                    "accuracy": metrics["accuracy"],
                    "f1_micro": metrics["f1_micro"],
                    "f1_macro": metrics["f1_macro"],
                }
            )
    return rows


def _encoder_rows(root: Path):
    results_root = root / "encoder" / "results"
    rows = []
    for dataset in EXPECTED_ENCODER_DATASETS:
        pattern = re.compile(re.escape(dataset) + r"_bert_seed\d+_el\d+_dim\d+_lr[^/]+$")
        for path in sorted(results_root.iterdir()):
            if not path.is_dir() or not pattern.match(path.name):
                continue
            preferred_split = "test" if (path / "test_metrics.npy").exists() else "all"
            metrics_path = path / f"{preferred_split}_metrics.npy"
            true_path = path / f"{preferred_split}_true.npy"
            pred_path = path / f"{preferred_split}_pred.npy"
            prob_path = path / f"{preferred_split}_prob.npy"

            if not metrics_path.exists():
                metrics_path = path / "metrics.npy"
                true_path = path / "true.npy"
                pred_path = path / "pred.npy"
                prob_path = path / "prob.npy"
                preferred_split = "all"
            if not metrics_path.exists():
                continue

            metrics = np.load(metrics_path)
            accuracy = float(metrics[0])
            f1_micro = float(metrics[1] if len(metrics) > 2 else metrics[0])
            f1_macro = float(metrics[2] if len(metrics) > 2 else metrics[1])
            auroc = float(metrics[3]) if len(metrics) > 3 else float("nan")
            rows.append(
                {
                    "dataset": dataset,
                    "method": "encoder",
                    "n": len(np.load(true_path)),
                    "accuracy": accuracy,
                    "f1_micro": f1_micro,
                    "f1_macro": f1_macro,
                    "auroc": auroc,
                    "eval_split": preferred_split,
                    "result_dir": str(path),
                }
            )
    return rows


def _encoder_all_rows(root: Path):
    results_root = root / "encoder" / "results"
    rows = []
    for dataset in EXPECTED_ENCODER_DATASETS:
        pattern = re.compile(re.escape(dataset) + r"_bert_seed\d+_el\d+_dim\d+_lr[^/]+$")
        for path in sorted(results_root.iterdir()):
            if not path.is_dir() or not pattern.match(path.name):
                continue
            true_path = path / "all_true.npy"
            pred_path = path / "all_pred.npy"
            prob_path = path / "all_prob.npy"
            metrics_path = path / "all_metrics.npy"

            if not (true_path.exists() and pred_path.exists() and prob_path.exists()):
                true_path = path / "true.npy"
                pred_path = path / "pred.npy"
                prob_path = path / "prob.npy"
                metrics_path = path / "metrics.npy"

            if not (true_path.exists() and pred_path.exists() and prob_path.exists()):
                continue

            if metrics_path.exists():
                metrics = np.load(metrics_path)
                accuracy = float(metrics[0])
                f1_micro = float(metrics[1] if len(metrics) > 2 else metrics[0])
                f1_macro = float(metrics[2] if len(metrics) > 2 else metrics[1])
                auroc = float(metrics[3]) if len(metrics) > 3 else float("nan")
            else:
                bundle = classification_metrics(np.load(true_path), np.load(pred_path), np.load(prob_path))
                accuracy = bundle["accuracy"]
                f1_micro = bundle["f1_micro"]
                f1_macro = bundle["f1_macro"]
                auroc = bundle["auroc"]

            rows.append(
                {
                    "dataset": dataset,
                    "method": "encoder",
                    "n": len(np.load(true_path)),
                    "accuracy": accuracy,
                    "f1_micro": f1_micro,
                    "f1_macro": f1_macro,
                    "auroc": auroc,
                    "eval_split": "all",
                    "result_dir": str(path),
                }
            )
    return rows


def _write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _plot_grouped_bar(path: Path, rows, methods, metric, title):
    datasets = EXPECTED_ENCODER_DATASETS
    data = {
        (row["dataset"], row["method"]): row[metric]
        for row in rows
    }

    x = np.arange(len(datasets))
    width = 0.18 if len(methods) == 4 else 0.22

    fig, ax = plt.subplots(figsize=(14, 6))
    for idx, method in enumerate(methods):
        values = [data.get((dataset, method), np.nan) for dataset in datasets]
        offset = (idx - (len(methods) - 1) / 2) * width
        ax.bar(x + offset, values, width=width, label=method)

    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=25, ha="right")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1.0)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_confusion_matrices(root: Path, encoder_rows, out_dir: Path):
    label_names = {
        "weather_hs": ["not rain", "rain"],
        "weather_ny": ["not rain", "rain"],
        "weather_sf": ["not rain", "rain"],
        "finance_nikkei": ["decrease", "neutral", "increase"],
        "finance_sp500": ["decrease", "neutral", "increase"],
        "healthcare_mortality": ["not exceed", "exceed"],
        "healthcare_positive": ["not exceed", "exceed"],
    }

    out_dir.mkdir(parents=True, exist_ok=True)

    for row in encoder_rows:
        result_dir = Path(row["result_dir"])
        split = row.get("eval_split", "all")
        true_path = result_dir / f"{split}_true.npy"
        pred_path = result_dir / f"{split}_pred.npy"
        if not true_path.exists() or not pred_path.exists():
            true_path = result_dir / "true.npy"
            pred_path = result_dir / "pred.npy"
        y_true = np.load(true_path)
        y_pred = np.load(pred_path)
        labels = list(range(len(label_names[row["dataset"]])))
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        fig, ax = plt.subplots(figsize=(5, 4))
        disp = ConfusionMatrixDisplay(cm, display_labels=label_names[row["dataset"]])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{row['dataset']} confusion matrix ({split.upper()})")
        fig.tight_layout()
        fig.savefig(out_dir / f"{row['dataset']}_confusion_matrix.png", dpi=200)
        plt.close(fig)


def _write_report(path: Path, released_rows, encoder_rows):
    released_by_dataset = {(row["dataset"], row["method"]): row for row in released_rows}
    encoder_by_dataset = {row["dataset"]: row for row in encoder_rows}
    encoder_split_summary = sorted({row.get("eval_split", "all") for row in encoder_rows})
    encoder_split_text = ", ".join(split.upper() for split in encoder_split_summary)

    lines = [
        "# TimeCAP Reproduction Report",
        "",
        "## 论文图表含义",
        "",
        "- Figure 1: 使用 LLM 进行时间序列事件预测的三类方案对比，包括现有的直接预测方法、TIMECP，以及 TIMECAP。",
        "- Figure 2: (a) 多模态编码器结构；(b) 时间序列模态与文本模态的样本级相似性模式。",
        "- Figure 3: TIMECAP 可解释性的案例分析，包含隐式解释与显式解释。",
        "- Figure 4: 在不同训练比例下，TIMECAP 相比 PatchTST 与 GPT4TS 的性能对比；当训练比例为 0% 时，使用 TIMECP。",
        "- Table 2: TIMECP、TIMECAP 及各类基线在七个真实数据集上的 F1 与 AUROC 主结果表。",
        "",
        "论文来源：",
        "",
        "- arXiv: https://arxiv.org/abs/2502.11418",
        "- AAAI: https://ojs.aaai.org/index.php/AAAI/article/view/33989",
        "",
        "## Paper Item Mapping",
        "",
        "- Paper Figure 1: 框架总览图。当前仓库没有自动生成同款示意图，因此这里未按论文原样复现。",
        "- Paper Figure 2: 多模态编码器与相似性示意图。当前仓库没有直接导出该图的脚本，因此这里未按论文原样复现。",
        "- Paper Figure 3: 可解释性案例图。该图需要特定样本和论文中的可视化流程，当前未按论文原样复现。",
        "- Paper Figure 4: 不同训练比例下的鲁棒性实验图。当前尚未额外重跑各训练比例实验，因此未按论文原样复现。",
        "- Paper Table 2: 主结果表。我们当前保存的 CSV 汇总和柱状图，是最接近 Table 2 的复现结果展示。",
        "",
        "## Saved Artifact Notes",
        "",
        f"- `released_prediction_metrics.csv`: {PAPER_ITEM_NOTES['released_prediction_metrics.csv']}",
        f"- `encoder_metrics.csv`: {PAPER_ITEM_NOTES['encoder_metrics.csv']}",
        f"- `encoder_all_metrics.csv`: {PAPER_ITEM_NOTES['encoder_all_metrics.csv']}",
        f"- `combined_metrics.csv`: {PAPER_ITEM_NOTES['combined_metrics.csv']}",
        f"- `figures/released_f1_macro.png`: {PAPER_ITEM_NOTES['released_f1_macro.png']}",
        f"- `figures/encoder_f1_macro.png`: {PAPER_ITEM_NOTES['encoder_f1_macro.png']}",
        f"- `figures/combined_f1_macro.png`: {PAPER_ITEM_NOTES['combined_f1_macro.png']}",
        f"- `figures/combined_f1_micro.png`: {PAPER_ITEM_NOTES['combined_f1_micro.png']}",
        f"- `figures/confusion_matrices/*.png`: {PAPER_ITEM_NOTES['confusion_matrices']}",
        "",
        f"- 当前 `encoder_metrics.csv` 使用的评测切分：{encoder_split_text}",
        "- 公开发布的 GPT 预测文件只包含离散标签，不包含置信分数，因此无法从这些文件恢复 AUROC。",
        "",
        "## Embedded Result Figures",
        "",
        "论文中的主定量结果集中在 Table 2。",
        "下面这些图片是当前仓库复现后保存下来的结果图，我已经直接嵌入到这个 Markdown 里，方便查看。",
        "",
        "### Released Prediction F1 Macro",
        "",
        "对应关系：最接近论文 Table 2，但这是基于公开预测文件重新统计得到的派生图，不是论文原图。",
        "",
        "![Released Prediction F1 Macro](figures/released_f1_macro.png)",
        "",
        "### Encoder F1 Macro",
        "",
        "对应关系：论文中没有直接对应的同款图。这张图是对复现得到的编码器结果做的自定义汇总。",
        "",
        "![Encoder F1 Macro](figures/encoder_f1_macro.png)",
        "",
        "### Combined F1 Macro",
        "",
        "对应关系：最接近论文 Table 2。这张图把公开预测结果和编码器复现结果放在一起做对比，属于自定义复现图。",
        "",
        "![Combined F1 Macro](figures/combined_f1_macro.png)",
        "",
        "### Combined F1 Micro",
        "",
        "对应关系：最接近论文 Table 2。这张图是 F1-micro 版本的自定义对比图。",
        "",
        "![Combined F1 Micro](figures/combined_f1_micro.png)",
        "",
        "## Embedded Diagnostic Figures",
        "",
        "下面这些混淆矩阵是我额外补的诊断图，用来帮助分析复现后的分类效果。",
        "它们不对应论文 PDF 里的某一张原图。",
        "",
        "### Weather HS Confusion Matrix",
        "",
        "![Weather HS Confusion Matrix](figures/confusion_matrices/weather_hs_confusion_matrix.png)",
        "",
        "### Weather NY Confusion Matrix",
        "",
        "![Weather NY Confusion Matrix](figures/confusion_matrices/weather_ny_confusion_matrix.png)",
        "",
        "### Weather SF Confusion Matrix",
        "",
        "![Weather SF Confusion Matrix](figures/confusion_matrices/weather_sf_confusion_matrix.png)",
        "",
        "### Finance Nikkei Confusion Matrix",
        "",
        "![Finance Nikkei Confusion Matrix](figures/confusion_matrices/finance_nikkei_confusion_matrix.png)",
        "",
        "### Finance SP500 Confusion Matrix",
        "",
        "![Finance SP500 Confusion Matrix](figures/confusion_matrices/finance_sp500_confusion_matrix.png)",
        "",
        "### Healthcare Mortality Confusion Matrix",
        "",
        "![Healthcare Mortality Confusion Matrix](figures/confusion_matrices/healthcare_mortality_confusion_matrix.png)",
        "",
        "### Healthcare Positive Confusion Matrix",
        "",
        "![Healthcare Positive Confusion Matrix](figures/confusion_matrices/healthcare_positive_confusion_matrix.png)",
        "",
        "## Final Encoder Results",
        "",
        f"下面这张表优先使用 `{encoder_split_text}` 口径的 encoder 结果。",
        "",
        "| Dataset | Encoder F1-Micro | Encoder F1-Macro | Encoder AUROC | Time | Text | In-context |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for dataset in EXPECTED_ENCODER_DATASETS:
        enc = encoder_by_dataset.get(dataset)
        time_row = released_by_dataset.get((dataset, "time"))
        text_row = released_by_dataset.get((dataset, "text"))
        inctx_row = released_by_dataset.get((dataset, "in_context"))
        lines.append(
            f"| {dataset} | "
            f"{enc['f1_micro']:.4f} | {enc['f1_macro']:.4f} | {enc['auroc']:.4f} | "
            f"{time_row['f1_macro']:.4f} | {text_row['f1_macro']:.4f} | {inctx_row['f1_macro']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 与论文差异分析",
            "",
            "### 1. TimeCP 基本复现成功",
            "",
            "下表对比了本地 `gpt_predict_text` 复算结果与论文 Table 2 中 TimeCP 的 F1。",
            "",
            "| Dataset | 本地 text F1 | 论文 TimeCP F1 | 差值 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for dataset in PAPER_TABLE2_TIMECP_F1:
        ours = released_by_dataset[(dataset, "text")]["f1_macro"]
        paper = PAPER_TABLE2_TIMECP_F1[dataset]
        lines.append(f"| {dataset} | {ours:.4f} | {paper:.3f} | {ours - paper:+.4f} |")

    lines.extend(
        [
            "",
            "结论：`text` 列与论文 TimeCP 只存在千分位量级误差，说明公开发布的 `gpt_predict_text` 文件与论文主表中的 TimeCP 基本一致。",
            "",
            "### 2. `gpt_predict_in-context` 不能直接视为论文 Table 2 的最终 TimeCAP",
            "",
            "下表对比了本地 `gpt_predict_in-context` 与论文 Table 2 中 TimeCAP 的 F1。",
            "",
            "| Dataset | 本地 in-context F1 | 论文 TimeCAP F1 | 差值 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for dataset in PAPER_TABLE2_TIMECAP_F1:
        ours = released_by_dataset[(dataset, "in_context")]["f1_macro"]
        paper = PAPER_TABLE2_TIMECAP_F1[dataset]
        lines.append(f"| {dataset} | {ours:.4f} | {paper:.3f} | {ours - paper:+.4f} |")

    lines.extend(
        [
            "",
            "继续对照论文 Table 3 后可以看到，本地 `in-context` 在大多数数据集上更接近论文中的 `Prompt: Time+Text`，而不是 Table 2 的最终 TimeCAP。",
            "",
            "| Dataset | 本地 in-context F1 | 论文 Table 3 Prompt: Time+Text | 差值 |",
            "| --- | ---: | ---: | ---: |",
        ]
    )

    for dataset in PAPER_TABLE3_PROMPT_TIME_TEXT_F1:
        ours = released_by_dataset[(dataset, "in_context")]["f1_macro"]
        paper = PAPER_TABLE3_PROMPT_TIME_TEXT_F1[dataset]
        lines.append(f"| {dataset} | {ours:.4f} | {paper:.3f} | {ours - paper:+.4f} |")

    released_n = {row["dataset"]: row["n"] for row in released_rows if row["method"] == "text"}
    encoder_n = {row["dataset"]: row["n"] for row in encoder_rows}

    lines.extend(
        [
            "",
            "结论：当前仓库里的 `gpt_predict_in-context` 更像是公开发布的 in-context 提示预测结果，不能直接等同为论文 Table 2 里最终汇报的 TimeCAP 主结果。",
            "",
            "### 3. 当前 encoder 结果已经部分改进到更接近论文口径",
            "",
            "这次我们利用已保存的 `ALL` 预测结果，恢复出了对应的 `TEST` 子集指标和 AUROC，",
            "因此当前 `encoder_metrics.csv` 已经比之前的 ALL-split 汇总更接近论文 Table 2 的测试集评测口径。",
            "",
            "| Dataset | released prediction n | 当前 encoder n |",
            "| --- | ---: | ---: |",
        ]
    )

    for dataset in EXPECTED_ENCODER_DATASETS:
        lines.append(f"| {dataset} | {released_n[dataset]} | {encoder_n[dataset]} |")

    lines.extend(
        [
            "",
            "从样本数也能看出，当前 encoder 主结果已切换为更接近测试集规模的口径；但 finance 任务与公开 GPT 预测文件的样本数仍不完全一致。",
            "",
            "## 还能怎么改进",
            "",
            "- 已完成的改进：当前报告已经优先使用 encoder 的 TEST-split 指标，并补算了 AUROC；同时保留了 `encoder_all_metrics.csv` 供诊断使用。",
            "- 可以继续改进：后续如果重新训练，训练脚本现在也能直接保存 `TEST` 和 `ALL` 两套结果，不必再后处理恢复。",
            "- 可以继续改进：在报告里同时对比 encoder 的 TEST/ALL 两套柱状图，更直观看到“测试集性能”和“全量拟合性能”的差异。",
            "- 难以直接改进：`gpt_predict_in-context` 与论文最终 TimeCAP 的差异，当前更像是仓库公开内容与论文最终主实验口径不完全一致，而不是单纯的评测脚本误差。",
            "- 这意味着如果没有作者进一步公开最终 TimeCAP 生成流程、完整提示配置、样本筛选方式，以及 LLM 预测的置信分数，当前仓库很难把 Table 2 的 TimeCAP 数值和 AUROC 完全一比一重现出来。",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Save TimeCAP reproduction tables and figures.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/reproduction"),
        help="Directory for CSVs and figures, relative to --root unless absolute.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir

    released_rows = _released_rows(root)
    encoder_rows = _encoder_rows(root)
    encoder_all_rows = _encoder_all_rows(root)
    combined_rows = released_rows + encoder_rows

    _write_csv(
        output_dir / "released_prediction_metrics.csv",
        released_rows,
        ["dataset", "method", "n", "accuracy", "f1_micro", "f1_macro"],
    )
    _write_csv(
        output_dir / "encoder_metrics.csv",
        encoder_rows,
        ["dataset", "method", "n", "accuracy", "f1_micro", "f1_macro", "auroc", "eval_split", "result_dir"],
    )
    _write_csv(
        output_dir / "encoder_all_metrics.csv",
        encoder_all_rows,
        ["dataset", "method", "n", "accuracy", "f1_micro", "f1_macro", "auroc", "eval_split", "result_dir"],
    )
    _write_csv(
        output_dir / "combined_metrics.csv",
        combined_rows,
        ["dataset", "method", "n", "accuracy", "f1_micro", "f1_macro", "auroc", "eval_split"],
    )

    _plot_grouped_bar(
        output_dir / "figures" / "released_f1_macro.png",
        released_rows,
        RELEASED_METHODS,
        "f1_macro",
        "Released Prediction F1 Macro by Dataset\nClosest paper item: Table 2 (custom derived plot)",
    )
    _plot_grouped_bar(
        output_dir / "figures" / "encoder_f1_macro.png",
        encoder_rows,
        ["encoder"],
        "f1_macro",
        "Encoder F1 Macro by Dataset\nNo direct paper figure counterpart",
    )
    _plot_grouped_bar(
        output_dir / "figures" / "combined_f1_macro.png",
        combined_rows,
        COMBINED_METHODS,
        "f1_macro",
        "Released Predictions vs Encoder F1 Macro\nClosest paper item: Table 2 (custom derived plot)",
    )
    _plot_grouped_bar(
        output_dir / "figures" / "combined_f1_micro.png",
        combined_rows,
        COMBINED_METHODS,
        "f1_micro",
        "Released Predictions vs Encoder F1 Micro\nClosest paper item: Table 2 (custom derived plot)",
    )

    if encoder_rows:
        _plot_confusion_matrices(root, encoder_rows, output_dir / "figures" / "confusion_matrices")

    _write_report(output_dir / "REPORT.md", released_rows, encoder_rows)

    print(f"Saved artifacts to {output_dir}")


if __name__ == "__main__":
    main()
