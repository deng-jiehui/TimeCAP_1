from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def iter_metric_files(results_dir: Path):
    for metrics_path in sorted(results_dir.glob("*/*/seed*/metrics.json")):
        yield metrics_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize TimeCAP baseline results.")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for metrics_path in iter_metric_files(results_dir):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        seed_dir = metrics_path.parent
        dataset_dir = seed_dir.parent
        method_dir = dataset_dir.parent
        rows.append(
            {
                "method": method_dir.name,
                "dataset": dataset_dir.name,
                "seed": seed_dir.name[4:] if seed_dir.name.startswith("seed") else seed_dir.name,
                "accuracy": metrics.get("accuracy"),
                "f1_micro": metrics.get("f1_micro"),
                "f1_macro": metrics.get("f1_macro"),
                "auroc": metrics.get("auroc"),
            }
        )

    fieldnames = ["method", "dataset", "seed", "accuracy", "f1_micro", "f1_macro", "auroc"]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({"rows": len(rows), "output": str(output_path)}, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
