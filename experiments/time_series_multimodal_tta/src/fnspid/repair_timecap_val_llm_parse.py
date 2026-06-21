from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from train_structured_only import (
    TIMECAP_FINANCE_LABEL_NAMES,
    TIMECAP_HEALTHCARE_LABEL_NAMES,
    TIMECAP_WEATHER_LABEL_NAMES,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "timecap_table2_val_llm_qwen_summary_v1"
)
DATASETS = [
    "finance_sp500",
    "finance_nikkei",
    "weather_ny",
    "weather_sf",
    "weather_hs",
    "healthcare_positive",
    "healthcare_mortality",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repair validation LLM llm_pred fields by parsing saved response_text with dataset labels."
    )
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--dry_run", action="store_true", default=False)
    return parser.parse_args()


def class_names(dataset: str) -> tuple[str, ...]:
    if dataset.startswith("finance_"):
        return TIMECAP_FINANCE_LABEL_NAMES
    if dataset.startswith("weather_"):
        return TIMECAP_WEATHER_LABEL_NAMES
    if dataset.startswith("healthcare_"):
        return TIMECAP_HEALTHCARE_LABEL_NAMES
    raise ValueError(f"Unknown dataset: {dataset}")


def normalize(text: str) -> str:
    first = (text or "").strip().splitlines()[0].strip().lower() if (text or "").strip() else ""
    first = re.sub(r"^[\"'`*\s]+|[\"'`*\s.。,:：;；]+$", "", first)
    return re.sub(r"\s+", " ", first)


def parse_response(text: str, labels: tuple[str, ...]) -> int | None:
    first = normalize(text)
    if not first or first == "<dry-run>":
        return None
    for label_id, label in sorted(enumerate(labels), key=lambda item: len(item[1]), reverse=True):
        label_norm = normalize(label)
        if first == label_norm or first.startswith(label_norm + " ") or first.startswith(label_norm + "\t"):
            return int(label_id)
    aliases = {
        "decrease": 0,
        "down": 0,
        "fall": 0,
        "neutral": 1,
        "stable": 1,
        "flat": 1,
        "increase": 2,
        "up": 2,
        "rise": 2,
    }
    if labels == TIMECAP_FINANCE_LABEL_NAMES:
        for phrase, label_id in aliases.items():
            if phrase in first:
                return int(label_id)
    return None


def repair_dataset(root: Path, dataset: str, dry_run: bool) -> dict:
    path = root / dataset / "offline_llm_incontext_val.jsonl"
    manifest_path = path.with_suffix(".manifest.json")
    rows = []
    labels = class_names(dataset)
    before = 0
    after = 0
    changed = 0
    n = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            n += 1
            if row.get("llm_pred") is not None:
                before += 1
            parsed = parse_response(row.get("response_text") or "", labels)
            if parsed is not None:
                after += 1
            if row.get("llm_pred") != parsed:
                changed += 1
                row["llm_pred"] = parsed
                row["parse_repaired"] = True
            rows.append(row)
    parse_rate = after / max(1, n)
    if not dry_run:
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True))
                handle.write("\n")
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        else:
            manifest = {"dataset": dataset, "output": str(path)}
        manifest["parse_rate"] = parse_rate
        manifest["parse_repaired"] = True
        manifest["parse_repair_note"] = "llm_pred recomputed from saved response_text using dataset class labels; no API calls."
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "dataset": dataset,
        "n": n,
        "before_parsed": before,
        "after_parsed": after,
        "changed": changed,
        "parse_rate": parse_rate,
        "dry_run": dry_run,
    }


def main() -> int:
    args = parse_args()
    root = Path(args.root)
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    results = [repair_dataset(root, dataset, args.dry_run) for dataset in datasets]
    print(json.dumps({"root": str(root), "results": results}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
