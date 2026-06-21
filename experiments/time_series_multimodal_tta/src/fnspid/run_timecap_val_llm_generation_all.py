from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = Path(__file__).resolve().parent / "generate_timecap_val_llm_predictions.py"
DEFAULT_OUTPUT_ROOT = (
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
        description="Sequentially generate validation-only TimeCAP Table 2 LLM predictions for all datasets."
    )
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--min_parse_rate", type=float, default=0.95)
    parser.add_argument("--force", action="store_true", default=False)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true", default=False)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--prompt_mode", default="price_plus_summary")
    parser.add_argument("--prompt_strategy", default="nearest")
    parser.add_argument("--prompt_style", default="generic")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    return parser.parse_args()


def selected_datasets(value: str) -> list[str]:
    datasets = [item.strip() for item in value.split(",") if item.strip()]
    invalid = [item for item in datasets if item not in DATASETS]
    if invalid:
        raise ValueError(f"Unknown dataset(s): {invalid}")
    return datasets


def manifest_ok(path: Path, dataset: str, min_parse_rate: float) -> bool:
    manifest_path = path.with_suffix(".manifest.json")
    if not path.exists() or not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    if manifest.get("dry_run"):
        return False
    if manifest.get("dataset") != dataset:
        return False
    if "summary_freq_gate" not in str(manifest.get("run_dir", "")) and not str(dataset).startswith("finance_"):
        return False
    return float(manifest.get("parse_rate", 0.0)) >= float(min_parse_rate)


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "status": "running",
        "output_root": str(output_root),
        "datasets": selected_datasets(args.datasets),
        "min_parse_rate": float(args.min_parse_rate),
        "results": [],
    }
    summary_path = output_root / "generation_summary.json"

    for dataset in summary["datasets"]:
        out_path = output_root / dataset / "offline_llm_incontext_val.jsonl"
        log_path = output_root / dataset / "generation.log"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not args.force and manifest_ok(out_path, dataset, args.min_parse_rate):
            result = {"dataset": dataset, "status": "skipped_existing", "output": str(out_path)}
            summary["results"].append(result)
            summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
            continue

        cmd = [
            args.python,
            str(SCRIPT),
            "--dataset",
            dataset,
            "--output_root",
            str(output_root),
            "--prompt_mode",
            args.prompt_mode,
            "--prompt_strategy",
            args.prompt_strategy,
            "--prompt_style",
            args.prompt_style,
            "--api_key_env",
            args.api_key_env,
            "--batch_size",
            str(args.batch_size),
            "--num_workers",
            str(args.num_workers),
        ]
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])
        if args.dry_run:
            cmd.append("--dry_run")
        if args.model:
            cmd.extend(["--model", args.model])
        if args.base_url:
            cmd.extend(["--base_url", args.base_url])

        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)
        result = {
            "dataset": dataset,
            "status": "completed" if proc.returncode == 0 else "failed",
            "returncode": int(proc.returncode),
            "output": str(out_path),
            "log": str(log_path),
        }
        if out_path.with_suffix(".manifest.json").exists():
            try:
                manifest = json.loads(out_path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
                result["parse_rate"] = manifest.get("parse_rate")
                result["n"] = manifest.get("n")
            except json.JSONDecodeError:
                result["manifest_error"] = "invalid_json"
        summary["results"].append(result)
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        if proc.returncode != 0:
            summary["status"] = "failed"
            summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
            return int(proc.returncode)

    summary["status"] = "completed"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
