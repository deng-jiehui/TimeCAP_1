from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from run_timecap_faithful_incontext import REPO_ROOT


DATASETS = (
    "finance_sp500",
    "finance_nikkei",
    "weather_ny",
    "weather_sf",
    "weather_hs",
    "healthcare_positive",
    "healthcare_mortality",
)
SEEDS = (2022, 2024, 2026)
RUN_ID = "timecap_deepseek_patch_daily_freq"
DEFAULT_RUNS = REPO_ROOT / "experiments/time_series_multimodal_tta/runs_timecap_ttca"
DEFAULT_OUTPUT = (
    DEFAULT_RUNS
    / "best_encoder_deepseek_v1/patch_daily_freq_d64_h4_l1_lr-3e4_bs-32_ep-30"
)
DEFAULT_MANIFEST = (
    DEFAULT_RUNS
    / "ttca_original_split_protocol/original_train_val_test_single_val_v1/split_manifest.json"
)
DEFAULT_EMBEDDINGS = (
    REPO_ROOT
    / "experiments/time_series_multimodal_tta/data/timecap/"
    "deepseek_qwen3_summary_embeddings_record_aligned_v1.npz"
)


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the development-only DeepSeek patch+daily+frequency encoder baseline."
    )
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument(
        "--gpus",
        default="2,3",
        help="Logical ids 2,3 map to physical GPU 0,1 under the project GPU mapping.",
    )
    parser.add_argument("--max_workers", type=int, default=2)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--summary_embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data_root", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def run_dir(output: Path, dataset: str, seed: int) -> Path:
    return output / "encoder_runs" / f"seed{seed}" / f"{RUN_ID}_{dataset}_seed{seed}"


def command(args: argparse.Namespace, dataset: str, seed: int) -> list[str]:
    return [
        "conda",
        "run",
        "--no-capture-output",
        "-n",
        "TimeCAP38",
        "python",
        "experiments/time_series_multimodal_tta/src/train_timecap_ttca_encoder.py",
        "--timecap_dataset",
        dataset,
        "--timecap_data_root",
        str(args.data_root.resolve()),
        "--run_name",
        f"{RUN_ID}_{dataset}_seed{seed}",
        "--output_root",
        str((args.output / "encoder_runs" / f"seed{seed}").resolve()),
        "--evidence_mode",
        "none",
        "--summary_text_mode",
        "append",
        "--summary_text_embedding_path",
        str(args.summary_embeddings.resolve()),
        "--epochs",
        str(args.epochs),
        "--batch_size",
        "32",
        "--learning_rate",
        "0.0003",
        "--weight_decay",
        "0.0001",
        "--loss_type",
        "weighted",
        "--d_model",
        "64",
        "--n_heads",
        "4",
        "--layers",
        "1",
        "--dropout",
        "0.1",
        "--seed",
        str(seed),
        "--timeseries_tokenizer",
        "patch",
        "--multi_timeseries_tokenizers",
        "patch,daily",
        "--patch_len",
        "16",
        "--patch_stride",
        "8",
        "--frequency_mode",
        "append",
        "--fusion_mode",
        "token_transformer",
        "--strict_manifest",
        str(args.manifest.resolve()),
        "--development_only",
    ]


def run_one(
    args: argparse.Namespace,
    dataset: str,
    seed: int,
    gpu: str,
) -> dict:
    target = run_dir(args.output, dataset, seed)
    summary_path = target / "summary.json"
    checkpoint_path = target / "best_model.pth"
    if summary_path.exists() or checkpoint_path.exists():
        if args.resume and summary_path.exists() and checkpoint_path.exists():
            return {
                "dataset": dataset,
                "seed": seed,
                "gpu": gpu,
                "status": "resumed",
                "returncode": 0,
                "run_dir": str(target.resolve()),
            }
        raise FileExistsError(f"Incomplete or existing encoder output: {target}")
    cmd = command(args, dataset, seed)
    log_path = args.output / "logs" / f"seed{seed}" / f"{dataset}.log"
    if args.dry_run:
        return {
            "dataset": dataset,
            "seed": seed,
            "gpu": gpu,
            "status": "dry_run",
            "returncode": 0,
            "cmd": cmd,
        }
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    return {
        "dataset": dataset,
        "seed": seed,
        "gpu": gpu,
        "status": "completed" if process.returncode == 0 else "failed",
        "returncode": int(process.returncode),
        "runtime_seconds": time.time() - started,
        "run_dir": str(target.resolve()),
        "log": str(log_path.resolve()),
    }


def protocol(args: argparse.Namespace, datasets: list[str], seeds: list[int]) -> dict:
    return {
        "experiment": "best_encoder_deepseek_v1_patch_daily_freq",
        "datasets": datasets,
        "seeds": seeds,
        "architecture": {
            "time_series_branches": ["patch", "daily"],
            "frequency_mode": "append",
            "summary_mode": "append",
            "fusion": "token_transformer",
            "d_model": 64,
            "n_heads": 4,
            "layers": 1,
            "dropout": 0.1,
            "patch_len": 16,
            "patch_stride": 8,
        },
        "optimization": {
            "epochs": args.epochs,
            "batch_size": 32,
            "learning_rate": 0.0003,
            "weight_decay": 0.0001,
            "loss_type": "weighted",
        },
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": file_sha256(args.manifest),
        "data_root": str(args.data_root.resolve()),
        "summary_embeddings": str(args.summary_embeddings.resolve()),
        "summary_embeddings_sha256": file_sha256(args.summary_embeddings),
        "development_only": True,
        "test_records_loaded": False,
        "test_metrics_computed": False,
        "final_test_bank_exported": False,
    }


def main() -> int:
    args = parse_args()
    datasets = split_csv(args.datasets)
    seeds = [int(value) for value in split_csv(args.seeds)]
    gpus = split_csv(args.gpus)
    if set(datasets) != set(DATASETS):
        raise ValueError("Canonical baseline requires all seven TimeCAP datasets")
    if tuple(seeds) != SEEDS:
        raise ValueError(f"Canonical baseline requires seeds {SEEDS}")
    if not gpus or args.max_workers < 1:
        raise ValueError("At least one mapped GPU and one worker are required")
    if "deepseek_qwen3_summary_embeddings" not in args.summary_embeddings.name:
        raise ValueError("Canonical baseline requires the DeepSeek summary embedding bank")
    args.output.mkdir(parents=True, exist_ok=True)
    protocol_path = args.output / "protocol.json"
    current_protocol = protocol(args, datasets, seeds)
    if protocol_path.exists():
        stored = json.loads(protocol_path.read_text(encoding="utf-8"))
        if stored != current_protocol:
            raise RuntimeError(f"Protocol mismatch: {protocol_path}")
    else:
        write_json(protocol_path, current_protocol)

    jobs = [(dataset, seed) for seed in seeds for dataset in datasets]
    results = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        futures = {
            pool.submit(run_one, args, dataset, seed, gpus[index % len(gpus)]): (dataset, seed)
            for index, (dataset, seed) in enumerate(jobs)
        }
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            print(json.dumps(row, ensure_ascii=True), flush=True)
    summary = {
        "status": "ok" if all(row["returncode"] == 0 for row in results) else "failed",
        "runtime_seconds": time.time() - started,
        "results": sorted(results, key=lambda row: (row["seed"], row["dataset"])),
        "protocol": current_protocol,
    }
    write_json(args.output / "run_summary.json", summary)
    return 0 if summary["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
