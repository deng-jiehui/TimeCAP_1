from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "artifacts" / "baselines" / "timexl_full_remote"
LOG_DIR = ROOT / "artifacts" / "baselines" / "timexl_queue" / "logs"
STATE_DIR = ROOT / "artifacts" / "baselines" / "timexl_queue" / "state"
DATASETS = (
    "weather_hs",
    "weather_ny",
    "weather_sf",
    "finance_sp500",
    "finance_nikkei",
    "healthcare_positive",
    "healthcare_mortality",
)
SEED = "seed2026"
PROCESS_PATTERN = "run_timexl_full_queue.sh|baselines.run_timexl_full_baseline|timexl_agent_pipeline.py"


def age_text(path: Path | None) -> str:
    if path is None or not path.exists():
        return "-"
    age_sec = max(0, int(time.time() - path.stat().st_mtime))
    if age_sec < 60:
        return f"{age_sec}s"
    if age_sec < 3600:
        return f"{age_sec // 60}m"
    return f"{age_sec // 3600}h"


def load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def format_tokens(value: int | None) -> str:
    if value is None:
        return "-"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(value)


def count_items(path: Path) -> int:
    payload = load_json(path)
    if isinstance(payload, dict) and "items" in payload:
        return len(payload["items"])
    if isinstance(payload, dict) and "groups" in payload:
        return len(payload["groups"])
    if isinstance(payload, dict):
        return len(payload)
    if isinstance(payload, list):
        return len(payload)
    return 0


def count_reflection_trajectory(path: Path) -> str:
    payload = load_json(path)
    if not isinstance(payload, dict):
        return "-"
    groups = payload.get("groups", [])
    if not groups:
        return "0 groups"
    parts = []
    for idx, group in enumerate(groups, start=1):
        traj_len = len(group.get("trajectory", []))
        indices_len = len(group.get("indices", []))
        parts.append(f"g{idx}:{traj_len} batches/{indices_len} samples")
    return ", ".join(parts)


def stage_and_burn(run_dir: Path) -> tuple[str, str, str]:
    agent_dir = run_dir / "agent"
    if (run_dir / "summary.json").exists():
        return "done", "none", "done"
    if (agent_dir / "metrics.json").exists():
        return "final metrics", "low", "final_metrics"
    if (agent_dir / "test_predictions_refined.json").exists():
        return "test refined prediction", "medium", "test_refined_prediction"
    if (agent_dir / "val_predictions_refined.json").exists():
        return "val refined prediction", "medium", "val_refined_prediction"
    if (agent_dir / "val_predictions_original.json").exists():
        return "val original prediction", "medium", "val_original_prediction"
    if (agent_dir / "refined_test_texts.json").exists():
        return "refine test summaries", "high", "refine_test_summaries"
    if (agent_dir / "refined_val_texts.json").exists():
        return "refine val summaries", "high", "refine_val_summaries"
    if (agent_dir / "refined_train_texts.json").exists():
        return "refine train summaries", "high", "refine_train_summaries"
    if (agent_dir / "reflection_summary.txt").exists():
        return "reflection summary ready", "low", "reflection_summary"
    if (agent_dir / "reflection_groups.json").exists():
        return "reflection generation", "medium", "reflection_generation"
    if (agent_dir / "train_prototype_predictions.json").exists():
        return "train prototype prediction", "high", "train_prototype_prediction"
    if (run_dir / "encoder" / "metrics.json").exists():
        return "encoder done", "low", "encoder"
    return "not started", "none", "not_started"


def read_token_usage(agent_dir: Path, stage_key: str) -> tuple[int | None, int | None]:
    payload = load_json(agent_dir / "token_usage.json")
    if not isinstance(payload, dict):
        return None, None
    totals = payload.get("totals")
    total_tokens = None
    if isinstance(totals, dict):
        total_tokens = int(totals.get("total_tokens") or 0)
    stages = payload.get("stages")
    stage_tokens = None
    if isinstance(stages, dict):
        stage_stats = stages.get(stage_key)
        if isinstance(stage_stats, dict):
            stage_tokens = int(stage_stats.get("total_tokens") or 0)
    return total_tokens, stage_tokens


def tracked_tokens_total(rows: list[dict[str, str]]) -> int:
    total = 0
    for row in rows:
        raw = row.get("token_total_raw")
        if isinstance(raw, int):
            total += raw
    return total


def detect_current_log() -> Path | None:
    if not LOG_DIR.exists():
        return None
    logs = sorted(LOG_DIR.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    return logs[0] if logs else None


def detect_running_processes() -> list[str]:
    try:
        proc = subprocess.run(
            ["pgrep", "-af", PROCESS_PATTERN],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return []
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def last_log_line(path: Path | None) -> str:
    if path is None or not path.exists():
        return "-"
    lines = path.read_text().splitlines()
    return lines[-1] if lines else "-"


def dataset_status(dataset: str) -> dict[str, str]:
    run_dir = RESULTS_DIR / dataset / SEED
    agent_dir = run_dir / "agent"
    encoder_dir = run_dir / "encoder"
    log_path = LOG_DIR / f"{dataset}_seed2026.log"
    ok_path = STATE_DIR / f"{dataset}_seed2026.ok"
    fail_path = STATE_DIR / f"{dataset}_seed2026.fail"

    stage, burn, stage_key = stage_and_burn(run_dir)
    token_total, token_stage = read_token_usage(agent_dir, stage_key)

    train_total = count_items(encoder_dir / "train_expl.json")
    val_total = count_items(encoder_dir / "val_expl.json")
    test_total = count_items(encoder_dir / "test_expl.json")

    return {
        "dataset": dataset,
        "stage": stage,
        "burn": burn,
        "token_total": format_tokens(token_total),
        "token_stage": format_tokens(token_stage),
        "token_total_raw": token_total,
        "train_proto": f"{count_items(agent_dir / 'train_prototype_predictions.json')}/{train_total or '?'}",
        "reflection": count_reflection_trajectory(agent_dir / "reflection_groups.json"),
        "train_sum": f"{count_items(agent_dir / 'refined_train_texts.json')}/{train_total or '?'}",
        "val_sum": f"{count_items(agent_dir / 'refined_val_texts.json')}/{val_total or '?'}",
        "test_sum": f"{count_items(agent_dir / 'refined_test_texts.json')}/{test_total or '?'}",
        "val_pred_orig": f"{count_items(agent_dir / 'val_predictions_original.json')}/{val_total or '?'}",
        "val_pred_ref": f"{count_items(agent_dir / 'val_predictions_refined.json')}/{val_total or '?'}",
        "test_pred_ref": f"{count_items(agent_dir / 'test_predictions_refined.json')}/{test_total or '?'}",
        "log_age": age_text(log_path),
        "run_age": age_text(max(
            [p for p in [
                agent_dir / "metrics.json",
                agent_dir / "reflection_groups.json",
                agent_dir / "train_prototype_predictions.json",
                encoder_dir / "metrics.json",
            ] if p.exists()],
            key=lambda p: p.stat().st_mtime,
            default=None,
        )),
        "ok": "yes" if ok_path.exists() else "",
        "fail": "yes" if fail_path.exists() else "",
    }


def print_table(rows: list[dict[str, str]], current_log: Path | None) -> None:
    running = detect_running_processes()
    print(f"time_utc: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    print(f"results_dir: {RESULTS_DIR}")
    print(f"current_log: {current_log if current_log else '-'}")
    print(f"running: {'yes' if running else 'no'} ({len(running)} process{'es' if len(running) != 1 else ''})")
    print(f"tracked_tokens_total: {format_tokens(tracked_tokens_total(rows))}")
    print(f"last_log_line: {last_log_line(current_log)}")
    print()
    header = (
        f"{'dataset':<22} {'stage':<25} {'burn':<6} {'tok_total':<10} {'tok_stage':<10} "
        f"{'train_p':<10} {'train_sum':<10} {'val_sum':<10} {'test_sum':<10} "
        f"{'val_pred':<10} {'test_pred':<10} {'log_age':<8} {'fail':<5}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['dataset']:<22} {row['stage']:<25} {row['burn']:<6} {row['token_total']:<10} {row['token_stage']:<10} "
            f"{row['train_proto']:<10} {row['train_sum']:<10} {row['val_sum']:<10} {row['test_sum']:<10} "
            f"{row['val_pred_ref']:<10} {row['test_pred_ref']:<10} "
            f"{row['log_age']:<8} {row['fail']:<5}"
        )
    print()
    print("reflection progress:")
    for row in rows:
        if row["reflection"] != "-":
            print(f"  {row['dataset']}: {row['reflection']}")
    print()
    if running:
        print("active_processes:")
        for line in running[:5]:
            print(f"  {line}")
        print()
    print("burn legend: high=very likely burning tokens now, medium=still LLM-heavy, low=mostly bookkeeping")
    print("token note: tracked totals come from agent/token_usage.json and only include runs started after token tracking was added")


def main() -> int:
    current_log = detect_current_log()
    rows = [dataset_status(dataset) for dataset in DATASETS]
    print_table(rows, current_log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
