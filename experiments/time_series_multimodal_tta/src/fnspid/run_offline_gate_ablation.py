from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from summarize_offline_gate_ablation import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RUNS,
    ALL_ABLATIONS,
    FIXED_ABLATIONS,
    build_run_command,
    first_existing_payload,
    parse_dataset_filter,
    validate_fixed_payload,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run fixed offline gate ablations with the canonical single-point configuration. "
            "By default only missing outputs are launched."
        )
    )
    parser.add_argument("--datasets", default=None, help="Comma-separated subset of default datasets.")
    parser.add_argument(
        "--runs_root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "runs_fnspid_structured",
    )
    parser.add_argument(
        "--eval_script",
        type=Path,
        default=Path(__file__).with_name("ttt_structured_only.py"),
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to launch ttt_structured_only.py.",
    )
    parser.add_argument(
        "--timecap_data_root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Explicit dataset root. Defaults to repo/dataset.",
    )
    parser.add_argument(
        "--ablation_keys",
        default=None,
        help="Comma-separated subset of ablation keys. Defaults to all fixed ablations.",
    )
    parser.add_argument("--rerun_existing", action="store_true", help="Run even when the output file already exists.")
    parser.add_argument(
        "--rerun_invalid",
        action="store_true",
        help="Run when the output exists but does not match the expected fixed configuration.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--stop_on_error", action="store_true")
    return parser.parse_args()


def selected_ablations(value: str | None):
    if not value:
        return list(FIXED_ABLATIONS)
    items = {part.strip() for part in value.split(",") if part.strip()}
    mapping = {ablation.key: ablation for ablation in ALL_ABLATIONS}
    unknown = items - set(mapping)
    if unknown:
        raise ValueError(f"Unknown ablation key(s): {sorted(unknown)}")
    return [ablation for ablation in ALL_ABLATIONS if ablation.key in items]


def should_run(run_dir: Path, ablation, rerun_existing: bool, rerun_invalid: bool) -> tuple[bool, str]:
    path, payload = first_existing_payload(run_dir, ablation.filenames)
    if payload is None:
        return True, "missing"
    warnings = validate_fixed_payload(payload, ablation)
    if warnings and rerun_invalid:
        return True, "invalid"
    if rerun_existing:
        return True, "rerun_existing"
    return False, "present" if not warnings else "present_invalid"


def main() -> None:
    args = parse_args()
    dataset_filter = parse_dataset_filter(args.datasets)
    ablations = selected_ablations(args.ablation_keys)

    commands: list[tuple[str, str, str, str]] = []
    for dataset, run_name in DEFAULT_RUNS.items():
        if dataset_filter is not None and dataset not in dataset_filter:
            continue
        run_dir = args.runs_root / run_name
        for ablation in ablations:
            run, reason = should_run(run_dir, ablation, args.rerun_existing, args.rerun_invalid)
            if not run:
                print(f"skip {dataset} {ablation.key}: {reason}")
                continue
            cmd = build_run_command(
                args.eval_script,
                dataset,
                run_dir,
                ablation,
                data_root=args.timecap_data_root,
                python_executable=args.python,
            )
            commands.append((dataset, ablation.key, reason, cmd))

    if not commands:
        print("No ablation commands to run.")
        return

    for dataset, key, reason, cmd in commands:
        print(f"[{dataset}] {key} ({reason})")
        print(cmd)
        if args.dry_run:
            continue
        result = subprocess.run(cmd, shell=True)
        if result.returncode != 0:
            print(f"command failed with exit code {result.returncode}: {dataset} {key}", file=sys.stderr)
            if args.stop_on_error:
                raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
