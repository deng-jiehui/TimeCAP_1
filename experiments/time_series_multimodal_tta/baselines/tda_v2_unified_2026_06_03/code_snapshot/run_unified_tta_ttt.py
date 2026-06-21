from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from summarize_offline_gate_ablation import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RUNS,
    FIXED_ABLATIONS,
    build_run_command,
    first_existing_payload,
    metric,
    protocol_scope,
    read_json,
    result_row,
    validate_fixed_payload,
)


EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_ROOT = EXPERIMENT_ROOT / "runs_fnspid_structured"
DEFAULT_EVAL_SCRIPT = Path(__file__).with_name("ttt_structured_only.py")
DEFAULT_FINANCE_SCRIPT = Path(__file__).with_name("train_timecap_finance_logreg.py")
DEFAULT_FEATURE_BUILDER = EXPERIMENT_ROOT / "src" / "build_timecap_evidence_context_features.py"
DEFAULT_FINANCE_EVENT_TOKENS = EXPERIMENT_ROOT / "data" / "timecap" / "finance_controlled_event_tokens.npz"
DEFAULT_EVIDENCE_CONTEXT_FEATURES = EXPERIMENT_ROOT / "data" / "timecap" / "evidence_context_features.npz"

MAIN_OFFLINE_ABLATION_KEY = "minority_boost"
WEATHER_HEALTHCARE_DATASETS = (
    "weather_ny",
    "weather_sf",
    "weather_hs",
    "healthcare_mortality",
    "healthcare_positive",
)
FINANCE_DATASETS = ("finance_sp500", "finance_nikkei")
FINANCE_RUN_NAMES = {
    "finance_sp500": "timecap_finance_sp500_expert_gate_testonly_incontext_tta_seed2026",
    "finance_nikkei": "timecap_finance_nikkei_expert_gate_testonly_incontext_tta_seed2026",
}
FINANCE_C_GRID = "0.0003,0.001,0.003,0.01,0.03,0.1,0.3,1"
FINANCE_GATE_GRID = "0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1"


@dataclass(frozen=True)
class UnifiedRunSpec:
    dataset: str
    family: str
    stage: str
    run_name: str
    artifact_kind: str
    artifact_name: str
    protocol_version: str = "test_time_incontext_tta_v2"
    protocol_scope: str = "main"


def main_ablation():
    for ablation in FIXED_ABLATIONS:
        if ablation.key == MAIN_OFFLINE_ABLATION_KEY:
            return ablation
    raise RuntimeError(f"Missing fixed ablation: {MAIN_OFFLINE_ABLATION_KEY}")


def all_specs() -> list[UnifiedRunSpec]:
    ablation = main_ablation()
    specs: list[UnifiedRunSpec] = []
    for dataset in WEATHER_HEALTHCARE_DATASETS:
        specs.append(
            UnifiedRunSpec(
                dataset=dataset,
                family="weather_healthcare",
                stage="evidence_context_adapter_plus_tda_cache_plus_test_time_incontext_tta",
                run_name=DEFAULT_RUNS[dataset],
                artifact_kind="offline_tda_incontext_json",
                artifact_name=ablation.filenames[0],
            )
        )
    for dataset in FINANCE_DATASETS:
        specs.append(
            UnifiedRunSpec(
                dataset=dataset,
                family="finance",
                stage="evidence_context_adapter_plus_tda_cache_plus_test_time_incontext_tta",
                run_name=FINANCE_RUN_NAMES[dataset],
                artifact_kind="finance_summary_json",
                artifact_name="summary.json",
            )
        )
    return specs


def parse_dataset_filter(value: str | None) -> set[str] | None:
    if not value:
        return None
    selected = {item.strip() for item in value.split(",") if item.strip()}
    if not selected:
        return None
    known = {spec.dataset for spec in all_specs()}
    unknown = selected - known
    if unknown:
        raise ValueError(f"Unknown dataset(s): {sorted(unknown)}")
    return selected


def selected_specs(value: str | None) -> list[UnifiedRunSpec]:
    selected = parse_dataset_filter(value)
    return [spec for spec in all_specs() if selected is None or spec.dataset in selected]


def shlex_join(args: list[str]) -> str:
    return " ".join(shlex.quote(str(item)) for item in args)


def build_finance_command(spec: UnifiedRunSpec, args: argparse.Namespace) -> str:
    cmd = [
        args.python,
        str(args.finance_script),
        "--timecap_dataset",
        spec.dataset,
        "--timecap_data_root",
        str(args.timecap_data_root),
        "--output_root",
        str(args.runs_root),
        "--run_name",
        spec.run_name,
        "--modalities",
        args.finance_modalities,
        "--event_token_path",
        str(args.finance_event_token_path),
        "--c_grid",
        args.finance_c_grid,
        "--expert_market_c_grid",
        args.finance_c_grid,
        "--expert_context_c_grid",
        args.finance_c_grid,
        "--expert_gate_grid",
        args.finance_gate_grid,
        "--expert_gate_min_context_delta",
        f"{args.finance_expert_gate_min_context_delta:g}",
        "--enable_tda_cache",
        "--tda_cache_selection_min_delta",
        f"{args.finance_tda_cache_selection_min_delta:g}",
        "--tda_cache_text_weight",
        f"{args.finance_tda_cache_text_weight:g}",
        "--test_time_incontext_k",
        str(args.finance_incontext_k),
        "--test_time_incontext_weight",
        f"{args.finance_incontext_weight:g}",
        "--test_time_incontext_label_confidence",
        f"{args.finance_incontext_label_confidence:g}",
        "--test_time_incontext_guard_mode",
        args.finance_incontext_guard_mode,
        "--test_time_incontext_base_confidence_threshold",
        f"{args.finance_incontext_base_confidence_threshold:g}",
    ]
    if args.finance_enable_test_time_incontext:
        cmd.append("--enable_test_time_incontext_tta")
    return shlex_join(cmd)


def build_unified_command(spec: UnifiedRunSpec, args: argparse.Namespace) -> str:
    if spec.family == "finance":
        return build_finance_command(spec, args)
    return build_run_command(
        args.eval_script,
        spec.dataset,
        args.runs_root / spec.run_name,
        main_ablation(),
        data_root=args.timecap_data_root,
        python_executable=args.python,
    ) + " " + shlex_join(["--evidence_context_feature_path", str(args.evidence_context_feature_path)])


def load_payload(spec: UnifiedRunSpec, runs_root: Path) -> tuple[Path | None, dict[str, Any] | None]:
    run_dir = runs_root / spec.run_name
    if spec.family == "finance":
        path = run_dir / spec.artifact_name
        return (path if path.exists() else None), read_json(path)
    return first_existing_payload(run_dir, main_ablation().filenames)


def incontext_record(payload: dict[str, Any] | None) -> dict[str, Any]:
    if not payload:
        return {}
    value = payload.get("test_time_incontext_tta") or payload.get("offline_llm") or payload.get("llm")
    return value if isinstance(value, dict) else {}


def split_from_incontext(record: dict[str, Any]) -> str | None:
    split = record.get("split")
    if split is not None:
        return str(split)
    coverage = record.get("coverage")
    if isinstance(coverage, dict) and coverage.get("split") is not None:
        return str(coverage["split"])
    return None


def base_metrics(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not payload:
        return None
    record = incontext_record(payload)
    return (
        payload.get("base_test_metrics_before_incontext_tta")
        or payload.get("base_test_metrics_before_test_time_tta")
        or record.get("base_test_metrics_before_incontext_tta")
        or record.get("base_test_metrics_before_tta")
        or payload.get("eval_base")
    )


def test_metrics(payload: dict[str, Any] | None, metric_name: str) -> dict[str, Any] | None:
    if not payload:
        return None
    return payload.get("test_metrics") or payload.get("eval_best") or result_row(payload, metric_name)


def audit_payload(spec: UnifiedRunSpec, payload: dict[str, Any] | None, metric_name: str) -> dict[str, Any]:
    warnings: list[str] = []
    if payload is None:
        warnings.append("missing artifact")
        return {
            "dataset": spec.dataset,
            "family": spec.family,
            "stage": spec.stage,
            "exists": False,
            "status": "missing",
            "warnings": warnings,
            "protocol_scope": "missing",
            "incontext_split": None,
            "base_metric": None,
            "test_metric": None,
            "delta": None,
        }

    scope = protocol_scope(payload)
    if scope != spec.protocol_scope:
        warnings.append(f"protocol_scope={scope!r}, expected {spec.protocol_scope!r}")

    protocol = payload.get("unified_tta_ttt_protocol")
    if not isinstance(protocol, dict):
        warnings.append("missing unified_tta_ttt_protocol")
    else:
        if protocol.get("version") != spec.protocol_version:
            warnings.append(
                f"protocol version={protocol.get('version')!r}, expected {spec.protocol_version!r}"
            )
        if protocol.get("validation_llm_usage") != "none":
            warnings.append("validation_llm_usage must be 'none'")
        if protocol.get("llm_training_usage") != "none":
            warnings.append("llm_training_usage must be 'none'")

    incontext = incontext_record(payload)
    if not incontext:
        warnings.append("missing test_time_incontext_tta/offline_llm block")
    if incontext.get("enabled") is False:
        warnings.append("test-time in-context TTA is disabled")
    split = split_from_incontext(incontext)
    if split != "test":
        warnings.append(f"in-context split={split!r}, expected 'test'")

    evidence_context = payload.get("evidence_context_adapter")
    if not isinstance(evidence_context, dict) or evidence_context.get("enabled") is not True:
        warnings.append("missing enabled evidence_context_adapter block")

    if spec.family == "finance":
        event_context = payload.get("event_context_modality", {})
        old_event_context_name = "test_time_" + "event_context_adapter"
        if event_context.get("name") == old_event_context_name:
            warnings.append("finance event_context_modality still uses old test-time event-context name")
        guard = incontext.get("guard")
        if not isinstance(guard, dict):
            warnings.append("missing finance test-time in-context guard block")
        else:
            if guard.get("mode") != "agreement_or_low_confidence":
                warnings.append(
                    f"finance guard mode={guard.get('mode')!r}, expected 'agreement_or_low_confidence'"
                )
            threshold = guard.get("base_confidence_threshold")
            if threshold is None or abs(float(threshold) - 0.35) > 1e-8:
                warnings.append(
                    f"finance guard base_confidence_threshold={threshold!r}, expected 0.35"
                )
            if guard.get("accepted_count") is None or guard.get("raw_coverage") is None:
                warnings.append("finance guard block must include accepted_count and raw_coverage")
        tda_cache = payload.get("tda_cache")
        if not isinstance(tda_cache, dict) or tda_cache.get("enabled") is not True:
            warnings.append("missing enabled finance tda_cache block")
    else:
        warnings.extend(validate_fixed_payload(payload, main_ablation()))

    base = base_metrics(payload)
    test = test_metrics(payload, metric_name)
    base_value = metric(base, metric_name)
    test_value = metric(test, metric_name)
    delta = None if base_value is None or test_value is None else test_value - base_value

    return {
        "dataset": spec.dataset,
        "family": spec.family,
        "stage": spec.stage,
        "exists": True,
        "status": "ok" if not warnings else "warning",
        "warnings": warnings,
        "protocol_scope": scope,
        "protocol_version": protocol.get("version") if isinstance(protocol, dict) else None,
        "incontext_split": split,
        "incontext_enabled": incontext.get("enabled"),
        "base_metric": base_value,
        "test_metric": test_value,
        "delta": delta,
    }


def fmt(value: float | None) -> str:
    if value is None:
        return "NA"
    return f"{value:.4f}"


def print_summary(rows: list[dict[str, Any]], metric_name: str) -> None:
    headers = [
        "dataset",
        "family",
        "status",
        "scope",
        "inctx_split",
        f"base_{metric_name}",
        f"test_{metric_name}",
        "delta",
    ]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        values = [
            row["dataset"],
            row["family"],
            row["status"],
            str(row.get("protocol_scope")),
            str(row.get("incontext_split")),
            fmt(row.get("base_metric")),
            fmt(row.get("test_metric")),
            fmt(row.get("delta")),
        ]
        print("| " + " | ".join(values) + " |")


def print_warnings(rows: list[dict[str, Any]]) -> None:
    active = [row for row in rows if row["warnings"]]
    if not active:
        print("\nNo unified protocol warnings.")
        return
    print("\nUnified protocol warnings:")
    for row in active:
        print(f"\n# {row['dataset']}")
        for warning in row["warnings"]:
            print(f"- {warning}")


def plan_or_run(specs: list[UnifiedRunSpec], args: argparse.Namespace) -> int:
    exit_code = 0
    if args.action == "run":
        feature_cmd = shlex_join(
            [
                args.python,
                str(args.feature_builder_script),
                "--datasets",
                ",".join(spec.dataset for spec in specs),
                "--data_root",
                str(args.timecap_data_root),
                "--finance_event_token_path",
                str(args.finance_event_token_path),
                "--output",
                str(args.evidence_context_feature_path),
            ]
        )
        print("[evidence_context_features] build unified deterministic feature bank")
        print(feature_cmd)
        result = subprocess.run(feature_cmd, shell=True)
        if result.returncode != 0:
            print(f"feature builder failed with exit code {result.returncode}", file=sys.stderr)
            if args.stop_on_error:
                return result.returncode
            exit_code = result.returncode
    for spec in specs:
        path, payload = load_payload(spec, args.runs_root)
        audit = audit_payload(spec, payload, args.metric)
        reason = "missing" if payload is None else "invalid" if audit["warnings"] else "present"
        should_run = (
            args.action == "run"
            and (
                payload is None
                or args.rerun_existing
                or (args.rerun_invalid and bool(audit["warnings"]))
            )
        )
        cmd = build_unified_command(spec, args)
        print(f"[{spec.dataset}] {spec.stage} ({reason})")
        print(f"# artifact: {path if path is not None else args.runs_root / spec.run_name / spec.artifact_name}")
        print(cmd)
        if args.action != "run":
            continue
        if not should_run:
            print("# skip")
            continue
        result = subprocess.run(cmd, shell=True)
        if result.returncode != 0:
            exit_code = result.returncode
            print(f"command failed with exit code {result.returncode}: {spec.dataset}", file=sys.stderr)
            if args.stop_on_error:
                return exit_code
    return exit_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Unified TTA/TTT protocol runner and auditor. Main in-context TTA is "
            "test-only for every dataset; diagnostic/oracle modes stay outside this entry point."
        )
    )
    parser.add_argument(
        "--action",
        choices=["manifest", "plan", "run", "audit", "summary"],
        default="audit",
    )
    parser.add_argument("--datasets", default=None, help="Comma-separated dataset subset.")
    parser.add_argument("--metric", choices=["f1_macro", "accuracy", "auroc"], default="f1_macro")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    parser.add_argument("--runs_root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--timecap_data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--eval_script", type=Path, default=DEFAULT_EVAL_SCRIPT)
    parser.add_argument("--finance_script", type=Path, default=DEFAULT_FINANCE_SCRIPT)
    parser.add_argument("--feature_builder_script", type=Path, default=DEFAULT_FEATURE_BUILDER)
    parser.add_argument("--evidence_context_feature_path", type=Path, default=DEFAULT_EVIDENCE_CONTEXT_FEATURES)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--rerun_existing", action="store_true")
    parser.add_argument("--rerun_invalid", action="store_true")
    parser.add_argument("--stop_on_error", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Return non-zero from audit when warnings exist.")
    parser.add_argument("--show_warnings", action="store_true", help="Print protocol warnings in summary mode.")
    parser.add_argument("--finance_modalities", default="expert_gate")
    parser.add_argument("--finance_event_token_path", type=Path, default=DEFAULT_FINANCE_EVENT_TOKENS)
    parser.add_argument("--finance_c_grid", default=FINANCE_C_GRID)
    parser.add_argument("--finance_gate_grid", default=FINANCE_GATE_GRID)
    parser.add_argument("--finance_expert_gate_min_context_delta", type=float, default=0.02)
    parser.add_argument("--finance_tda_cache_selection_min_delta", type=float, default=0.05)
    parser.add_argument("--finance_tda_cache_text_weight", type=float, default=0.25)
    finance_incontext = parser.add_mutually_exclusive_group()
    finance_incontext.add_argument(
        "--finance_enable_test_time_incontext",
        dest="finance_enable_test_time_incontext",
        action="store_true",
        help="Enable finance test-time in-context TTA. This is the default main protocol.",
    )
    finance_incontext.add_argument(
        "--no_finance_test_time_incontext",
        dest="finance_enable_test_time_incontext",
        action="store_false",
        help="Disable finance test-time in-context TTA for an explicit ablation.",
    )
    parser.set_defaults(finance_enable_test_time_incontext=True)
    parser.add_argument("--finance_incontext_k", type=int, default=5)
    parser.add_argument("--finance_incontext_weight", type=float, default=0.05)
    parser.add_argument("--finance_incontext_label_confidence", type=float, default=0.5)
    parser.add_argument(
        "--finance_incontext_guard_mode",
        choices=["none", "agreement", "low_confidence", "agreement_or_low_confidence"],
        default="agreement_or_low_confidence",
    )
    parser.add_argument("--finance_incontext_base_confidence_threshold", type=float, default=0.35)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    specs = selected_specs(args.datasets)
    if args.action == "manifest":
        print(json.dumps([asdict(spec) for spec in specs], ensure_ascii=False, indent=2))
        return 0
    if args.action in {"plan", "run"}:
        return plan_or_run(specs, args)

    rows = []
    for spec in specs:
        _path, payload = load_payload(spec, args.runs_root)
        rows.append(audit_payload(spec, payload, args.metric))

    if args.format == "json":
        print(json.dumps(rows, ensure_ascii=False, allow_nan=True, indent=2))
    else:
        print_summary(rows, args.metric)
        if args.action == "audit" or args.show_warnings:
            print_warnings(rows)
    if args.strict and any(row["warnings"] for row in rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
