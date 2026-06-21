from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_RUNS = {
    "finance_sp500": "timecap_finance_sp500_expert_gate_testonly_incontext_tta_seed2026",
    "finance_nikkei": "timecap_finance_nikkei_expert_gate_testonly_incontext_tta_seed2026",
    "weather_ny": "weather_ny_summary_freq_gate_e50_seed2026",
    "weather_sf": "weather_sf_summary_freq_gate_e50_seed2026",
    "weather_hs": "weather_hs_summary_freq_gate_e50_seed2026",
    "healthcare_mortality": "healthcare_mortality_summary_freq_gate_e50_seed2026",
    "healthcare_positive": "healthcare_positive_summary_freq_gate_e50_seed2026",
}


def read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def metric(bundle: dict | None, key: str) -> float | None:
    if not bundle:
        return None
    value = bundle.get(key)
    return float(value) if value is not None else None


def best_by_metric(rows: list[dict], key: str = "f1_macro") -> dict | None:
    if not rows:
        return None
    return max(rows, key=lambda row: (float(row.get(key, float("-inf"))), float(row.get("accuracy", float("-inf")))))


def best_matching(rows: list[dict], **conditions) -> dict | None:
    matches = []
    for row in rows:
        ok = True
        for key, expected in conditions.items():
            if expected is None:
                continue
            value = row.get(key)
            if isinstance(expected, float):
                ok = abs(float(value) - expected) < 1e-8
            else:
                ok = value == expected
            if not ok:
                break
        if ok:
            matches.append(row)
    return best_by_metric(matches)


def first_existing(run_dir: Path, names: list[str]) -> dict | None:
    for name in names:
        payload = read_json(run_dir / name)
        if payload is not None:
            return payload
    return None


def protocol_scope(payload: dict | None) -> str:
    if not payload:
        return "missing"
    return str(
        payload.get("protocol_scope")
        or payload.get("offline_llm", {}).get("protocol_scope")
        or payload.get("test_time_incontext_tta", {}).get("protocol_scope")
        or "legacy"
    )


def protocol_version(payload: dict | None) -> str | None:
    if not payload:
        return None
    protocol = payload.get("unified_tta_ttt_protocol")
    if isinstance(protocol, dict):
        return str(protocol.get("version")) if protocol.get("version") is not None else None
    return None


def main_incontext_payload(
    payload: dict | None,
    *,
    include_legacy: bool = False,
    include_diagnostic: bool = False,
) -> bool:
    if not payload:
        return False
    scope = protocol_scope(payload)
    if scope == "main" and protocol_version(payload) == "test_time_incontext_tta_v2":
        return True
    if include_diagnostic and scope == "diagnostic":
        return True
    if include_legacy and scope == "legacy":
        method = str(payload.get("method", ""))
        return bool(payload.get("test_time_incontext_tta")) and method.startswith("test_time_incontext")
    return False


def result_metrics(payload: dict | None, fallback_key: str = "eval_best") -> dict | None:
    if not payload:
        return None
    return payload.get("test_metrics") or payload.get(fallback_key)


def row_for_dataset(
    dataset: str,
    run_dir: Path,
    *,
    include_legacy: bool = False,
    include_diagnostic: bool = False,
) -> dict:
    train_summary = read_json(run_dir / "summary.json") or {}
    summary_is_main = main_incontext_payload(
        train_summary,
        include_legacy=include_legacy,
        include_diagnostic=include_diagnostic,
    )
    if summary_is_main:
        raw_base = train_summary.get("base_test_metrics_before_evidence_context")
        evidence_context = (
            train_summary.get("test_metrics_before_tda_cache")
            or train_summary.get("base_test_metrics_before_incontext_tta")
            or train_summary.get("base_test_metrics_before_test_time_tta")
            or train_summary.get("test_time_incontext_tta", {}).get("base_test_metrics_before_incontext_tta")
        )
        base = (
            train_summary.get("base_test_metrics_before_incontext_tta")
            or train_summary.get("base_test_metrics_before_test_time_tta")
            or train_summary.get("test_time_incontext_tta", {}).get("base_test_metrics_before_incontext_tta")
        )
        summary_incontext = train_summary.get("test_metrics")
        summary_tda = train_summary.get("test_tda_metrics_before_incontext_tta")
    elif include_legacy:
        base = (
            train_summary.get("base_test_metrics_before_incontext_tta")
            or train_summary.get("base_test_metrics_before_test_time_tta")
            or train_summary.get("test_metrics", {})
        )
        summary_incontext = None
        summary_tda = None
        raw_base = base
        evidence_context = base
    else:
        base = None
        raw_base = None
        evidence_context = None
        summary_incontext = None
        summary_tda = None

    tda_best = summary_tda
    tda_payload = None
    if include_legacy or include_diagnostic:
        tda_payload = first_existing(
            run_dir,
            [
                "cache_tta_guarded_delta002_prior_log_probs_query_cache_gate.json",
                "cache_tta_adaptive_prior_log_probs_query_cache_gate.json",
                "cache_tta_prior_log_probs_query_cache_gate_smokegrid.json",
            ],
        )
    if tda_payload is not None:
        tda_best = tda_payload.get("eval_best") or tda_payload.get("best_eval") or tda_payload.get("best_tune")

    offline_payload = first_existing(
        run_dir,
        [
            "offline_fixed_minority_boost_gate.json",
            "offline_fixed_soft_minority_boost_gate.json",
            "cache_tta_llm_offline_incontext.json",
        ],
    )
    reliable_payload = first_existing(
        run_dir,
        [
            "offline_oracle_joint_tda_incontext_consensus_uncertain_thr.json",
            "offline_oracle_joint_tda_incontext_consensus_uncertain.json",
        ],
    )
    minority_gate_payload = first_existing(
        run_dir,
        [
            "offline_fixed_minority_boost_gate.json",
            "offline_fixed_soft_minority_boost_gate.json",
        ],
    )

    incontext_only = summary_incontext
    tda_incontext = None
    if main_incontext_payload(
        offline_payload,
        include_legacy=include_legacy,
        include_diagnostic=include_diagnostic,
    ):
        rows = offline_payload.get("test_grid", []) or offline_payload.get("eval_grid", [])
        base = offline_payload.get("base_test_metrics_before_incontext_tta") or base
        raw_base = offline_payload.get("base_test_metrics_before_evidence_context") or raw_base
        evidence_context = offline_payload.get("test_metrics_before_tda_cache") or evidence_context
        tda_best = offline_payload.get("test_tda_metrics_before_incontext_tta") or tda_best
        incontext_only = best_matching(rows, alpha=0.0)
        tda_incontext = result_metrics(offline_payload) or best_by_metric(rows)

    reliable = None
    if main_incontext_payload(
        reliable_payload,
        include_legacy=include_legacy,
        include_diagnostic=include_diagnostic,
    ):
        reliable = result_metrics(reliable_payload) or best_by_metric(
            reliable_payload.get("test_grid", []) or reliable_payload.get("eval_grid", [])
        )

    minority_gate = None
    if main_incontext_payload(
        minority_gate_payload,
        include_legacy=include_legacy,
        include_diagnostic=include_diagnostic,
    ):
        minority_gate = result_metrics(minority_gate_payload) or best_by_metric(
            minority_gate_payload.get("test_grid", []) or minority_gate_payload.get("eval_grid", [])
        )

    return {
        "dataset": dataset,
        "run_dir": str(run_dir),
        "raw_base": raw_base,
        "base": base,
        "evidence_context": evidence_context,
        "tda": tda_best,
        "incontext": incontext_only,
        "tda_incontext": tda_incontext,
        "reliable_gate": reliable,
        "minority_gate": minority_gate,
    }


def fmt(value: float | None) -> str:
    return "NA" if value is None else f"{value:.4f}"


def delta(value: float | None, base: float | None) -> str:
    if value is None or base is None:
        return ""
    return f"{value - base:+.4f}"


def print_markdown(rows: list[dict], metric_name: str) -> None:
    headers = [
        "dataset",
        "base",
        "evidence-context",
        "TDA",
        "in-context",
        "TDA+in-context",
        "reliable gate",
        "minority gate",
    ]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        base = metric(row["base"], metric_name)
        raw_base = metric(row.get("raw_base"), metric_name)
        evidence_value = metric(row["evidence_context"], metric_name)
        tda_value = metric(row["tda"], metric_name)
        values = [
            row["dataset"],
            fmt(raw_base),
            f"{fmt(evidence_value)} {delta(evidence_value, raw_base)}",
            f"{fmt(tda_value)} {delta(tda_value, evidence_value)}",
            f"{fmt(metric(row['incontext'], metric_name))} {delta(metric(row['incontext'], metric_name), base)}",
            f"{fmt(metric(row['tda_incontext'], metric_name))} {delta(metric(row['tda_incontext'], metric_name), base)}",
            f"{fmt(metric(row['reliable_gate'], metric_name))} {delta(metric(row['reliable_gate'], metric_name), base)}",
            f"{fmt(metric(row['minority_gate'], metric_name))} {delta(metric(row['minority_gate'], metric_name), base)}",
        ]
        print("| " + " | ".join(values) + " |")


def print_csv(rows: list[dict], metric_name: str) -> None:
    columns = ["dataset", "raw_base", "evidence_context", "base", "tda", "incontext", "tda_incontext", "reliable_gate", "minority_gate"]
    print(",".join(columns))
    for row in rows:
        values = [row["dataset"]]
        for key in columns[1:]:
            values.append(fmt(metric(row[key], metric_name)))
        print(",".join(values))


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize offline TDA + in-context ablations.")
    parser.add_argument(
        "--runs_root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "runs_fnspid_structured",
    )
    parser.add_argument("--metric", choices=["f1_macro", "accuracy", "auroc"], default="f1_macro")
    parser.add_argument("--format", choices=["markdown", "csv", "json"], default="markdown")
    parser.add_argument(
        "--include_legacy",
        action="store_true",
        help="Include legacy in-context artifacts that do not declare unified_tta_ttt_protocol.",
    )
    parser.add_argument(
        "--include_diagnostic",
        action="store_true",
        help="Include diagnostic artifacts. Excluded by default from the main table.",
    )
    args = parser.parse_args()

    rows = []
    for dataset, run_name in DEFAULT_RUNS.items():
        rows.append(
            row_for_dataset(
                dataset,
                args.runs_root / run_name,
                include_legacy=args.include_legacy,
                include_diagnostic=args.include_diagnostic,
            )
        )

    if args.format == "json":
        print(json.dumps(rows, ensure_ascii=False, allow_nan=True, indent=2))
    elif args.format == "csv":
        print_csv(rows, args.metric)
    else:
        print_markdown(rows, args.metric)


if __name__ == "__main__":
    main()
