from __future__ import annotations

import argparse
import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_RUNS = {
    "finance_sp500": "timecap_finance_sp500_price_summary_freq_qwen_sigmoid_gated_e50_seed2022",
    "finance_nikkei": "timecap_finance_nikkei_price_summary_freq_qwen_sigmoid_gated_e50_seed2024",
    "weather_ny": "weather_ny_price_freq_gate_e50_seed2026",
    "weather_sf": "weather_sf_price_freq_gate_e50_seed2026",
    "weather_hs": "weather_hs_price_freq_gate_e50_seed2026",
    "healthcare_mortality": "healthcare_mortality_price_freq_gate_e50_seed2026",
    "healthcare_positive": "healthcare_positive_price_freq_gate_e50_seed2026",
}

DEFAULT_DATA_ROOT = Path(__file__).resolve().parents[4] / "dataset"

DEFAULT_FIXED = {
    "k": "10",
    "alpha": "0.1",
    "temperature": "0.05",
    "cache_confidence_threshold": "0.67",
    "base_confidence_threshold": "1.0",
    "adaptive_power": "1.0",
    "cache_update_mode": "fixed",
    "llm_confidence_threshold": "0.67",
    "reliable_gate_cache_confidence_threshold": "0.67",
    "prior_tau": "0.0",
    "llm_beta": "1.0",
    "cache_logit_mode": "prior_log_probs",
    "cache_similarity_mode": "query_cache_gate",
    "reliable_gate_cache_mode": "probs",
    "offline_llm_fallback_source": "base",
    "offline_llm_source": "incontext",
    "offline_llm_incontext_k": "5",
    "meta_gate_steps": "300",
    "meta_gate_lr": "0.05",
    "meta_gate_l2": "0.01",
    "meta_gate_init_bias": "-2.0",
    "meta_gate_min_train_available": "20",
}


@dataclass(frozen=True)
class FixedAblation:
    key: str
    label: str
    filenames: tuple[str, ...]
    fusion_mode: str
    label_confidence: float
    cache_confidence_threshold: float
    llm_confidence_threshold: float
    reliable_gate_cache_confidence_threshold: float
    fallback_source: str
    note: str
    cache_update_mode: str = "fixed"
    base_confidence_threshold: float = 1.0
    adaptive_power: float = 1.0


CORE_ABLATIONS = [
    FixedAblation(
        key="no_agreement_hard",
        label="no agreement, hard label",
        filenames=("offline_fixed_no_agreement_hard_label.json",),
        fusion_mode="confidence_gate",
        label_confidence=1.0,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.67,
        fallback_source="base",
        note="Uses confidence gating only; hard one-hot offline LLM labels.",
    ),
    FixedAblation(
        key="agreement_hard",
        label="agreement gate, hard label",
        filenames=("offline_fixed_agreement_gate_hard_label.json",),
        fusion_mode="tda_or_cache_agreement_gate",
        label_confidence=1.0,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.67,
        fallback_source="base",
        note="Accepts LLM only when it agrees with TDA or support cache.",
    ),
    FixedAblation(
        key="agreement_soft",
        label="agreement gate, soft label",
        filenames=("offline_fixed_agreement_gate_soft_label.json",),
        fusion_mode="tda_or_cache_agreement_gate",
        label_confidence=0.85,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.67,
        fallback_source="base",
        note="Same agreement gate, with smoothed offline LLM labels.",
    ),
    FixedAblation(
        key="minority_boost_no_cache_conf",
        label="minority boost, no cache conf",
        filenames=("offline_fixed_minority_boost_no_cache_conf_decoupled.json",),
        fusion_mode="minority_boost_agreement_gate",
        label_confidence=0.85,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.0,
        fallback_source="base",
        note=(
            "Full minority-boost gate with support-cache confidence threshold disabled, "
            "while keeping the LLM confidence threshold fixed."
        ),
    ),
    FixedAblation(
        key="minority_boost",
        label="minority boost",
        filenames=("offline_fixed_minority_boost_gate.json", "offline_fixed_soft_minority_boost_gate.json"),
        fusion_mode="minority_boost_agreement_gate",
        label_confidence=0.85,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.67,
        fallback_source="base",
        note="Current fixed configuration.",
    ),
    FixedAblation(
        key="minority_boost_tda_fallback",
        label="minority boost, TDA fallback",
        filenames=("offline_fixed_minority_boost_gate_tda_fallback.json",),
        fusion_mode="minority_boost_agreement_gate",
        label_confidence=0.85,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.67,
        fallback_source="tda",
        note="Same minority-boost gate, but fallback distribution comes from TDA logits rather than raw base logits.",
    ),
    FixedAblation(
        key="reliability_weighted",
        label="reliability weighted",
        filenames=("offline_fixed_reliability_weighted_mixture.json",),
        fusion_mode="reliability_weighted_mixture",
        label_confidence=0.85,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.67,
        fallback_source="base",
        note=(
            "Continuous reliability mixture using LLM confidence plus TDA/cache support, "
            "instead of a hard agreement-only accept mask."
        ),
    ),
]

DIAGNOSTIC_ABLATIONS = [
    FixedAblation(
        key="reliability_weighted_adaptive_tda",
        label="reliability weighted, adaptive TDA",
        filenames=("offline_fixed_reliability_weighted_adaptive_tda.json",),
        fusion_mode="reliability_weighted_mixture",
        label_confidence=0.85,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.67,
        fallback_source="base",
        note="Same reliability-weighted LLM fusion, using sample-wise adaptive TDA cache update.",
        cache_update_mode="adaptive",
    ),
    FixedAblation(
        key="uncertainty_adaptive_mixture",
        label="uncertainty adaptive mixture",
        filenames=("offline_fixed_uncertainty_adaptive_mixture.json",),
        fusion_mode="adaptive_mixture",
        label_confidence=0.85,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.67,
        fallback_source="base",
        note=(
            "No-training test-time mixture that weights LLM labels by their confidence "
            "and the current TDA uncertainty."
        ),
    ),
    FixedAblation(
        key="consensus_uncertain_mixture",
        label="consensus uncertain mixture",
        filenames=("offline_fixed_consensus_uncertain_mixture.json",),
        fusion_mode="consensus_uncertain_mixture",
        label_confidence=0.85,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.67,
        fallback_source="base",
        note=(
            "No-training test-time mixture that accepts LLM support on TDA agreement "
            "or low-confidence TDA samples, with uncertainty-scaled weight."
        ),
    ),
    FixedAblation(
        key="no_agreement_hard_adaptive_tda",
        label="no agreement, hard label, adaptive TDA",
        filenames=("offline_fixed_no_agreement_hard_adaptive_tda.json",),
        fusion_mode="confidence_gate",
        label_confidence=1.0,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.67,
        fallback_source="base",
        note="Confidence-gated hard LLM correction on top of sample-wise adaptive TDA.",
        cache_update_mode="adaptive",
    ),
    FixedAblation(
        key="minority_boost_no_cache_conf_adaptive_tda",
        label="minority boost, no cache conf, adaptive TDA",
        filenames=("offline_fixed_minority_boost_no_cache_conf_adaptive_tda.json",),
        fusion_mode="minority_boost_agreement_gate",
        label_confidence=0.85,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.0,
        fallback_source="base",
        note=(
            "Minority-boost gate with support-cache confidence disabled, "
            "using sample-wise adaptive TDA cache update."
        ),
        cache_update_mode="adaptive",
    ),
    FixedAblation(
        key="support_routed_reliability",
        label="support-routed reliability",
        filenames=("offline_fixed_support_routed_reliability_mixture.json",),
        fusion_mode="support_routed_reliability_mixture",
        label_confidence=0.85,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.67,
        fallback_source="base",
        note=(
            "Unsupervised test-time reliability router: uses LLM only when TDA/cache support it "
            "or TDA is uncertain and the LLM is more confident."
        ),
    ),
    FixedAblation(
        key="meta_reliability_gate",
        label="meta reliability gate",
        filenames=("offline_fixed_meta_reliability_gate.json",),
        fusion_mode="meta_reliability_gate",
        label_confidence=0.85,
        cache_confidence_threshold=0.67,
        llm_confidence_threshold=0.67,
        reliable_gate_cache_confidence_threshold=0.67,
        fallback_source="base",
        note=(
            "Learns a small reliability gate on the tune split from TDA/cache/LLM confidence "
            "features, then applies the learned sample-wise mixture on eval."
        ),
    ),
]

FIXED_ABLATIONS = CORE_ABLATIONS
ALL_ABLATIONS = CORE_ABLATIONS + DIAGNOSTIC_ABLATIONS

CONTRIBUTIONS = [
    ("agreement_gate", "agreement_hard", "no_agreement_hard"),
    ("soft_label", "agreement_soft", "agreement_hard"),
    ("minority_boost", "minority_boost_no_cache_conf", "agreement_soft"),
    ("cache_confidence", "minority_boost", "minority_boost_no_cache_conf"),
    ("tda_fallback", "minority_boost_tda_fallback", "minority_boost"),
    ("reliability_weighting", "reliability_weighted", "agreement_soft"),
]

DIAGNOSTIC_CONTRIBUTIONS = [
    ("adaptive_reliability", "reliability_weighted_adaptive_tda", "reliability_weighted"),
    ("uncertainty_mixture", "uncertainty_adaptive_mixture", "agreement_soft"),
    ("consensus_uncertain", "consensus_uncertain_mixture", "agreement_soft"),
    ("adaptive_hard", "no_agreement_hard_adaptive_tda", "no_agreement_hard"),
    (
        "adaptive_minority_no_cache",
        "minority_boost_no_cache_conf_adaptive_tda",
        "minority_boost_no_cache_conf",
    ),
    ("support_routing", "support_routed_reliability", "reliability_weighted"),
    ("meta_gate", "meta_reliability_gate", "agreement_soft"),
]

ORACLE_FILES = {
    "oracle_tda_incontext": ("offline_oracle_joint_tda_incontext.json",),
    "oracle_consensus_uncertain": (
        "offline_oracle_joint_tda_incontext_consensus_uncertain_thr.json",
        "offline_oracle_joint_tda_incontext_consensus_uncertain.json",
    ),
    "oracle_adaptive_all": ("offline_oracle_adaptive_all.json",),
}


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _single_value(values: Any) -> float | str | None:
    if isinstance(values, list) and len(values) == 1:
        value = values[0]
        if isinstance(value, (int, float, str)):
            return value
    return None


def first_existing_payload(run_dir: Path, filenames: tuple[str, ...]) -> tuple[Path | None, dict[str, Any] | None]:
    for name in filenames:
        path = run_dir / name
        payload = read_json(path)
        if payload is not None:
            return path, payload
    return None, None


def metric(row: dict[str, Any] | None, key: str) -> float | None:
    if not row:
        return None
    value = row.get(key)
    if value is None:
        return None
    return float(value)


def best_by_metric(rows: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    if not rows:
        return None
    return max(rows, key=lambda row: (float(row.get(key, float("-inf"))), float(row.get("f1_macro", float("-inf"))), float(row.get("accuracy", float("-inf")))))


def result_row(payload: dict[str, Any] | None, metric_name: str, oracle: bool = False) -> dict[str, Any] | None:
    if not payload:
        return None
    if oracle:
        return payload.get("eval_best_by_test") or best_by_metric(payload.get("eval_grid", []), metric_name)
    return (
        payload.get("test_metrics")
        or payload.get("eval_best")
        or payload.get("best_eval")
        or payload.get("best_tune")
        or best_by_metric(payload.get("test_grid", []) or payload.get("eval_grid", []), metric_name)
    )


def protocol_scope(payload: dict[str, Any] | None) -> str:
    if not payload:
        return "missing"
    return str(
        payload.get("protocol_scope")
        or payload.get("offline_llm", {}).get("protocol_scope")
        or payload.get("test_time_incontext_tta", {}).get("protocol_scope")
        or "legacy"
    )


def validate_fixed_payload(payload: dict[str, Any] | None, ablation: FixedAblation) -> list[str]:
    if not payload:
        return []
    warnings: list[str] = []
    scope = protocol_scope(payload)
    if scope != "main":
        warnings.append(f"protocol_scope={scope!r}, expected 'main' for fixed test-time in-context TTA")
    result_grid = payload.get("test_grid") or payload.get("eval_grid")
    if isinstance(result_grid, list) and len(result_grid) != 1:
        warnings.append(f"expected fixed single-row test_grid/eval_grid, found {len(result_grid)} rows")
    offline = payload.get("offline_llm", {})
    search = payload.get("search", {})
    row = payload.get("test_metrics") or payload.get("eval_best") or payload.get("best_eval") or payload.get("best_tune") or {}

    actual_fusion_mode = (
        offline.get("fusion_mode")
        or search.get("offline_llm_fusion_mode")
        or row.get("offline_llm_fusion_mode")
    )
    if actual_fusion_mode != ablation.fusion_mode:
        warnings.append(f"fusion_mode={actual_fusion_mode!r}, expected {ablation.fusion_mode!r}")

    actual_label_conf = offline.get("label_confidence")
    if actual_label_conf is None:
        actual_label_conf = search.get("offline_llm_label_confidence")
    if actual_label_conf is not None and abs(float(actual_label_conf) - float(ablation.label_confidence)) > 1e-8:
        warnings.append(f"label_confidence={float(actual_label_conf):g}, expected {ablation.label_confidence:g}")

    actual_cache_thr = _single_value(search.get("confidence_threshold_values"))
    if actual_cache_thr is None:
        actual_cache_thr = row.get("confidence_threshold")
    if actual_cache_thr is not None and abs(float(actual_cache_thr) - float(ablation.cache_confidence_threshold)) > 1e-8:
        warnings.append(
            f"cache_confidence_threshold={float(actual_cache_thr):g}, expected {ablation.cache_confidence_threshold:g}"
        )

    actual_update_mode = search.get("cache_update_mode") or row.get("cache_update_mode") or DEFAULT_FIXED["cache_update_mode"]
    if actual_update_mode != ablation.cache_update_mode:
        warnings.append(f"cache_update_mode={actual_update_mode!r}, expected {ablation.cache_update_mode!r}")

    actual_base_conf_thr = _single_value(search.get("base_confidence_threshold_values"))
    if actual_base_conf_thr is None:
        actual_base_conf_thr = row.get("base_confidence_threshold")
    if actual_base_conf_thr is None:
        actual_base_conf_thr = DEFAULT_FIXED["base_confidence_threshold"]
    if abs(float(actual_base_conf_thr) - float(ablation.base_confidence_threshold)) > 1e-8:
        warnings.append(
            f"base_confidence_threshold={float(actual_base_conf_thr):g}, expected {ablation.base_confidence_threshold:g}"
        )

    actual_adaptive_power = _single_value(search.get("adaptive_power_values"))
    if actual_adaptive_power is None:
        actual_adaptive_power = row.get("adaptive_power")
    if actual_adaptive_power is None:
        actual_adaptive_power = DEFAULT_FIXED["adaptive_power"]
    if abs(float(actual_adaptive_power) - float(ablation.adaptive_power)) > 1e-8:
        warnings.append(f"adaptive_power={float(actual_adaptive_power):g}, expected {ablation.adaptive_power:g}")

    actual_llm_thr = row.get("llm_confidence_threshold")
    if actual_llm_thr is None:
        actual_llm_thr = _single_value(offline.get("confidence_threshold_values"))
    if actual_llm_thr is not None and abs(float(actual_llm_thr) - float(ablation.llm_confidence_threshold)) > 1e-8:
        warnings.append(
            f"llm_confidence_threshold={float(actual_llm_thr):g}, expected {ablation.llm_confidence_threshold:g}"
        )

    actual_support_cache_thr = row.get("reliable_gate_cache_confidence_threshold")
    if actual_support_cache_thr is None:
        actual_support_cache_thr = _single_value(offline.get("reliable_gate_cache_confidence_threshold_values"))
    if actual_support_cache_thr is None:
        actual_support_cache_thr = _single_value(search.get("reliable_gate_cache_confidence_threshold_values"))
    if actual_support_cache_thr is not None and abs(float(actual_support_cache_thr) - float(ablation.reliable_gate_cache_confidence_threshold)) > 1e-8:
        warnings.append(
            "reliable_gate_cache_confidence_threshold="
            f"{float(actual_support_cache_thr):g}, expected {ablation.reliable_gate_cache_confidence_threshold:g}"
        )

    actual_cache_mode = offline.get("reliable_gate_cache_mode") or search.get("reliable_gate_cache_mode") or row.get("reliable_gate_cache_mode")
    if actual_cache_mode is not None and actual_cache_mode != DEFAULT_FIXED["reliable_gate_cache_mode"]:
        warnings.append(
            f"reliable_gate_cache_mode={actual_cache_mode!r}, expected {DEFAULT_FIXED['reliable_gate_cache_mode']!r}"
        )

    actual_fallback_source = (
        offline.get("fallback_source")
        or search.get("offline_llm_fallback_source")
        or row.get("offline_llm_fallback_source")
    )
    if actual_fallback_source is not None and actual_fallback_source != ablation.fallback_source:
        warnings.append(
            f"offline_llm_fallback_source={actual_fallback_source!r}, expected {ablation.fallback_source!r}"
        )
    return warnings


def base_row(
    run_dir: Path,
    fixed_payloads: list[dict[str, Any] | None],
    *,
    allow_legacy_summary: bool = False,
) -> dict[str, Any] | None:
    for payload in fixed_payloads:
        if payload and payload.get("base_test_metrics_before_incontext_tta"):
            return payload["base_test_metrics_before_incontext_tta"]
        if payload and payload.get("eval_base"):
            return payload["eval_base"]
    if not allow_legacy_summary:
        return None
    summary = read_json(run_dir / "summary.json") or {}
    return summary.get("test_metrics")


def fmt(value: float | None) -> str:
    return "NA" if value is None else f"{value:.4f}"


def delta(value: float | None, base: float | None) -> str:
    if value is None or base is None:
        return ""
    return f"{value - base:+.4f}"


def build_run_command(
    script_path: Path,
    dataset: str,
    run_dir: Path,
    ablation: FixedAblation,
    data_root: Path = DEFAULT_DATA_ROOT,
    python_executable: str = "python",
) -> str:
    offline_protocol = (
        "tune_calibrated_diagnostic"
        if ablation.fusion_mode == "meta_reliability_gate"
        else "test_time"
    )
    args = [
        python_executable,
        str(script_path),
        "--method",
        "tda_llm_offline",
        "--run_dir",
        str(run_dir),
        "--timecap_dataset",
        dataset,
        "--timecap_data_root",
        str(data_root),
        "--cache_logit_mode",
        DEFAULT_FIXED["cache_logit_mode"],
        "--cache_similarity_mode",
        DEFAULT_FIXED["cache_similarity_mode"],
        "--reliable_gate_cache_mode",
        DEFAULT_FIXED["reliable_gate_cache_mode"],
        "--k_values",
        DEFAULT_FIXED["k"],
        "--alpha_values",
        DEFAULT_FIXED["alpha"],
        "--temperature_values",
        DEFAULT_FIXED["temperature"],
        "--confidence_threshold_values",
        f"{ablation.cache_confidence_threshold:g}",
        "--base_confidence_threshold_values",
        f"{ablation.base_confidence_threshold:g}",
        "--adaptive_power_values",
        f"{ablation.adaptive_power:g}",
        "--cache_update_mode",
        ablation.cache_update_mode,
        "--prior_tau_values",
        DEFAULT_FIXED["prior_tau"],
        "--llm_beta_values",
        DEFAULT_FIXED["llm_beta"],
        "--offline_llm_source",
        DEFAULT_FIXED["offline_llm_source"],
        "--offline_llm_protocol",
        offline_protocol,
        "--offline_llm_incontext_k",
        DEFAULT_FIXED["offline_llm_incontext_k"],
        "--offline_llm_fusion_mode",
        ablation.fusion_mode,
        "--offline_llm_label_confidence",
        f"{ablation.label_confidence:g}",
        "--offline_llm_confidence_threshold_values",
        f"{ablation.llm_confidence_threshold:g}",
        "--reliable_gate_cache_confidence_threshold_values",
        f"{ablation.reliable_gate_cache_confidence_threshold:g}",
        "--offline_llm_fallback_source",
        ablation.fallback_source,
        "--output",
        str(run_dir / ablation.filenames[0]),
    ]
    if ablation.fusion_mode == "meta_reliability_gate":
        args.extend(
            [
                "--meta_gate_steps",
                DEFAULT_FIXED["meta_gate_steps"],
                "--meta_gate_lr",
                DEFAULT_FIXED["meta_gate_lr"],
                "--meta_gate_l2",
                DEFAULT_FIXED["meta_gate_l2"],
                "--meta_gate_init_bias",
                DEFAULT_FIXED["meta_gate_init_bias"],
                "--meta_gate_min_train_available",
                DEFAULT_FIXED["meta_gate_min_train_available"],
            ]
        )
    return " ".join(shlex.quote(item) for item in args)


def collect_dataset(
    dataset: str,
    run_dir: Path,
    metric_name: str,
    script_path: Path,
    ablations: list[FixedAblation] | None = None,
    contributions_spec: list[tuple[str, str, str]] | None = None,
    allow_diagnostic_protocol: bool = False,
    allow_legacy_protocol: bool = False,
    include_oracle: bool = False,
) -> dict[str, Any]:
    ablations = FIXED_ABLATIONS if ablations is None else ablations
    contributions_spec = CONTRIBUTIONS if contributions_spec is None else contributions_spec
    fixed: dict[str, dict[str, Any] | None] = {}
    fixed_payloads: list[dict[str, Any] | None] = []
    files: dict[str, str | None] = {}
    missing_commands: dict[str, str] = {}
    validation_warnings: dict[str, list[str]] = {}
    diagnostic_keys = {item.key for item in DIAGNOSTIC_ABLATIONS}

    for ablation in ablations:
        path, payload = first_existing_payload(run_dir, ablation.filenames)
        warnings = validate_fixed_payload(payload, ablation)
        scope = protocol_scope(payload)
        accepted = payload is not None and (
            scope == "main"
            or (
                allow_diagnostic_protocol
                and ablation.key in diagnostic_keys
                and scope == "diagnostic"
            )
            or (allow_legacy_protocol and scope == "legacy")
        )
        usable_payload = payload if accepted else None
        fixed_payloads.append(usable_payload)
        fixed[ablation.key] = result_row(usable_payload, metric_name)
        files[ablation.key] = str(path) if path is not None else None
        validation_warnings[ablation.key] = warnings if usable_payload is not None else []
        if usable_payload is None:
            missing_commands[ablation.key] = build_run_command(script_path, dataset, run_dir, ablation)

    base = base_row(run_dir, fixed_payloads, allow_legacy_summary=allow_legacy_protocol)
    contributions = {}
    for key, plus_key, minus_key in contributions_spec:
        plus = metric(fixed.get(plus_key), metric_name)
        minus = metric(fixed.get(minus_key), metric_name)
        contributions[key] = None if plus is None or minus is None else plus - minus

    oracle = {}
    oracle_files = {}
    if include_oracle:
        for key, names in ORACLE_FILES.items():
            path, payload = first_existing_payload(run_dir, names)
            oracle[key] = result_row(payload, metric_name, oracle=True)
            oracle_files[key] = str(path) if path is not None else None

    result = {
        "dataset": dataset,
        "run_dir": str(run_dir),
        "base": base,
        "fixed": fixed,
        "fixed_files": files,
        "contributions": contributions,
        "missing_commands": missing_commands,
        "validation_warnings": validation_warnings,
    }
    if include_oracle:
        result["oracle"] = oracle
        result["oracle_files"] = oracle_files
    return result


def print_fixed_table(rows: list[dict[str, Any]], metric_name: str, ablations: list[FixedAblation] | None = None) -> None:
    ablations = FIXED_ABLATIONS if ablations is None else ablations
    headers = ["dataset", "base"] + [ablation.key for ablation in ablations]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        base_value = metric(row["base"], metric_name)
        values = [row["dataset"], fmt(base_value)]
        for ablation in ablations:
            value = metric(row["fixed"].get(ablation.key), metric_name)
            values.append(f"{fmt(value)} {delta(value, base_value)}".rstrip())
        print("| " + " | ".join(values) + " |")


def print_contribution_table(rows: list[dict[str, Any]], contributions_spec: list[tuple[str, str, str]] | None = None) -> None:
    contributions_spec = CONTRIBUTIONS if contributions_spec is None else contributions_spec
    headers = ["dataset"] + [key for key, _plus, _minus in contributions_spec]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        values = [row["dataset"]]
        for key, _plus, _minus in contributions_spec:
            values.append(fmt(row["contributions"].get(key)))
        print("| " + " | ".join(values) + " |")


def print_method_stats(rows: list[dict[str, Any]], metric_name: str, ablations: list[FixedAblation]) -> None:
    headers = ["method", "mean_delta", "min_delta", "max_delta", "wins"]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for ablation in ablations:
        deltas = []
        for row in rows:
            base_value = metric(row["base"], metric_name)
            value = metric(row["fixed"].get(ablation.key), metric_name)
            if value is None or base_value is None or value != value or base_value != base_value:
                continue
            deltas.append(value - base_value)
        if not deltas:
            values = [ablation.key, "nan", "nan", "nan", "0/0"]
        else:
            wins = sum(value > 0 for value in deltas)
            values = [
                ablation.key,
                fmt(sum(deltas) / len(deltas)),
                fmt(min(deltas)),
                fmt(max(deltas)),
                f"{wins}/{len(deltas)}",
            ]
        print("| " + " | ".join(values) + " |")


def print_oracle_table(rows: list[dict[str, Any]], metric_name: str) -> None:
    headers = ["dataset"] + list(ORACLE_FILES)
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        values = [row["dataset"]]
        for key in ORACLE_FILES:
            values.append(fmt(metric(row["oracle"].get(key), metric_name)))
        print("| " + " | ".join(values) + " |")


def print_missing_commands(rows: list[dict[str, Any]]) -> None:
    any_missing = False
    for row in rows:
        commands = row["missing_commands"]
        if not commands:
            continue
        any_missing = True
        print(f"\n# {row['dataset']}")
        for key in sorted(commands):
            print(f"# {key}")
            print(commands[key])
    if not any_missing:
        print("\nNo missing fixed ablation outputs.")


def print_warnings(rows: list[dict[str, Any]]) -> None:
    any_warning = False
    for row in rows:
        warnings = row["validation_warnings"]
        active = {key: value for key, value in warnings.items() if value}
        if not active:
            continue
        any_warning = True
        print(f"\n# {row['dataset']}")
        for key in sorted(active):
            joined = "; ".join(active[key])
            print(f"- {key}: {joined}")
    if not any_warning:
        print("\nNo fixed-payload validation warnings.")


def print_csv(
    rows: list[dict[str, Any]],
    metric_name: str,
    ablations: list[FixedAblation] | None = None,
    contributions_spec: list[tuple[str, str, str]] | None = None,
    include_oracle: bool = False,
) -> None:
    ablations = FIXED_ABLATIONS if ablations is None else ablations
    contributions_spec = CONTRIBUTIONS if contributions_spec is None else contributions_spec
    columns = ["dataset", "base"]
    columns.extend(f"fixed_{ablation.key}" for ablation in ablations)
    columns.extend(f"contrib_{key}" for key, _plus, _minus in contributions_spec)
    if include_oracle:
        columns.extend(f"oracle_{key}" for key in ORACLE_FILES)
    print(",".join(columns))
    for row in rows:
        values = [row["dataset"], fmt(metric(row["base"], metric_name))]
        values.extend(fmt(metric(row["fixed"].get(ablation.key), metric_name)) for ablation in ablations)
        values.extend(fmt(row["contributions"].get(key)) for key, _plus, _minus in contributions_spec)
        if include_oracle:
            values.extend(fmt(metric(row["oracle"].get(key), metric_name)) for key in ORACLE_FILES)
        print(",".join(values))


def parse_dataset_filter(value: str | None) -> set[str] | None:
    if not value:
        return None
    items = {part.strip() for part in value.split(",") if part.strip()}
    if not items:
        return None
    unknown = items - set(DEFAULT_RUNS)
    if unknown:
        raise ValueError(f"Unknown dataset(s): {sorted(unknown)}")
    return items


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize fixed offline gate ablations separately from oracle grids. "
            "Missing fixed ablation result files are reported instead of inferred."
        )
    )
    parser.add_argument(
        "--runs_root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "runs_fnspid_structured",
    )
    parser.add_argument(
        "--eval_script",
        type=Path,
        default=Path(__file__).with_name("ttt_structured_only.py"),
        help="Path used when printing commands for missing fixed ablation outputs.",
    )
    parser.add_argument("--datasets", default=None, help="Comma-separated subset of default datasets.")
    parser.add_argument("--metric", choices=["f1_macro", "accuracy", "auroc"], default="f1_macro")
    parser.add_argument("--format", choices=["markdown", "csv", "json"], default="markdown")
    parser.add_argument("--show_missing_commands", action="store_true")
    parser.add_argument("--show_warnings", action="store_true")
    parser.add_argument("--show_method_stats", action="store_true")
    parser.add_argument("--include_oracle", action="store_true", help="Include oracle upper-bound table in markdown output.")
    parser.add_argument(
        "--include_diagnostic",
        action="store_true",
        help=(
            "Include exploratory or diagnostic ablations, including tune-calibrated gates. "
            "These are excluded by default because the main protocol uses LLM only at test time."
        ),
    )
    parser.add_argument(
        "--include_legacy",
        action="store_true",
        help="Include legacy artifacts that do not declare protocol_scope=main. Excluded by default.",
    )
    args = parser.parse_args()

    ablations = ALL_ABLATIONS if args.include_diagnostic else FIXED_ABLATIONS
    contributions_spec = CONTRIBUTIONS + DIAGNOSTIC_CONTRIBUTIONS if args.include_diagnostic else CONTRIBUTIONS
    dataset_filter = parse_dataset_filter(args.datasets)
    rows = []
    for dataset, run_name in DEFAULT_RUNS.items():
        if dataset_filter is not None and dataset not in dataset_filter:
            continue
        rows.append(
            collect_dataset(
                dataset,
                args.runs_root / run_name,
                args.metric,
                args.eval_script,
                ablations=ablations,
                contributions_spec=contributions_spec,
                allow_diagnostic_protocol=args.include_diagnostic,
                allow_legacy_protocol=args.include_legacy,
                include_oracle=args.include_oracle,
            )
        )

    if args.format == "json":
        print(json.dumps(rows, ensure_ascii=False, allow_nan=True, indent=2))
        return
    if args.format == "csv":
        print_csv(
            rows,
            args.metric,
            ablations=ablations,
            contributions_spec=contributions_spec,
            include_oracle=args.include_oracle,
        )
        return

    print(f"Fixed ablations ({args.metric})")
    print_fixed_table(rows, args.metric, ablations=ablations)
    print()
    print(f"Incremental contributions ({args.metric})")
    print_contribution_table(rows, contributions_spec=contributions_spec)
    if args.show_method_stats:
        print()
        print(f"Method stats ({args.metric})")
        print_method_stats(rows, args.metric, ablations)
    if args.include_oracle:
        print()
        print(f"Oracle upper bounds ({args.metric})")
        print_oracle_table(rows, args.metric)
    if args.show_warnings:
        print_warnings(rows)
    if args.show_missing_commands:
        print_missing_commands(rows)


if __name__ == "__main__":
    main()
