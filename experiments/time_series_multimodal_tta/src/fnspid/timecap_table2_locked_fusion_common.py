from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import generate_timecap_val_llm_predictions as val_llm  # noqa: E402
import ttt_structured_only as tta  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[4]
RUNS_ROOT = REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_fnspid_structured"
AUDIT_DIR = RUNS_ROOT / "timecap_table2_protocol_audit"

DATASET_ORDER = [
    "weather_ny",
    "weather_sf",
    "weather_hs",
    "finance_sp500",
    "finance_nikkei",
    "healthcare_mortality",
    "healthcare_positive",
]

SHORT = {
    "weather_ny": "NY",
    "weather_sf": "SF",
    "weather_hs": "HS",
    "finance_sp500": "SP",
    "finance_nikkei": "NK",
    "healthcare_mortality": "MT",
    "healthcare_positive": "TP",
}

PAPER_TIMECAP = {
    "weather_ny": (0.676, 0.745),
    "weather_sf": (0.632, 0.676),
    "weather_hs": (0.614, 0.675),
    "finance_sp500": (0.398, 0.546),
    "finance_nikkei": (0.428, 0.640),
    "healthcare_mortality": (0.947, 1.000),
    "healthcare_positive": (0.962, 0.995),
}

DEFAULT_FIXED = {
    "k": 10,
    "alpha": 0.1,
    "temperature": 0.05,
    "cache_confidence_threshold": 0.67,
    "base_confidence_threshold": 1.0,
    "adaptive_power": 1.0,
    "cache_update_mode": "fixed",
    "prior_tau": 0.0,
    "llm_beta": 1.0,
    "llm_confidence_threshold": 0.67,
    "reliable_gate_cache_confidence_threshold": 0.67,
    "cache_logit_mode": "prior_log_probs",
    "cache_similarity_mode": "query_cache_gate",
    "reliable_gate_cache_mode": "probs",
    "offline_llm_fallback_source": "tda",
    "offline_llm_source": "incontext",
    "offline_llm_incontext_k": 5,
    "trend_similarity_weight": 0.5,
}


@dataclass(frozen=True)
class FusionCandidate:
    candidate_id: str
    label: str
    fusion_mode: str
    label_confidence: float
    cache_confidence_threshold: float = 0.67
    llm_confidence_threshold: float = 0.67
    reliable_gate_cache_confidence_threshold: float = 0.67
    cache_update_mode: str = "fixed"
    base_confidence_threshold: float = 1.0
    adaptive_power: float = 1.0
    fallback_source: str = "tda"
    note: str = ""

    def config(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "label": self.label,
            "k": DEFAULT_FIXED["k"],
            "alpha": DEFAULT_FIXED["alpha"],
            "temperature": DEFAULT_FIXED["temperature"],
            "confidence_threshold": self.cache_confidence_threshold,
            "base_confidence_threshold": self.base_confidence_threshold,
            "adaptive_power": self.adaptive_power,
            "cache_update_mode": self.cache_update_mode,
            "prior_tau": DEFAULT_FIXED["prior_tau"],
            "llm_beta": DEFAULT_FIXED["llm_beta"],
            "llm_confidence_threshold": self.llm_confidence_threshold,
            "reliable_gate_cache_confidence_threshold": self.reliable_gate_cache_confidence_threshold,
            "offline_llm_fusion_mode": self.fusion_mode,
            "offline_llm_label_confidence": self.label_confidence,
            "offline_llm_fallback_source": self.fallback_source,
            "cache_logit_mode": DEFAULT_FIXED["cache_logit_mode"],
            "cache_similarity_mode": DEFAULT_FIXED["cache_similarity_mode"],
            "reliable_gate_cache_mode": DEFAULT_FIXED["reliable_gate_cache_mode"],
            "trend_similarity_weight": DEFAULT_FIXED["trend_similarity_weight"],
        }


CORE_CANDIDATES = [
    FusionCandidate(
        candidate_id="no_agreement_hard",
        label="no agreement, hard label",
        fusion_mode="confidence_gate",
        label_confidence=1.0,
        note="Confidence gating only; rejected LLM labels keep the TDA distribution.",
    ),
    FusionCandidate(
        candidate_id="agreement_hard",
        label="agreement gate, hard label",
        fusion_mode="tda_or_cache_agreement_gate",
        label_confidence=1.0,
        note="Accepts LLM when it agrees with TDA or support cache.",
    ),
    FusionCandidate(
        candidate_id="agreement_soft",
        label="agreement gate, soft label",
        fusion_mode="tda_or_cache_agreement_gate",
        label_confidence=0.85,
        note="Agreement gate with smoothed LLM labels.",
    ),
    FusionCandidate(
        candidate_id="minority_boost_no_cache_conf",
        label="minority boost, no cache conf",
        fusion_mode="minority_boost_agreement_gate",
        label_confidence=0.85,
        reliable_gate_cache_confidence_threshold=0.0,
        note="Minority-boost gate with support-cache confidence threshold disabled.",
    ),
    FusionCandidate(
        candidate_id="minority_boost",
        label="minority boost",
        fusion_mode="minority_boost_agreement_gate",
        label_confidence=0.85,
        note="Existing fixed minority-boost agreement gate.",
    ),
    FusionCandidate(
        candidate_id="reliability_weighted",
        label="reliability weighted",
        fusion_mode="reliability_weighted_mixture",
        label_confidence=0.85,
        note="Continuous reliability mixture using LLM confidence plus TDA/cache support.",
    ),
]

EXTENDED_CANDIDATES = [
    FusionCandidate(
        candidate_id="uncertainty_adaptive_mixture",
        label="uncertainty adaptive mixture",
        fusion_mode="adaptive_mixture",
        label_confidence=0.85,
        note="Weights LLM labels by confidence and current TDA uncertainty.",
    ),
    FusionCandidate(
        candidate_id="consensus_uncertain_mixture",
        label="consensus uncertain mixture",
        fusion_mode="consensus_uncertain_mixture",
        label_confidence=0.85,
        note="Accepts LLM on TDA agreement or low-confidence TDA samples.",
    ),
    FusionCandidate(
        candidate_id="support_routed_reliability",
        label="support-routed reliability",
        fusion_mode="support_routed_reliability_mixture",
        label_confidence=0.85,
        note="Routes LLM support through TDA/cache support or uncertainty.",
    ),
]


def candidate_space(include_extended: bool = False) -> list[FusionCandidate]:
    return CORE_CANDIDATES + (EXTENDED_CANDIDATES if include_extended else [])


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def stable_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return float(sum(present) / len(present))


def fmt(value: Any) -> str:
    parsed = as_float(value)
    return "-" if parsed is None else f"{parsed:.3f}"


def markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(field, "")) for field in fields) + " |")
    return "\n".join(lines) + "\n"


def table2_row(label: str, per_dataset: dict[str, dict[str, Any]], metric_prefix: str = "") -> dict[str, str]:
    row: dict[str, str] = {"Method": label}
    f1_values: list[float | None] = []
    auroc_values: list[float | None] = []
    for dataset in DATASET_ORDER:
        item = per_dataset.get(dataset, {})
        f1 = as_float(item.get(f"{metric_prefix}f1_macro") if metric_prefix else item.get("f1_macro"))
        auroc = as_float(item.get(f"{metric_prefix}auroc") if metric_prefix else item.get("auroc"))
        row[SHORT[dataset]] = f"{fmt(f1)} / {fmt(auroc)}"
        f1_values.append(f1)
        auroc_values.append(auroc)
    row["Avg."] = f"{fmt(mean(f1_values))} / {fmt(mean(auroc_values))}"
    return row


def candidate_space_payload(candidates: list[FusionCandidate]) -> dict[str, Any]:
    payload = {
        "default_fixed_tda": DEFAULT_FIXED,
        "candidates": [asdict(candidate) for candidate in candidates],
        "disallowed_main_protocol_terms": [
            "js_drift_cap",
            "stream_js_guard",
            "target_topk",
            "full_test_batch_quantile",
            "source_test_labels",
        ],
    }
    payload["candidate_space_sha256"] = stable_hash(payload)
    return payload


def build_loader_args(
    dataset: str,
    run_dir: Path | None,
    timecap_data_root: str,
    batch_size: int,
    num_workers: int,
    cache_splits: str = "train",
    max_batches: int | None = None,
) -> argparse.Namespace:
    args = argparse.Namespace(
        dataset=dataset,
        run_dir=str(run_dir) if run_dir else None,
        checkpoint=None,
        timecap_data_root=timecap_data_root,
        summary_text_embedding_path=str(tta.DEFAULT_SUMMARY_EMBEDDINGS),
        event_context_adapter_path=str(tta.DEFAULT_EVIDENCE_CONTEXT_FEATURE_PATH),
        cache_splits=cache_splits,
        split="val",
        output_root=str(RUNS_ROOT / "timecap_table2_val_llm_qwen_summary_v1"),
        output=None,
        prompt_mode="price_plus_summary",
        prompt_style="generic",
        prompt_strategy="nearest",
        summary_chars=1200,
        example_k=5,
        retrieval_pool_k=20,
        prompt_temperature=0.1,
        cache_similarity_mode=DEFAULT_FIXED["cache_similarity_mode"],
        trend_similarity_weight=DEFAULT_FIXED["trend_similarity_weight"],
        cache_max_batches=max_batches,
        limit=None,
        batch_size=batch_size,
        num_workers=num_workers,
        device="cuda",
        seed=2026,
        base_url=None,
        api_key=None,
        api_key_env="OPENAI_API_KEY",
        model=None,
        temperature=0.0,
        max_tokens=24,
        top_p=1.0,
        timeout=60.0,
        retries=3,
        retry_backoff=2.0,
        thinking_type="disabled",
        dry_run=True,
    )
    args = val_llm.prepare_namespace(args)
    args.max_batches = max_batches
    args.tune_max_batches = max_batches
    args.eval_max_batches = max_batches
    return args


def build_model_bundle(
    dataset: str,
    run_dir: Path | None,
    timecap_data_root: str,
    batch_size: int,
    num_workers: int,
    cache_splits: str = "train",
    max_batches: int | None = None,
) -> dict[str, Any]:
    args = build_loader_args(
        dataset,
        run_dir,
        timecap_data_root,
        batch_size=batch_size,
        num_workers=num_workers,
        cache_splits=cache_splits,
        max_batches=max_batches,
    )
    tta.set_seed(args.seed)
    actual_run_dir, summary, records, datasets, loaders, model, device, class_names, checkpoint_path = (
        val_llm.build_model_and_data(args)
    )
    cache_split_names = tta.parse_splits(cache_splits, datasets)
    cache = tta.collect_cache(model, loaders, cache_split_names, device, args)
    outputs = {
        split: tta.collect_outputs(model, loaders[split], device, max_batches)
        for split in ("val", "test")
        if split in loaders
    }
    return {
        "args": args,
        "run_dir": actual_run_dir,
        "summary": summary,
        "records": records,
        "datasets": datasets,
        "loaders": loaders,
        "model": model,
        "device": device,
        "class_names": class_names,
        "checkpoint_path": checkpoint_path,
        "cache_splits": cache_split_names,
        "cache": cache,
        "outputs": outputs,
    }


def load_val_llm_rows(path: Path, dataset: str) -> list[dict[str, Any]]:
    if "test" in path.name.lower():
        raise ValueError(f"Validation tuner refuses a path that looks like test predictions: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Missing validation LLM trace for {dataset}: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("dataset") not in (None, dataset):
                raise ValueError(f"{path} contains dataset={row.get('dataset')!r}, expected {dataset!r}")
            rows.append(row)
    return rows


def llm_rows_to_tensors(
    rows: list[dict[str, Any]],
    outputs: dict[str, Any],
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
    by_id = {str(row.get("sample_id", "")): row for row in rows}
    probs = torch.zeros((len(outputs["sample_ids"]), num_classes), dtype=torch.float32)
    source_probs = torch.zeros((len(outputs["sample_ids"]), 1, num_classes), dtype=torch.float32)
    source_available = torch.zeros((len(outputs["sample_ids"]), 1), dtype=torch.bool)
    source_confidence = torch.zeros((len(outputs["sample_ids"]), 1), dtype=torch.float32)
    joined: list[dict[str, Any]] = []
    for idx, sample_id in enumerate(outputs["sample_ids"]):
        row = by_id.get(str(sample_id), {})
        pred = row.get("llm_pred")
        if pred is not None:
            pred_int = int(pred)
            if pred_int < 0 or pred_int >= num_classes:
                raise ValueError(f"Invalid llm_pred={pred_int} for sample_id={sample_id}")
            probs[idx, pred_int] = 1.0
            source_probs[idx, 0, pred_int] = 1.0
            source_available[idx, 0] = True
            source_confidence[idx, 0] = 1.0
        joined.append(
            {
                "sample_id": str(sample_id),
                "llm_pred": int(pred) if pred is not None else None,
                "has_row": str(sample_id) in by_id,
            }
        )
    confidence = torch.max(probs, dim=-1).values
    return probs, confidence, source_probs, source_available, source_confidence, joined


def smooth_bundle_for_candidate(
    llm_probs: torch.Tensor,
    llm_confidence: torch.Tensor,
    source_probs: torch.Tensor,
    source_available: torch.Tensor,
    source_confidence: torch.Tensor,
    candidate: FusionCandidate,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    smoothed_probs, smoothed_confidence = tta.smooth_offline_llm_bundle(
        llm_probs,
        llm_confidence,
        candidate.label_confidence,
    )
    smoothed_source_probs = source_probs
    smoothed_source_confidence = source_confidence
    if candidate.label_confidence < 1.0:
        smoothed_source_probs = tta.smooth_offline_llm_probs(source_probs, candidate.label_confidence)
        smoothed_source_confidence = torch.where(
            source_available,
            torch.max(smoothed_source_probs, dim=-1).values,
            torch.zeros_like(source_confidence),
        )
    return smoothed_probs, smoothed_confidence, smoothed_source_probs, smoothed_source_confidence


def evaluate_candidate(
    outputs: dict[str, Any],
    cache: dict[str, Any],
    raw_llm_probs: torch.Tensor,
    raw_llm_confidence: torch.Tensor,
    raw_source_probs: torch.Tensor,
    raw_source_available: torch.Tensor,
    raw_source_confidence: torch.Tensor,
    candidate: FusionCandidate,
    selection_metric: str = "f1_macro",
) -> dict[str, Any]:
    llm_probs, llm_confidence, source_probs, source_confidence = smooth_bundle_for_candidate(
        raw_llm_probs,
        raw_llm_confidence,
        raw_source_probs,
        raw_source_available,
        raw_source_confidence,
        candidate,
    )
    rows, best = tta.evaluate_offline_llm_tda_grid(
        outputs,
        cache,
        llm_probs,
        llm_confidence,
        [DEFAULT_FIXED["k"]],
        [DEFAULT_FIXED["alpha"]],
        [DEFAULT_FIXED["temperature"]],
        [candidate.cache_confidence_threshold],
        [candidate.base_confidence_threshold],
        [candidate.adaptive_power],
        candidate.cache_update_mode,
        [DEFAULT_FIXED["prior_tau"]],
        [DEFAULT_FIXED["llm_beta"]],
        [],
        [candidate.llm_confidence_threshold],
        [candidate.reliable_gate_cache_confidence_threshold],
        candidate.fusion_mode,
        DEFAULT_FIXED["cache_logit_mode"],
        DEFAULT_FIXED["cache_similarity_mode"],
        DEFAULT_FIXED["trend_similarity_weight"],
        selection_metric,
        source_names=["incontext"],
        source_probs=source_probs,
        source_available=raw_source_available,
        source_confidence=source_confidence,
        source_beta_vectors=[],
        reliable_gate_cache_mode=DEFAULT_FIXED["reliable_gate_cache_mode"],
        offline_llm_fallback_source=candidate.fallback_source,
    )
    if len(rows) != 1:
        raise RuntimeError(f"Expected a fixed candidate to produce one row, got {len(rows)}")
    row = dict(best)
    row["candidate_id"] = candidate.candidate_id
    row["candidate_label"] = candidate.label
    row["candidate_note"] = candidate.note
    row["offline_llm_label_confidence"] = candidate.label_confidence
    return row


def evaluate_base_and_tda(
    outputs: dict[str, Any],
    cache: dict[str, Any],
    candidate: FusionCandidate | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    candidate = candidate or CORE_CANDIDATES[0]
    base = tta.evaluate_fixed(
        outputs,
        cache,
        {"k": 0, "alpha": 0.0, "temperature": 0.0, "prior_tau": 0.0},
        DEFAULT_FIXED["cache_logit_mode"],
        DEFAULT_FIXED["cache_similarity_mode"],
        DEFAULT_FIXED["trend_similarity_weight"],
        candidate.cache_update_mode,
    )
    tda_row = tta.evaluate_fixed(
        outputs,
        cache,
        {
            "k": DEFAULT_FIXED["k"],
            "alpha": DEFAULT_FIXED["alpha"],
            "temperature": DEFAULT_FIXED["temperature"],
            "confidence_threshold": candidate.cache_confidence_threshold,
            "base_confidence_threshold": candidate.base_confidence_threshold,
            "adaptive_power": candidate.adaptive_power,
            "cache_update_mode": candidate.cache_update_mode,
            "prior_tau": DEFAULT_FIXED["prior_tau"],
        },
        DEFAULT_FIXED["cache_logit_mode"],
        DEFAULT_FIXED["cache_similarity_mode"],
        DEFAULT_FIXED["trend_similarity_weight"],
        candidate.cache_update_mode,
    )
    return base, tda_row


def released_test_llm_tensors(
    outputs: dict[str, Any],
    timecap_data_root: str,
    num_classes: int,
    source: str = "incontext",
    incontext_k: int = 5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, Any]], dict[str, dict[str, int]]]:
    banks = tta.load_offline_llm_prediction_banks(timecap_data_root, source=source, incontext_k=incontext_k)
    source_names, source_probs, source_available, source_confidence, _source_rows = tta.offline_llm_source_probs(
        outputs,
        banks,
        num_classes=num_classes,
    )
    if source_names != ["incontext"]:
        raise ValueError(f"Expected a single incontext source, got {source_names}")
    llm_probs, _coverage, llm_confidence, rows = tta.offline_llm_vote_probs(
        outputs,
        banks,
        num_classes=num_classes,
    )
    return llm_probs, llm_confidence, source_probs, source_available, source_confidence, rows, banks
