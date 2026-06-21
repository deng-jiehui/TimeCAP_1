from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from .common import REPO_ROOT, compact_text, write_json, write_jsonl
    from .run_incontext import chat_completion_text, parse_label_text
    from .run_timecap_incontext import (
        render_timecap_finance_price_context,
        system_prompt as build_timecap_system_prompt,
        user_prompt as build_timecap_user_prompt,
    )
    from .train_structured_only import (
        FNSPIDStructuredModel,
        TIMECAP_DATASETS,
        TIMECAP_FINANCE_DATASETS,
        TIMECAP_FINANCE_FEATURES,
        TIMECAP_FINANCE_LABEL_NAMES,
        TIMECAP_HEALTHCARE_LABEL_NAMES,
        TIMECAP_WEATHER_LABEL_NAMES,
        build_datasets,
        classification_metrics,
        collate_to_device,
        load_summary_text_embedding_bank,
        load_timecap_finance_records,
        load_timecap_records,
        parse_price_features,
        set_seed,
        timecap_dataset_metadata,
    )
    from ..llm_evidence_client import load_env_files
except ImportError:
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import REPO_ROOT, compact_text, write_json, write_jsonl
    from llm_evidence_client import load_env_files
    from run_incontext import chat_completion_text, parse_label_text
    from run_timecap_incontext import (
        render_timecap_finance_price_context,
        system_prompt as build_timecap_system_prompt,
        user_prompt as build_timecap_user_prompt,
    )
    from train_structured_only import (
        FNSPIDStructuredModel,
        TIMECAP_DATASETS,
        TIMECAP_FINANCE_DATASETS,
        TIMECAP_FINANCE_FEATURES,
        TIMECAP_FINANCE_LABEL_NAMES,
        TIMECAP_HEALTHCARE_LABEL_NAMES,
        TIMECAP_WEATHER_LABEL_NAMES,
        build_datasets,
        classification_metrics,
        collate_to_device,
        load_summary_text_embedding_bank,
        load_timecap_finance_records,
        load_timecap_records,
        parse_price_features,
        set_seed,
        timecap_dataset_metadata,
    )


DEFAULT_SUMMARY_EMBEDDINGS = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "timecap"
    / "finance_qwen3_summary_embeddings.npz"
)

DEFAULT_FINANCE_EVENT_CONTEXT_PATH = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "timecap"
    / "finance_controlled_event_tokens.npz"
)
DEFAULT_EVIDENCE_CONTEXT_FEATURE_PATH = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "timecap"
    / "evidence_context_features.npz"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate test-time adaptation on the pruned multimodal model.")
    parser.add_argument(
        "--method",
        choices=["tda", "tpt", "tda_llm", "tda_llm_offline", "tda_event"],
        default="tda",
        help="tda: historical cache adaptation; tpt: entropy-minimization gate prompt tuning; tda_llm: TDA plus online LLM in-context reasoning fusion; tda_llm_offline: fuse with precomputed TimeCAP LLM predictions from dataset files; tda_event: fuse TDA with deterministic finance event-context evidence.",
    )
    parser.add_argument("--run_dir", required=True, help="Training run directory containing summary.json and best_model.pth.")
    parser.add_argument("--checkpoint", default=None, help="Override checkpoint path. Defaults to <run_dir>/best_model.pth.")
    parser.add_argument("--timecap_dataset", choices=TIMECAP_DATASETS, default=None)
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--summary_text_embedding_path", default=str(DEFAULT_SUMMARY_EMBEDDINGS))
    parser.add_argument("--cache_splits", default="train", help="Comma-separated splits used as the retrieval cache.")
    parser.add_argument(
        "--eval_cache_splits",
        default=None,
        help="Optional cache splits for final eval after tuning. Defaults to --cache_splits.",
    )
    parser.add_argument("--tune_split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--eval_split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--k_values", default="1,3,5,10,20,50")
    parser.add_argument("--alpha_values", default="0,0.25,0.5,1,2,4")
    parser.add_argument("--temperature_values", default="0.05,0.1,0.2,0.5,1.0")
    parser.add_argument(
        "--confidence_threshold_values",
        default="0.0",
        help="Comma-separated cache confidence thresholds. Cache logits are masked out below threshold.",
    )
    parser.add_argument(
        "--cache_update_mode",
        choices=["fixed", "adaptive"],
        default="fixed",
        help="fixed: add cache logits with scalar alpha; adaptive: sample-wise alpha from model uncertainty and cache confidence.",
    )
    parser.add_argument(
        "--base_confidence_threshold_values",
        default="1.0",
        help="Adaptive TDA only: base-model confidence where cache influence decays to zero.",
    )
    parser.add_argument(
        "--adaptive_power_values",
        default="1.0",
        help="Adaptive TDA only: exponent for sample-wise cache gate sharpness.",
    )
    parser.add_argument(
        "--prior_tau_values",
        default="0.0",
        help="Comma-separated train-prior logit calibration strengths. Applies logits - tau * log(train_prior).",
    )
    parser.add_argument(
        "--cache_similarity_mode",
        choices=["fused", "trend_fused", "query_gate", "query_cache_gate"],
        default="fused",
        help="Retrieval similarity: fused embedding, trend-aware fused embedding, query-gate weighted modality segments, or query/cache-gate weighted segments.",
    )
    parser.add_argument("--trend_similarity_weight", type=float, default=0.5)
    parser.add_argument(
        "--cache_logit_mode",
        choices=["log_probs", "probs", "prior_log_probs", "prior_probs"],
        default="probs",
        help="How nearest-neighbor label evidence is converted before adding it to model logits.",
    )
    parser.add_argument("--selection_metric", choices=["f1_macro", "accuracy", "auroc"], default="f1_macro")
    parser.add_argument(
        "--selection_min_delta",
        type=float,
        default=0.0,
        help="Require the best non-base TDA row to improve over the best base row by this amount on the selection metric; otherwise keep alpha=0.",
    )
    parser.add_argument("--tpt_steps_values", default="1", help="Comma-separated TPT optimization step counts.")
    parser.add_argument("--tpt_lr_values", default="0.001", help="Comma-separated TPT adapter learning rates.")
    parser.add_argument(
        "--tpt_confident_fraction_values",
        default="0.5",
        help="Comma-separated fractions of low-entropy augmented views used for entropy minimization.",
    )
    parser.add_argument("--tpt_num_views_values", default="2", help="Comma-separated numbers of TPT augmented views.")
    parser.add_argument(
        "--tpt_adapter",
        choices=["gate", "logit", "gate_logit", "prompt", "prompt_logit", "prompt_gate_logit"],
        default="prompt",
        help="Small test-time adapter optimized by entropy minimization.",
    )
    parser.add_argument("--tpt_noise_std", type=float, default=0.01)
    parser.add_argument("--tpt_scale_std", type=float, default=0.02)
    parser.add_argument("--tpt_mask_ratio", type=float, default=0.0)
    parser.add_argument("--tpt_reg_lambda", type=float, default=0.001)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--cache_max_batches", type=int, default=None)
    parser.add_argument("--tune_max_batches", type=int, default=None)
    parser.add_argument("--eval_max_batches", type=int, default=None)
    parser.add_argument("--llm_prompt_mode", choices=["price", "summary", "price_plus_summary"], default="price_plus_summary")
    parser.add_argument(
        "--llm_prompt_style",
        choices=["generic", "timecap_finance"],
        default="generic",
        help="Prompt renderer for online TDA+LLM. generic supports finance/weather/healthcare; timecap_finance preserves the older finance wording.",
    )
    parser.add_argument(
        "--llm_prompt_strategy",
        choices=["nearest", "class_balanced", "tda_prior", "class_balanced_tda_prior"],
        default="nearest",
        help="How TDA modifies the in-context prompt: nearest examples only, class-balanced examples, TDA prior text, or both.",
    )
    parser.add_argument("--llm_summary_chars", type=int, default=1200)
    parser.add_argument("--llm_example_k", type=int, default=4)
    parser.add_argument("--llm_retrieval_pool_k", type=int, default=20)
    parser.add_argument("--llm_prompt_temperature", type=float, default=0.1)
    parser.add_argument("--llm_beta_values", default="1.0")
    parser.add_argument(
        "--offline_llm_source",
        choices=["incontext", "text", "time", "all"],
        default="incontext",
        help="Which precomputed TimeCAP LLM prediction files to fuse: incontext, text-only, or time-only.",
    )
    parser.add_argument(
        "--offline_llm_protocol",
        choices=["test_time", "tune_calibrated_diagnostic"],
        default="test_time",
        help=(
            "Protocol for LLM/in-context fusion. test_time is the main protocol and reads/applies "
            "in-context predictions on the test split only. tune_calibrated_diagnostic preserves "
            "the older tune/eval LLM grid for diagnostics and must not be reported as the main result."
        ),
    )
    parser.add_argument(
        "--offline_llm_fusion_mode",
        choices=[
            "onehot",
            "vote_probs",
            "agreement_only",
            "disagreement_only",
            "confidence_gate",
            "prob_mixture",
            "adaptive_mixture",
            "consensus_uncertain_mixture",
            "cache_agreement_gate",
            "tda_or_cache_agreement_gate",
            "minority_boost_agreement_gate",
            "reliability_weighted_mixture",
            "support_routed_reliability_mixture",
            "meta_reliability_gate",
        ],
        default="onehot",
        help="How existing offline LLM predictions are converted/fused before adding to logits.",
    )
    parser.add_argument(
        "--offline_llm_class_beta_values",
        default=None,
        help="Optional semicolon-separated class beta vectors, e.g. '0,0,0;0.5,0.25,1.0'. Overrides scalar --llm_beta_values for offline fusion.",
    )
    parser.add_argument(
        "--offline_llm_source_beta_values",
        default=None,
        help="Optional semicolon-separated source beta vectors for source=all, e.g. '1,0,0;1,0.5,0.25' in [incontext,text,time] order.",
    )
    parser.add_argument("--offline_llm_confidence_threshold_values", default="0.67")
    parser.add_argument(
        "--reliable_gate_cache_confidence_threshold_values",
        default=None,
        help=(
            "Comma-separated support-cache confidence thresholds used by agreement/minority/reliability gates. "
            "Defaults to --offline_llm_confidence_threshold_values for backward-compatible coupling."
        ),
    )
    parser.add_argument(
        "--offline_llm_label_confidence",
        type=float,
        default=1.0,
        help=(
            "Smooth offline LLM one-hot predictions to this top-label confidence. "
            "Use values below 1.0 to avoid overconfident probability fusion."
        ),
    )
    parser.add_argument("--meta_gate_steps", type=int, default=300)
    parser.add_argument("--meta_gate_lr", type=float, default=0.05)
    parser.add_argument("--meta_gate_l2", type=float, default=0.01)
    parser.add_argument("--meta_gate_init_bias", type=float, default=-2.0)
    parser.add_argument("--meta_gate_min_train_available", type=int, default=20)
    parser.add_argument(
        "--reliable_gate_cache_mode",
        choices=["probs", "prior_log_probs"],
        default="probs",
        help=(
            "Cache evidence used by cache_agreement_gate/tda_or_cache_agreement_gate. "
            "prior_log_probs reduces majority-class cache support bias."
        ),
    )
    parser.add_argument(
        "--offline_llm_fallback_source",
        choices=["base", "tda"],
        default="base",
        help=(
            "Fallback distribution used by agreement-style probability fusion when the LLM gate is weak: "
            "raw base logits or TDA-updated logits."
        ),
    )
    parser.add_argument(
        "--event_context_adapter_path",
        default=str(DEFAULT_FINANCE_EVENT_CONTEXT_PATH),
        help="Controlled finance event-context token .npz used by --method tda_event.",
    )
    parser.add_argument(
        "--evidence_context_feature_path",
        default=str(DEFAULT_EVIDENCE_CONTEXT_FEATURE_PATH),
        help="Unified deterministic evidence-context .npz used by the v2 test-time in-context protocol.",
    )
    parser.add_argument("--evidence_context_c_values", default="0.01,0.03,0.1,0.3,1.0")
    parser.add_argument("--evidence_context_gate_values", default="0,0.1,0.2,0.3,0.4,0.5")
    parser.add_argument(
        "--disable_evidence_context_adapter",
        action="store_true",
        default=False,
        help="Disable post-hoc evidence-context expert for an explicit ablation.",
    )
    parser.add_argument("--event_context_beta_values", default="0.0,0.25,0.5,0.75,1.0")
    parser.add_argument("--event_context_confidence_threshold_values", default="0.0,0.45,0.55,0.65")
    parser.add_argument(
        "--event_context_fusion_mode",
        choices=[
            "confidence_gate",
            "prob_mixture",
            "adaptive_mixture",
            "cache_agreement_gate",
            "tda_or_cache_agreement_gate",
            "minority_boost_agreement_gate",
            "reliability_weighted_mixture",
            "support_routed_reliability_mixture",
        ],
        default="support_routed_reliability_mixture",
        help="How deterministic event-context evidence is fused with TDA logits.",
    )
    parser.add_argument(
        "--event_context_fallback_source",
        choices=["base", "tda"],
        default="tda",
        help="Fallback distribution for event-context probability fusion.",
    )
    parser.add_argument(
        "--offline_llm_incontext_k",
        type=int,
        default=5,
        help="Neighbor count tag used in gpt_predict_in-context filenames, e.g. k5_*.txt.",
    )
    parser.add_argument("--llm_base_url", default=None)
    parser.add_argument("--llm_api_key", default=None)
    parser.add_argument("--llm_api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--llm_model", default=None)
    parser.add_argument("--llm_temperature", type=float, default=0.0)
    parser.add_argument("--llm_max_tokens", type=int, default=24)
    parser.add_argument("--llm_top_p", type=float, default=1.0)
    parser.add_argument("--llm_timeout", type=float, default=60.0)
    parser.add_argument("--llm_retries", type=int, default=3)
    parser.add_argument("--llm_retry_backoff", type=float, default=2.0)
    parser.add_argument("--llm_thinking_type", choices=["enabled", "disabled"], default="disabled")
    parser.add_argument("--llm_dry_run", action="store_true", default=False)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def parse_ints(value: str) -> list[int]:
    items = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not items:
        raise ValueError("Expected at least one integer value.")
    return items


def parse_floats(value: str) -> list[float]:
    items = [float(part.strip()) for part in value.split(",") if part.strip()]
    if not items:
        raise ValueError("Expected at least one float value.")
    return items


def parse_class_beta_vectors(value: str | None, num_classes: int) -> list[list[float]]:
    if not value:
        return []
    vectors = []
    for chunk in value.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [float(part.strip()) for part in chunk.split(",") if part.strip()]
        if len(parts) != num_classes:
            raise ValueError(f"Expected {num_classes} class beta values, got {parts}")
        vectors.append(parts)
    return vectors


def parse_source_beta_vectors(value: str | None, num_sources: int) -> list[list[float]]:
    if not value:
        return []
    vectors = []
    for chunk in value.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [float(part.strip()) for part in chunk.split(",") if part.strip()]
        if len(parts) != num_sources:
            raise ValueError(f"Expected {num_sources} source beta values, got {parts}")
        vectors.append(parts)
    return vectors


def load_timecap_summary_text_bank(
    data_root: str | Path,
    datasets: tuple[str, ...] | list[str],
    max_chars: int,
) -> dict[str, str]:
    bank: dict[str, str] = {}
    root = Path(data_root)
    for dataset in datasets:
        if dataset.startswith("finance_"):
            summary_dir = root / "finance" / "gpt_summary"
            if not summary_dir.exists():
                continue
            for path in sorted(summary_dir.glob("*.txt"), key=lambda item: item.stem):
                text = compact_text(path.read_text(encoding="utf-8", errors="ignore"), max_chars=max_chars)
                bank[f"{dataset}_{path.stem}"] = text
        elif dataset.startswith("weather_"):
            city = dataset.split("_", 1)[1]
            summary_dir = root / "weather" / "gpt_summary"
            if not summary_dir.exists():
                continue
            for path in sorted(summary_dir.glob(f"{city}_*.txt"), key=lambda item: item.stem):
                parts = path.stem.split("_", 1)
                if len(parts) != 2:
                    continue
                text = compact_text(path.read_text(encoding="utf-8", errors="ignore"), max_chars=max_chars)
                bank[f"{dataset}_{parts[1]}"] = text
        elif dataset.startswith("healthcare_"):
            indicator = dataset.split("_", 1)[1]
            summary_dir = root / "healthcare" / "gpt_summary"
            if not summary_dir.exists():
                continue
            for path in sorted(summary_dir.glob(f"*_{indicator}.txt"), key=lambda item: item.stem):
                raw_id = path.stem[: -(len(indicator) + 1)]
                if not raw_id:
                    continue
                text = compact_text(path.read_text(encoding="utf-8", errors="ignore"), max_chars=max_chars)
                bank[f"{dataset}_{raw_id}"] = text
    return bank


def build_llm_prompt_text(sample: dict, summary_text: str, prompt_mode: str, summary_chars: int) -> str:
    if sample.get("timecap_dataset", "").startswith("finance_"):
        return build_finance_llm_prompt_text(sample, summary_text, prompt_mode, summary_chars)
    return build_generic_llm_prompt_text(sample, summary_text, prompt_mode, summary_chars)


def build_finance_llm_prompt_text(sample: dict, summary_text: str, prompt_mode: str, summary_chars: int) -> str:
    parts = [
        f"Ticker: {sample['ticker']}",
        f"Prediction date: {sample['prediction_date']}",
    ]
    if prompt_mode in {"price", "price_plus_summary"}:
        parts.append("Price context:")
        parts.append(render_timecap_finance_price_context(sample))
    if prompt_mode in {"summary", "price_plus_summary"}:
        parts.append("GPT market summary:")
        summary = compact_text(summary_text or "", max_chars=summary_chars)
        parts.append(summary if summary else "No GPT summary")
    return "\n".join(parts)


def render_generic_time_series_context(sample: dict, max_rows: int = 32) -> str:
    rows = sample.get("x_price", [])
    if not rows:
        return "No structured time-series rows are available."
    lines = [
        f"Dataset: {sample.get('timecap_dataset', sample.get('source', 'unknown'))}",
        f"Target: {sample.get('ticker', '')}",
        f"Prediction date: {sample.get('prediction_date', '')}",
        f"History window: {sample.get('history_window_start', '')} to {sample.get('history_window_end', '')}",
        "Observed rows:",
    ]
    keep_rows = rows[-max_rows:]
    for row in keep_rows:
        values = []
        for key, value in row.items():
            if key == "date":
                continue
            try:
                values.append(f"{key}={float(value):.6g}")
            except (TypeError, ValueError):
                values.append(f"{key}={value}")
        lines.append(f"{row.get('date', '')}: " + ", ".join(values))
    return "\n".join(lines)


def build_generic_llm_prompt_text(sample: dict, summary_text: str, prompt_mode: str, summary_chars: int) -> str:
    parts = [
        f"Dataset: {sample.get('timecap_dataset', sample.get('source', 'unknown'))}",
        f"Target: {sample.get('ticker', '')}",
        f"Prediction date: {sample.get('prediction_date', '')}",
    ]
    if prompt_mode in {"price", "price_plus_summary"}:
        parts.append("Time-series context:")
        parts.append(render_generic_time_series_context(sample))
    if prompt_mode in {"summary", "price_plus_summary"}:
        parts.append("GPT summary:")
        summary = compact_text(summary_text or "", max_chars=summary_chars)
        parts.append(summary if summary else "No GPT summary")
    return "\n".join(parts)


def build_llm_system_prompt(
    class_names: tuple[str, ...] | list[str],
    dataset_name: str = "",
    prompt_style: str = "generic",
) -> str:
    if prompt_style == "timecap_finance":
        return (
            build_timecap_system_prompt(class_names)
            + " Think step by step internally from the retrieved examples and the current market context before choosing the label."
        )
    labels = ", ".join(class_names)
    return (
        "You are a cautious time-series event forecaster. "
        f"The dataset is {dataset_name or 'a TimeCAP dataset'}. "
        "Use retrieved historical examples and the current sample context as calibration evidence. "
        "Reason internally, but respond with exactly one label and no extra text. "
        f"Allowed labels: {labels}."
    )


OFFLINE_LLM_SOURCE_DIRS = {
    "incontext": "gpt_predict_in-context",
    "text": "gpt_predict_text",
    "time": "gpt_predict_time",
}


def parse_offline_llm_label(text: str, dataset: str) -> int | None:
    if dataset.startswith("finance_"):
        legacy = parse_label_text(text)
        if legacy is not None:
            return int(legacy)
        class_names = TIMECAP_FINANCE_LABEL_NAMES
    elif dataset.startswith("weather_"):
        class_names = TIMECAP_WEATHER_LABEL_NAMES
    elif dataset.startswith("healthcare_"):
        class_names = TIMECAP_HEALTHCARE_LABEL_NAMES
    else:
        return None

    first_line = (text or "").strip().splitlines()[0].strip().lower() if (text or "").strip() else ""
    first_line = re.sub(r"^[\"'`*\s]+|[\"'`*\s.。,:：;；]+$", "", first_line)
    for label_id, label in sorted(enumerate(class_names), key=lambda item: len(item[1]), reverse=True):
        if first_line == label or first_line.startswith(label + " ") or first_line.startswith(label + "\t"):
            return int(label_id)
    return None


def iter_offline_llm_prediction_paths(
    data_root: str | Path,
    source: str,
    incontext_k: int,
):
    if source not in OFFLINE_LLM_SOURCE_DIRS:
        raise ValueError(f"Unsupported offline LLM source: {source}")
    root = Path(data_root)
    source_dirname = OFFLINE_LLM_SOURCE_DIRS[source]
    for domain in ("finance", "weather", "healthcare"):
        source_dir = root / domain / source_dirname
        if not source_dir.exists():
            continue
        if source == "incontext":
            if domain == "weather":
                pattern = f"*_k{int(incontext_k)}_*_ref*.txt"
            else:
                pattern = f"k{int(incontext_k)}_*_ref*.txt"
        else:
            pattern = "*.txt"
        for path in sorted(source_dir.glob(pattern)):
            yield domain, path


def sample_id_from_offline_prediction_path(
    domain: str,
    source: str,
    path: Path,
    incontext_k: int,
) -> str | None:
    stem = path.stem
    if domain == "weather":
        if source == "incontext":
            match = re.fullmatch(rf"([a-z]+)_k{int(incontext_k)}_(\d+)_ref(?:_int)?", stem)
        else:
            match = re.fullmatch(r"([a-z]+)_(\d+)", stem)
        if not match:
            return None
        city, raw_id = match.group(1), match.group(2)
        return f"weather_{city}_{raw_id}"

    if domain in {"finance", "healthcare"}:
        if source == "incontext":
            match = re.fullmatch(rf"k{int(incontext_k)}_(\d+)_([A-Za-z0-9]+)_ref(?:_int)?", stem)
        else:
            match = re.fullmatch(r"(\d+)_([A-Za-z0-9]+)", stem)
        if not match:
            return None
        raw_id, indicator = match.group(1), match.group(2).lower()
        return f"{domain}_{indicator}_{raw_id}"
    return None


def load_offline_llm_prediction_bank(
    data_root: str | Path,
    source: str,
    incontext_k: int,
) -> dict[str, int]:
    bank: dict[str, int] = {}
    for domain, path in iter_offline_llm_prediction_paths(data_root, source, incontext_k):
        sample_id = sample_id_from_offline_prediction_path(domain, source, path, incontext_k)
        if sample_id is None:
            continue
        dataset = "_".join(sample_id.split("_")[:2])
        text = (path.read_text(encoding="utf-8", errors="ignore") or "").strip()
        label_id = parse_offline_llm_label(text, dataset)
        if label_id is None:
            continue
        bank[sample_id] = int(label_id)
    return bank


def load_offline_llm_prediction_banks(
    data_root: str | Path,
    source: str,
    incontext_k: int,
) -> dict[str, dict[str, int]]:
    sources = ("incontext", "text", "time") if source == "all" else (source,)
    return {
        name: load_offline_llm_prediction_bank(data_root, name, incontext_k)
        for name in sources
    }


def offline_llm_onehot_logits(
    outputs: dict,
    offline_bank: dict[str, int],
    num_classes: int,
) -> tuple[torch.Tensor, list[dict]]:
    logits = torch.zeros((len(outputs["sample_ids"]), num_classes), dtype=torch.float32)
    rows = []
    for idx, sample_id in enumerate(outputs["sample_ids"]):
        pred = offline_bank.get(sample_id)
        if pred is not None:
            logits[idx, int(pred)] = 1.0
        rows.append(
            {
                "sample_id": sample_id,
                "ticker": outputs["tickers"][idx],
                "y_true": int(outputs["labels"][idx].item()),
                "llm_pred": int(pred) if pred is not None else None,
            }
        )
    return logits, rows


def offline_llm_source_probs(
    outputs: dict,
    offline_banks: dict[str, dict[str, int]],
    num_classes: int,
) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    num_samples = len(outputs["sample_ids"])
    source_names = list(offline_banks)
    probs = torch.zeros((num_samples, len(source_names), num_classes), dtype=torch.float32)
    available = torch.zeros((num_samples, len(source_names)), dtype=torch.bool)
    confidence = torch.zeros((num_samples, len(source_names)), dtype=torch.float32)
    rows = []
    for idx, sample_id in enumerate(outputs["sample_ids"]):
        vote_by_source = {}
        for source_idx, source in enumerate(source_names):
            pred = offline_banks[source].get(sample_id)
            vote_by_source[source] = int(pred) if pred is not None else None
            if pred is not None:
                probs[idx, source_idx, int(pred)] = 1.0
                available[idx, source_idx] = True
                confidence[idx, source_idx] = 1.0
        rows.append(
            {
                "sample_id": sample_id,
                "ticker": outputs["tickers"][idx],
                "y_true": int(outputs["labels"][idx].item()),
                "votes": vote_by_source,
            }
        )
    return source_names, probs, available, confidence, rows


def aggregate_offline_llm_sources(
    source_probs: torch.Tensor,
    source_available: torch.Tensor,
    source_confidence: torch.Tensor,
    source_beta_vector: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if source_probs.ndim != 3:
        raise ValueError(f"Expected source_probs to have shape [n, s, c], got {tuple(source_probs.shape)}")
    if source_beta_vector.ndim != 1 or source_beta_vector.shape[0] != source_probs.shape[1]:
        raise ValueError(
            f"Expected source_beta_vector to have shape [{source_probs.shape[1]}], got {tuple(source_beta_vector.shape)}"
        )
    weights = source_beta_vector.to(dtype=source_probs.dtype).view(1, -1, 1)
    source_mask = source_available.unsqueeze(-1).float()
    weighted_sum = (source_probs * weights * source_mask).sum(dim=1)
    total_weight = (source_available.float() * source_beta_vector.view(1, -1)).sum(dim=1)
    probs = weighted_sum / total_weight.unsqueeze(-1).clamp_min(1e-8)
    probs = torch.where(total_weight.unsqueeze(-1) > 0, probs, torch.zeros_like(probs))
    coverage = (total_weight > 0).float()
    confidence = torch.max(probs, dim=-1).values
    return probs, coverage, confidence


def offline_llm_vote_probs(
    outputs: dict,
    offline_banks: dict[str, dict[str, int]],
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    source_names, source_probs, source_available, source_confidence, rows = offline_llm_source_probs(
        outputs,
        offline_banks,
        num_classes,
    )
    source_beta = torch.ones(len(source_names), dtype=torch.float32)
    probs, coverage, confidence = aggregate_offline_llm_sources(
        source_probs,
        source_available,
        source_confidence,
        source_beta,
    )
    for idx, row in enumerate(rows):
        row["vote_count"] = int(source_available[idx].sum().item())
        row["vote_probs"] = [float(value) for value in probs[idx].tolist()]
        row["vote_confidence"] = float(confidence[idx].item())
        row["llm_pred"] = int(probs[idx].argmax().item()) if row["vote_count"] > 0 else None
    return probs, coverage, confidence, rows


def smooth_offline_llm_probs(probs: torch.Tensor, label_confidence: float) -> torch.Tensor:
    confidence = float(label_confidence)
    if confidence >= 1.0:
        return probs
    if confidence <= 0.0 or confidence <= 1.0 / max(int(probs.shape[-1]), 1):
        raise ValueError(
            f"offline LLM label confidence must be in (1 / num_classes, 1], got {label_confidence}"
        )
    num_classes = int(probs.shape[-1])
    if num_classes <= 1:
        return probs
    off_value = (1.0 - confidence) / float(num_classes - 1)
    smoothed = probs * (confidence - off_value) + off_value
    available = probs.sum(dim=-1, keepdim=True) > 0
    return torch.where(available, smoothed, probs)


def smooth_offline_llm_bundle(
    probs: torch.Tensor,
    confidence: torch.Tensor,
    label_confidence: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    smoothed = smooth_offline_llm_probs(probs, label_confidence)
    available = smoothed.sum(dim=-1) > 0
    smoothed_confidence = torch.max(smoothed, dim=-1).values
    smoothed_confidence = torch.where(available, smoothed_confidence, torch.zeros_like(smoothed_confidence))
    return smoothed, smoothed_confidence


def load_unified_evidence_context_bank(path: str | Path, dataset: str) -> dict:
    bank_path = Path(path)
    if not bank_path.exists():
        raise FileNotFoundError(
            f"Missing evidence-context feature bank: {bank_path}. "
            "Run build_timecap_evidence_context_features.py first."
        )
    raw = np.load(bank_path, allow_pickle=False)
    datasets = [str(item) for item in raw["datasets"]]
    if dataset not in datasets:
        raise ValueError(f"Dataset {dataset!r} not found in evidence-context bank {bank_path}")
    dataset_idx = datasets.index(dataset)
    row_start = int(raw["row_start"][dataset_idx])
    row_count = int(raw["row_count"][dataset_idx])
    dim = int(raw["feature_dim"][dataset_idx])
    name_start = int(raw["feature_name_start"][dataset_idx])
    name_count = int(raw["feature_name_count"][dataset_idx])
    flat = np.asarray(raw["features"], dtype=np.float32)
    features = flat[row_start * dim : (row_start + row_count) * dim].reshape(row_count, dim)
    sample_ids = [str(item) for item in raw["sample_ids"][row_start : row_start + row_count]]
    positions = np.asarray(raw["positions"][row_start : row_start + row_count], dtype=np.int64)
    splits = [str(item) for item in raw["splits"][row_start : row_start + row_count]]
    feature_names = [str(item) for item in raw["feature_names"][name_start : name_start + name_count]]
    return {
        "path": str(bank_path),
        "dataset": dataset,
        "features_by_id": {sample_id: features[idx] for idx, sample_id in enumerate(sample_ids)},
        "features": features,
        "sample_ids": sample_ids,
        "positions": positions,
        "splits": splits,
        "feature_names": feature_names,
        "feature_dim": dim,
        "row_count": row_count,
    }


def evidence_context_matrix(outputs: dict, bank: dict) -> np.ndarray:
    features_by_id = bank["features_by_id"]
    dim = int(bank["feature_dim"])
    rows = []
    missing = []
    for sample_id in outputs.get("sample_ids", []):
        feature = features_by_id.get(str(sample_id))
        if feature is None:
            missing.append(str(sample_id))
            feature = np.zeros((dim,), dtype=np.float32)
        rows.append(feature)
    matrix = np.asarray(rows, dtype=np.float32)
    if missing:
        # Keep the adapter deterministic and non-failing for small historical mismatches,
        # while recording the coverage in the summary.
        pass
    return matrix


def fit_evidence_context_adapter(
    train_outputs: dict,
    tune_outputs: dict,
    test_outputs: dict,
    bank: dict,
    c_values: list[float],
    gate_values: list[float],
    selection_metric: str,
) -> tuple[dict, dict, dict, dict]:
    train_x = evidence_context_matrix(train_outputs, bank)
    tune_x = evidence_context_matrix(tune_outputs, bank)
    test_x = evidence_context_matrix(test_outputs, bank)
    scaler = StandardScaler().fit(train_x)
    train_x = scaler.transform(train_x)
    tune_x = scaler.transform(tune_x)
    test_x = scaler.transform(test_x)
    y_train = train_outputs["labels"].numpy().astype(int)
    y_tune = tune_outputs["labels"].numpy().astype(int)
    y_test = test_outputs["labels"].numpy().astype(int)
    num_classes = int(test_outputs["logits"].shape[-1])

    best_expert = None
    for c_value in c_values:
        clf = LogisticRegression(
            C=float(c_value),
            class_weight="balanced",
            max_iter=2000,
            random_state=2026,
            multi_class="auto",
        )
        clf.fit(train_x, y_train)
        tune_prob = np.zeros((len(tune_x), num_classes), dtype=np.float64)
        test_prob = np.zeros((len(test_x), num_classes), dtype=np.float64)
        tune_raw = clf.predict_proba(tune_x)
        test_raw = clf.predict_proba(test_x)
        for col_idx, class_id in enumerate(clf.classes_):
            tune_prob[:, int(class_id)] = tune_raw[:, col_idx]
            test_prob[:, int(class_id)] = test_raw[:, col_idx]
        tune_metrics = classification_metrics(y_tune, np.argmax(tune_prob, axis=1), tune_prob)
        key = (float(tune_metrics[selection_metric]), float(tune_metrics["f1_macro"]), float(tune_metrics["accuracy"]))
        if best_expert is None or key > best_expert["key"]:
            best_expert = {
                "key": key,
                "c": float(c_value),
                "model": clf,
                "tune_prob": tune_prob,
                "test_prob": test_prob,
                "tune_metrics": tune_metrics,
                "test_metrics": classification_metrics(y_test, np.argmax(test_prob, axis=1), test_prob),
            }
    if best_expert is None:
        raise RuntimeError("No evidence-context adapter candidate was fitted.")

    base_tune_prob = torch.softmax(tune_outputs["logits"], dim=-1).numpy()
    base_test_prob = torch.softmax(test_outputs["logits"], dim=-1).numpy()
    best_gate = None
    for weight in gate_values:
        weight = float(weight)
        tune_prob = (1.0 - weight) * base_tune_prob + weight * best_expert["tune_prob"]
        tune_prob = tune_prob / np.clip(tune_prob.sum(axis=1, keepdims=True), 1e-8, None)
        metrics = classification_metrics(y_tune, np.argmax(tune_prob, axis=1), tune_prob)
        key = (float(metrics[selection_metric]), float(metrics["f1_macro"]), float(metrics["accuracy"]))
        if best_gate is None or key > best_gate["key"]:
            best_gate = {"key": key, "weight": weight, "tune_metrics": metrics}
    if best_gate is None:
        raise RuntimeError("No evidence-context gate candidate was selected.")

    weight = float(best_gate["weight"])
    test_prob = (1.0 - weight) * base_test_prob + weight * best_expert["test_prob"]
    test_prob = test_prob / np.clip(test_prob.sum(axis=1, keepdims=True), 1e-8, None)

    def adjusted(outputs: dict, prob: np.ndarray) -> dict:
        copy = dict(outputs)
        copy["logits"] = torch.log(torch.from_numpy(prob).float().clamp_min(1e-8))
        return copy

    adapter = {
        "enabled": True,
        "type": "posthoc_logreg_evidence_context_expert",
        "feature_path": str(bank["path"]),
        "feature_dim": int(bank["feature_dim"]),
        "feature_names": list(bank["feature_names"]),
        "c": float(best_expert["c"]),
        "gate_weight": weight,
        "selection_metric": selection_metric,
        "train_n": int(len(train_x)),
        "tune_metrics": best_gate["tune_metrics"],
        "expert_tune_metrics": best_expert["tune_metrics"],
        "expert_test_metrics": best_expert["test_metrics"],
    }
    test_metrics = classification_metrics(y_test, np.argmax(test_prob, axis=1), test_prob)
    return (
        adjusted(tune_outputs, (1.0 - weight) * base_tune_prob + weight * best_expert["tune_prob"]),
        adjusted(test_outputs, test_prob),
        adapter,
        test_metrics,
    )


def load_event_context_bank(path: str | Path) -> dict:
    event_path = Path(path)
    if not event_path.exists():
        raise FileNotFoundError(f"Missing event-context adapter tokens: {event_path}")
    data = np.load(event_path, allow_pickle=True)
    required = {"sample_ids", "feature_names", "features"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"Event-context adapter file is missing arrays: {sorted(missing)}")
    sample_ids = [str(value) for value in data["sample_ids"].tolist()]
    feature_names = [str(value) for value in data["feature_names"].tolist()]
    features = np.asarray(data["features"], dtype=np.float32)
    if features.shape[0] != len(sample_ids) or features.shape[1] != len(feature_names):
        raise ValueError(
            f"Event-context shape mismatch: features={features.shape}, "
            f"sample_ids={len(sample_ids)}, feature_names={len(feature_names)}"
        )
    return {
        "path": str(event_path),
        "sample_ids": sample_ids,
        "feature_names": feature_names,
        "features_by_id": {sample_id: features[idx] for idx, sample_id in enumerate(sample_ids)},
    }


def event_context_bank_for_dataset(path: str | Path | None) -> tuple[dict[str, np.ndarray], int, dict]:
    if not path:
        return {}, 0, {"path": None, "loaded": 0, "feature_dim": 0}
    bank = load_event_context_bank(path)
    return bank["features_by_id"], int(len(bank["feature_names"])), {
        "path": bank["path"],
        "loaded": int(len(bank["sample_ids"])),
        "feature_dim": int(len(bank["feature_names"])),
        "feature_names": list(bank["feature_names"]),
    }


def event_feature_value(row: np.ndarray, name_to_idx: dict[str, int], name: str) -> float:
    idx = name_to_idx.get(name)
    return float(row[idx]) if idx is not None else 0.0


def event_context_probs(
    outputs: dict,
    event_bank: dict,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict]]:
    if num_classes != 3:
        raise ValueError("Finance event-context adapter expects three labels: decrease, neutral, increase.")
    feature_names = list(event_bank["feature_names"])
    name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    rows_by_id = event_bank["features_by_id"]
    probs = torch.zeros((len(outputs["sample_ids"]), num_classes), dtype=torch.float32)
    confidence = torch.zeros(len(outputs["sample_ids"]), dtype=torch.float32)
    available = torch.zeros(len(outputs["sample_ids"]), dtype=torch.bool)
    trace_rows = []
    for idx, sample_id in enumerate(outputs["sample_ids"]):
        row = rows_by_id.get(str(sample_id))
        event_pred = None
        score_values = None
        if row is not None:
            target_forward_up = event_feature_value(row, name_to_idx, "target_forward_support_up_count")
            target_forward_down = event_feature_value(row, name_to_idx, "target_forward_support_down_count")
            forward_up = event_feature_value(row, name_to_idx, "forward_support_up_count")
            forward_down = event_feature_value(row, name_to_idx, "forward_support_down_count")
            target_state_up = event_feature_value(row, name_to_idx, "target_state_support_up_count")
            target_state_down = event_feature_value(row, name_to_idx, "target_state_support_down_count")
            state_up = event_feature_value(row, name_to_idx, "state_support_up_count")
            state_down = event_feature_value(row, name_to_idx, "state_support_down_count")
            forward_stable = event_feature_value(row, name_to_idx, "forward_support_stable_count")
            state_stable = event_feature_value(row, name_to_idx, "state_support_stable_count")
            target_margin = event_feature_value(row, name_to_idx, "target_direction_margin")
            global_margin = event_feature_value(row, name_to_idx, "direction_margin")
            forward_count = event_feature_value(row, name_to_idx, "forward_event_count")
            event_count = event_feature_value(row, name_to_idx, "controlled_event_count")
            mean_confidence = event_feature_value(row, name_to_idx, "mean_confidence")
            target_mean_confidence = event_feature_value(row, name_to_idx, "target_mean_confidence")

            down_score = (
                2.0 * target_forward_down
                + 1.0 * forward_down
                + 0.5 * target_state_down
                + 0.25 * state_down
                + max(-target_margin, 0.0)
                + 0.5 * max(-global_margin, 0.0)
            )
            up_score = (
                2.0 * target_forward_up
                + 1.0 * forward_up
                + 0.5 * target_state_up
                + 0.25 * state_up
                + max(target_margin, 0.0)
                + 0.5 * max(global_margin, 0.0)
            )
            neutral_score = (
                0.75
                + 0.75 * forward_stable
                + 0.5 * state_stable
                + 0.25 * max(event_count - forward_count, 0.0)
            )
            score = torch.tensor([down_score, neutral_score, up_score], dtype=torch.float32)
            event_probs = torch.softmax(score, dim=-1)
            evidence_conf = max(mean_confidence, target_mean_confidence) / 3.0
            event_confidence = (0.5 * float(event_probs.max().item()) + 0.5 * evidence_conf)
            probs[idx] = event_probs
            confidence[idx] = float(np.clip(event_confidence, 0.0, 1.0))
            available[idx] = True
            event_pred = int(event_probs.argmax().item())
            score_values = [float(value) for value in score.tolist()]
        trace_rows.append(
            {
                "sample_id": str(sample_id),
                "ticker": outputs["tickers"][idx],
                "y_true": int(outputs["labels"][idx].item()),
                "event_pred": event_pred,
                "event_scores": score_values,
                "event_probs": [float(value) for value in probs[idx].tolist()] if row is not None else None,
                "event_confidence": float(confidence[idx].item()) if row is not None else 0.0,
            }
        )
    confidence = torch.where(available, confidence, torch.zeros_like(confidence))
    return probs, available.float(), confidence, trace_rows


def rename_event_context_row(row: dict) -> dict:
    renamed = dict(row)
    replacements = {
        "llm_beta": "event_context_beta",
        "llm_class_beta": "event_context_class_beta",
        "llm_confidence_threshold": "event_context_confidence_threshold",
        "llm_parse_rate": "event_context_coverage",
        "llm_mean_confidence": "event_context_mean_confidence",
        "llm_tda_agreement_rate": "event_context_tda_agreement_rate",
        "llm_cache_agreement_rate": "event_context_cache_agreement_rate",
        "offline_llm_fusion_mode": "event_context_fusion_mode",
        "offline_llm_fallback_source": "event_context_fallback_source",
    }
    for old_key, new_key in replacements.items():
        if old_key in renamed:
            renamed[new_key] = renamed.pop(old_key)
    renamed.pop("llm_source_beta", None)
    renamed.pop("llm_source_names", None)
    return renamed


def rename_event_context_rows(rows: list[dict]) -> list[dict]:
    return [rename_event_context_row(row) for row in rows]


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    return -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)


def normalized_trend_signature(x_price: torch.Tensor) -> torch.Tensor:
    close = x_price[:, :, 0] if x_price.shape[-1] == 1 else x_price[:, :, 0]
    returns = close[:, 1:] - close[:, :-1]
    returns = returns - returns.mean(dim=1, keepdim=True)
    returns = returns / returns.norm(dim=1, keepdim=True).clamp_min(1e-6)
    return returns


def augment_price_batch(
    x_price: torch.Tensor,
    num_views: int,
    noise_std: float,
    scale_std: float,
    mask_ratio: float,
) -> torch.Tensor:
    if num_views <= 1:
        return x_price.unsqueeze(0)
    views = [x_price]
    for _ in range(num_views - 1):
        aug = x_price
        if scale_std > 0:
            scale = 1.0 + torch.randn(aug.shape[0], 1, aug.shape[2], device=aug.device) * float(scale_std)
            aug = aug * scale
        if noise_std > 0:
            aug = aug + torch.randn_like(aug) * float(noise_std)
        if mask_ratio > 0:
            keep = (torch.rand(aug.shape[0], aug.shape[1], 1, device=aug.device) >= float(mask_ratio)).float()
            aug = aug * keep + x_price.mean(dim=1, keepdim=True) * (1.0 - keep)
        views.append(aug)
    return torch.stack(views, dim=0)


def load_train_summary(run_dir: Path) -> dict:
    path = run_dir / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing training summary: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def model_args_from_summary(summary: dict) -> SimpleNamespace:
    model_cfg = dict(summary.get("model", {}))
    return SimpleNamespace(
        evidence_mode=summary.get("evidence_mode", "none"),
        patch_encoder=model_cfg.get("patch_encoder", "daily"),
        phase_period=int(model_cfg.get("phase_period", 5)),
        frequency_mode=model_cfg.get("frequency_mode", "none"),
        fusion_mode=model_cfg.get("fusion_mode", summary.get("fusion_mode", "append")),
        gate_context=model_cfg.get("gate_context", "self"),
        gate_floor=float(model_cfg.get("gate_floor", 0.0)),
        gate_init_bias=float(model_cfg.get("gate_init_bias", 0.0)),
        event_mode=model_cfg.get("event_mode", summary.get("event_mode", "none")),
        event_text_embedding_dim=int(model_cfg.get("event_text_embedding_dim", 0)),
        summary_text_mode=model_cfg.get("summary_text_mode", summary.get("summary_text_mode", "none")),
        summary_text_embedding_dim=int(model_cfg.get("summary_text_embedding_dim", 0)),
        event_context_mode=model_cfg.get("event_context_mode", summary.get("event_context_mode", "none")),
        event_context_dim=int(model_cfg.get("event_context_dim", 0)),
        seq_len=int(model_cfg.get("seq_len", 20)),
        d_model=int(model_cfg.get("d_model", 64)),
        n_heads=int(model_cfg.get("n_heads", 4)),
        layers=int(model_cfg.get("layers", 1)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        num_classes=int(model_cfg.get("num_classes", len(summary.get("class_names", TIMECAP_FINANCE_LABEL_NAMES)))),
    )


def choose_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment is configured for CUDA, but CUDA is not available.")
    return torch.device("cuda")


def load_model(run_dir: Path, checkpoint: str | None, summary: dict, top_k: int, num_price_features: int, device: torch.device):
    args = model_args_from_summary(summary)
    model = FNSPIDStructuredModel(
        args,
        top_k=top_k,
        num_price_features=num_price_features,
        num_classes=int(args.num_classes),
    ).float().to(device)
    checkpoint_path = Path(checkpoint) if checkpoint else run_dir / "best_model.pth"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, args, checkpoint_path


def make_loader(dataset, args: argparse.Namespace) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
    )


def encode_batch_with_modalities(
    model: FNSPIDStructuredModel,
    x_price: torch.Tensor,
    evidence: dict[str, torch.Tensor],
    events: dict[str, torch.Tensor],
    gate_bias: torch.Tensor | None = None,
    logit_bias: torch.Tensor | None = None,
    prompt_vectors: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict | None, torch.Tensor, list[str]]:
    price = model.encode_price(x_price)
    event_vec, _event_mask = model.encode_event_branch(events)
    if model.evidence_mode == "none":
        parts = [("price", price)]
    else:
        evidence_vec = model.encode_evidence(evidence)
        parts = [("price", price), ("evidence", evidence_vec), ("price_evidence", price * evidence_vec)]
    frequency_vec = model.encode_frequency(x_price)
    if frequency_vec is not None:
        parts.append(("frequency", frequency_vec))
    if event_vec is not None:
        parts.append(("event", event_vec))
    summary_vec = model.encode_summary_text(events)
    if summary_vec is not None:
        parts.append(("summary_text", summary_vec))
    if prompt_vectors is not None:
        if prompt_vectors.shape[0] != len(parts):
            raise ValueError(f"prompt_vectors expected {len(parts)} rows, got {prompt_vectors.shape[0]}")
        parts = [(label, tensor + prompt_vectors[idx].view(1, -1)) for idx, (label, tensor) in enumerate(parts)]

    gated_parts, gate_info = model.apply_modality_gate(parts)
    if gate_bias is not None:
        if gate_info is None or gate_info.get("weights") is None:
            raise ValueError("gate_bias TPT requires a gated model.")
        raw = torch.stack([tensor for _, tensor in parts], dim=1)
        weights = gate_info["weights"] * torch.exp(gate_bias.view(1, -1))
        gated_parts = list((raw * weights.unsqueeze(-1)).unbind(dim=1))
        gate_info = {"labels": gate_info["labels"], "weights": weights}
    embedding = torch.cat(gated_parts, dim=-1)
    logits = model.classify_embedding(embedding)
    if logit_bias is not None:
        logits = logits + logit_bias.view(1, -1)
    raw_segments = torch.stack([tensor for _, tensor in parts], dim=1)
    return logits, embedding, gate_info, raw_segments, [label for label, _ in parts]


def collect_outputs(model: FNSPIDStructuredModel, loader: DataLoader, device: torch.device, max_batches: int | None = None) -> dict:
    logits, embeddings, labels, gate_weights, raw_segments, trend_signatures = [], [], [], [], [], []
    sample_ids, tickers = [], []
    modality_labels = None
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x_price, evidence, events, batch_labels = collate_to_device(batch, device)
            batch_logits, batch_emb, gate_info, batch_raw_segments, batch_modality_labels = encode_batch_with_modalities(
                model,
                x_price,
                evidence,
                events,
            )
            logits.append(batch_logits.detach().cpu())
            embeddings.append(batch_emb.detach().cpu())
            labels.append(batch_labels.detach().cpu())
            raw_segments.append(batch_raw_segments.detach().cpu())
            trend_signatures.append(normalized_trend_signature(x_price).detach().cpu())
            start = batch_idx * loader.batch_size
            batch_records = loader.dataset.records[start : start + batch_logits.shape[0]]
            sample_ids.extend(str(record.get("sample_id", "")) for record in batch_records)
            tickers.extend(str(record.get("ticker", record.get("timecap_dataset", ""))) for record in batch_records)
            if modality_labels is None:
                modality_labels = batch_modality_labels
            if gate_info and gate_info.get("weights") is not None:
                gate_weights.append(gate_info["weights"].detach().cpu())
    if not logits:
        raise RuntimeError("No batches collected.")
    output = {
        "logits": torch.cat(logits, dim=0),
        "embeddings": torch.cat(embeddings, dim=0),
        "labels": torch.cat(labels, dim=0),
        "raw_segments": torch.cat(raw_segments, dim=0),
        "trend_signature": torch.cat(trend_signatures, dim=0),
        "modality_labels": modality_labels,
        "sample_ids": sample_ids,
        "tickers": tickers,
    }
    if gate_weights:
        output["gate_weights"] = torch.cat(gate_weights, dim=0)
    return output


def label_counts(labels: torch.Tensor, num_classes: int) -> list[int]:
    return np.bincount(labels.numpy(), minlength=num_classes).astype(int).tolist()


def segmented_similarity(query_outputs: dict, cache_outputs: dict, mode: str, trend_similarity_weight: float = 0.5) -> torch.Tensor:
    if mode == "fused":
        query = F.normalize(query_outputs["embeddings"].float(), dim=-1)
        cache = F.normalize(cache_outputs["embeddings"].float(), dim=-1)
        return query @ cache.T
    if mode == "trend_fused":
        query = F.normalize(query_outputs["embeddings"].float(), dim=-1)
        cache = F.normalize(cache_outputs["embeddings"].float(), dim=-1)
        emb_sim = query @ cache.T
        query_trend = F.normalize(query_outputs["trend_signature"].float(), dim=-1)
        cache_trend = F.normalize(cache_outputs["trend_signature"].float(), dim=-1)
        trend_sim = query_trend @ cache_trend.T
        weight = float(trend_similarity_weight)
        return (1.0 - weight) * emb_sim + weight * trend_sim
    if "gate_weights" not in query_outputs or "gate_weights" not in cache_outputs:
        raise ValueError(f"{mode} similarity requires gated model outputs with gate_weights.")
    query_labels = query_outputs.get("modality_labels")
    cache_labels = cache_outputs.get("modality_labels")
    if query_labels != cache_labels:
        raise ValueError(f"Modality label mismatch: query={query_labels}, cache={cache_labels}")
    query_segments = query_outputs.get("raw_segments")
    cache_segments = cache_outputs.get("raw_segments")
    if query_segments is None or cache_segments is None:
        num_modalities = int(query_outputs["gate_weights"].shape[1])
        emb_dim = int(query_outputs["embeddings"].shape[1])
        if emb_dim % num_modalities != 0:
            raise ValueError(f"Cannot split embedding dim {emb_dim} into {num_modalities} modalities.")
        segment_dim = emb_dim // num_modalities
        query_segments = query_outputs["embeddings"].float().reshape(-1, num_modalities, segment_dim)
        cache_segments = cache_outputs["embeddings"].float().reshape(-1, num_modalities, segment_dim)
    else:
        query_segments = query_segments.float()
        cache_segments = cache_segments.float()
    query_segments = F.normalize(query_segments, dim=-1)
    cache_segments = F.normalize(cache_segments, dim=-1)
    per_modality_sim = torch.einsum("qmd,cmd->qcm", query_segments, cache_segments)

    query_gate = query_outputs["gate_weights"].float()
    query_gate = query_gate / query_gate.sum(dim=1, keepdim=True).clamp_min(1e-6)
    if mode == "query_gate":
        weights = query_gate[:, None, :]
    elif mode == "query_cache_gate":
        cache_gate = cache_outputs["gate_weights"].float()
        cache_gate = cache_gate / cache_gate.sum(dim=1, keepdim=True).clamp_min(1e-6)
        weights = query_gate[:, None, :] * cache_gate[None, :, :]
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    else:
        raise ValueError(f"Unknown cache similarity mode: {mode}")
    return torch.sum(per_modality_sim * weights, dim=-1)


def cache_logits(
    query_outputs: dict,
    cache_outputs: dict,
    num_classes: int,
    k: int,
    temperature: float,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float = 0.5,
    exclude_self_start: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache_labels = cache_outputs["labels"].long()
    sim = segmented_similarity(query_outputs, cache_outputs, similarity_mode, trend_similarity_weight=trend_similarity_weight)
    if exclude_self_start is not None:
        rows = torch.arange(sim.shape[0])
        cols = exclude_self_start + rows
        valid = cols < sim.shape[1]
        sim[rows[valid], cols[valid]] = -float("inf")
    available = cache_labels.shape[0] - (1 if exclude_self_start is not None else 0)
    actual_k = min(max(1, int(k)), max(1, available))
    values, indices = torch.topk(sim, k=actual_k, dim=1)
    weights = torch.softmax(values / max(float(temperature), 1e-6), dim=1)
    one_hot = F.one_hot(cache_labels[indices].long(), num_classes=num_classes).float()
    probs = torch.sum(weights.unsqueeze(-1) * one_hot, dim=1)
    confidence = probs.max(dim=-1).values
    prior = torch.bincount(cache_labels.long(), minlength=num_classes).float()
    prior = prior / prior.sum().clamp_min(1.0)
    if mode == "probs":
        return probs, confidence
    if mode == "prior_probs":
        return probs - prior.unsqueeze(0), confidence
    if mode == "prior_log_probs":
        return torch.log(probs.clamp_min(1e-8)) - torch.log(prior.clamp_min(1e-8)).unsqueeze(0), confidence
    return torch.log(probs.clamp_min(1e-8)), confidence


def apply_cache_update(
    model_logits: torch.Tensor,
    cache_logit: torch.Tensor,
    cache_confidence: torch.Tensor,
    alpha: float,
    confidence_threshold: float,
    update_mode: str = "fixed",
    base_confidence_threshold: float = 1.0,
    adaptive_power: float = 1.0,
) -> torch.Tensor:
    if float(alpha) == 0.0:
        return model_logits
    cache_gate = (cache_confidence >= float(confidence_threshold)).float()
    if update_mode == "adaptive":
        model_confidence = torch.softmax(model_logits, dim=-1).max(dim=-1).values
        denom = max(float(base_confidence_threshold) - float(confidence_threshold), 1e-6)
        uncertainty_gate = ((float(base_confidence_threshold) - model_confidence) / denom).clamp(0.0, 1.0)
        cache_strength = ((cache_confidence - float(confidence_threshold)) / denom).clamp(0.0, 1.0)
        sample_gate = cache_gate * uncertainty_gate * cache_strength
        if float(adaptive_power) != 1.0:
            sample_gate = sample_gate.clamp_min(0.0).pow(float(adaptive_power))
    else:
        sample_gate = cache_gate
    return model_logits + float(alpha) * cache_logit * sample_gate.unsqueeze(-1)


def cache_coverage_value(
    cache_confidence: torch.Tensor,
    confidence_threshold: float,
    model_logits: torch.Tensor | None = None,
    update_mode: str = "fixed",
    base_confidence_threshold: float = 1.0,
    adaptive_power: float = 1.0,
) -> float:
    cache_gate = (cache_confidence >= float(confidence_threshold)).float()
    if update_mode != "adaptive" or model_logits is None:
        return float(cache_gate.mean().item())
    model_confidence = torch.softmax(model_logits, dim=-1).max(dim=-1).values
    denom = max(float(base_confidence_threshold) - float(confidence_threshold), 1e-6)
    uncertainty_gate = ((float(base_confidence_threshold) - model_confidence) / denom).clamp(0.0, 1.0)
    cache_strength = ((cache_confidence - float(confidence_threshold)) / denom).clamp(0.0, 1.0)
    sample_gate = cache_gate * uncertainty_gate * cache_strength
    if float(adaptive_power) != 1.0:
        sample_gate = sample_gate.clamp_min(0.0).pow(float(adaptive_power))
    return float(sample_gate.mean().item())


def select_tda_row(rows: list[dict], selection_metric: str, min_delta: float = 0.0) -> dict:
    base_rows = [row for row in rows if float(row.get("alpha", 0.0)) == 0.0]
    best_base = max(base_rows, key=lambda row: (row[selection_metric], row["f1_macro"], row["accuracy"])) if base_rows else None
    best_any = max(rows, key=lambda row: (row[selection_metric], row["f1_macro"], row["accuracy"]))
    if best_base is not None and best_any is not best_base:
        gain = float(best_any[selection_metric] - best_base[selection_metric])
        if gain < float(min_delta):
            selected = dict(best_base)
            selected["selection_guard"] = "base_fallback"
            selected["selection_best_nonbase_gain"] = gain
            selected["selection_min_delta"] = float(min_delta)
            return selected
    selected = dict(best_any)
    selected["selection_guard"] = "selected_best"
    selected["selection_best_nonbase_gain"] = (
        float(best_any[selection_metric] - best_base[selection_metric]) if best_base is not None else float("nan")
    )
    selected["selection_min_delta"] = float(min_delta)
    return selected


def select_with_base_guard(
    rows: list[dict],
    selection_metric: str,
    min_delta: float,
    beta_key: str = "llm_beta",
) -> dict:
    base_rows = [
        row for row in rows
        if float(row.get("alpha", 0.0)) == 0.0 and float(row.get(beta_key, 0.0)) == 0.0
    ]
    best_base = max(base_rows, key=lambda row: (row[selection_metric], row["f1_macro"], row["accuracy"])) if base_rows else None
    best_any = max(rows, key=lambda row: (row[selection_metric], row["f1_macro"], row["accuracy"]))
    if best_base is not None and best_any is not best_base:
        gain = float(best_any[selection_metric] - best_base[selection_metric])
        if gain < float(min_delta):
            selected = dict(best_base)
            selected["selection_guard"] = "base_fallback"
            selected["selection_best_nonbase_gain"] = gain
            selected["selection_min_delta"] = float(min_delta)
            return selected
    selected = dict(best_any)
    selected["selection_guard"] = "selected_best"
    selected["selection_best_nonbase_gain"] = (
        float(best_any[selection_metric] - best_base[selection_metric]) if best_base is not None else float("nan")
    )
    selected["selection_min_delta"] = float(min_delta)
    return selected


def calibrated_logits(logits: torch.Tensor, class_prior: torch.Tensor, prior_tau: float) -> torch.Tensor:
    if float(prior_tau) == 0.0:
        return logits
    prior = class_prior.to(logits.device).float().clamp_min(1e-8)
    return logits - float(prior_tau) * torch.log(prior).unsqueeze(0)


def metrics_for_logits(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    prob = torch.softmax(logits, dim=-1)
    pred = torch.argmax(prob, dim=-1)
    return classification_metrics(labels.numpy(), pred.numpy(), prob.numpy())


def evaluate_grid(
    outputs: dict,
    cache: dict,
    k_values: list[int],
    alpha_values: list[float],
    temperature_values: list[float],
    confidence_threshold_values: list[float],
    prior_tau_values: list[float],
    base_confidence_threshold_values: list[float],
    adaptive_power_values: list[float],
    update_mode: str,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
    selection_metric: str,
    selection_min_delta: float = 0.0,
    exclude_self_start: int | None = None,
) -> tuple[list[dict], dict]:
    labels = outputs["labels"].long()
    num_classes = int(outputs["logits"].shape[-1])
    rows = []
    class_prior = torch.bincount(cache["labels"].long(), minlength=num_classes).float()
    class_prior = class_prior / class_prior.sum().clamp_min(1.0)
    for prior_tau in prior_tau_values:
        final_logits = calibrated_logits(outputs["logits"], class_prior, prior_tau)
        rows.append(
            {
                "k": 0,
                "alpha": 0.0,
                "temperature": 0.0,
                "confidence_threshold": 0.0,
                "base_confidence_threshold": 1.0,
                "adaptive_power": 1.0,
                "cache_update_mode": update_mode,
                "prior_tau": float(prior_tau),
                "cache_logit_mode": mode,
                "cache_similarity_mode": similarity_mode,
                "cache_coverage": 0.0,
                **metrics_for_logits(final_logits, labels),
            }
        )
    for k in k_values:
        for temperature in temperature_values:
            cache_logit, cache_confidence = cache_logits(
                outputs,
                cache,
                num_classes=num_classes,
                k=k,
                temperature=temperature,
                mode=mode,
                similarity_mode=similarity_mode,
                trend_similarity_weight=trend_similarity_weight,
                exclude_self_start=exclude_self_start,
            )
            for alpha in alpha_values:
                if alpha == 0:
                    continue
                for confidence_threshold in confidence_threshold_values:
                    for base_confidence_threshold in base_confidence_threshold_values:
                        for adaptive_power in adaptive_power_values:
                            cache_updated = apply_cache_update(
                                outputs["logits"],
                                cache_logit,
                                cache_confidence,
                                alpha=float(alpha),
                                confidence_threshold=float(confidence_threshold),
                                update_mode=update_mode,
                                base_confidence_threshold=float(base_confidence_threshold),
                                adaptive_power=float(adaptive_power),
                            )
                            for prior_tau in prior_tau_values:
                                final_logits = calibrated_logits(cache_updated, class_prior, prior_tau)
                                rows.append(
                                    {
                                        "k": int(k),
                                        "alpha": float(alpha),
                                        "temperature": float(temperature),
                                        "confidence_threshold": float(confidence_threshold),
                                        "base_confidence_threshold": float(base_confidence_threshold),
                                        "adaptive_power": float(adaptive_power),
                                        "cache_update_mode": update_mode,
                                        "prior_tau": float(prior_tau),
                                        "cache_logit_mode": mode,
                                        "cache_similarity_mode": similarity_mode,
                                        "cache_coverage": cache_coverage_value(
                                            cache_confidence,
                                            confidence_threshold=float(confidence_threshold),
                                            model_logits=outputs["logits"],
                                            update_mode=update_mode,
                                            base_confidence_threshold=float(base_confidence_threshold),
                                            adaptive_power=float(adaptive_power),
                                        ),
                                        **metrics_for_logits(final_logits, labels),
                                    }
                                )
    best = select_tda_row(rows, selection_metric, min_delta=selection_min_delta)
    return rows, best


def evaluate_fixed(
    outputs: dict,
    cache: dict,
    config: dict,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
    update_mode: str = "fixed",
) -> dict:
    labels = outputs["labels"].long()
    num_classes = int(outputs["logits"].shape[-1])
    class_prior = torch.bincount(cache["labels"].long(), minlength=num_classes).float()
    class_prior = class_prior / class_prior.sum().clamp_min(1.0)
    prior_tau = float(config.get("prior_tau", 0.0))
    if float(config["alpha"]) == 0.0:
        final_logits = calibrated_logits(outputs["logits"], class_prior, prior_tau)
        return {
            "k": 0,
            "alpha": 0.0,
            "temperature": 0.0,
            "confidence_threshold": 0.0,
            "base_confidence_threshold": 1.0,
            "adaptive_power": 1.0,
            "cache_update_mode": update_mode,
            "prior_tau": prior_tau,
            "cache_logit_mode": mode,
            "cache_similarity_mode": similarity_mode,
            "cache_coverage": 0.0,
            **metrics_for_logits(final_logits, labels),
        }
    cache_logit, cache_confidence = cache_logits(
        outputs,
        cache,
        num_classes=num_classes,
        k=int(config["k"]),
        temperature=float(config["temperature"]),
        mode=mode,
        similarity_mode=similarity_mode,
        trend_similarity_weight=trend_similarity_weight,
    )
    confidence_threshold = float(config.get("confidence_threshold", 0.0))
    final_logits = apply_cache_update(
        outputs["logits"],
        cache_logit,
        cache_confidence,
        alpha=float(config["alpha"]),
        confidence_threshold=confidence_threshold,
        update_mode=update_mode,
        base_confidence_threshold=float(config.get("base_confidence_threshold", 1.0)),
        adaptive_power=float(config.get("adaptive_power", 1.0)),
    )
    final_logits = calibrated_logits(final_logits, class_prior, prior_tau)
    return {
        "k": int(config["k"]),
        "alpha": float(config["alpha"]),
        "temperature": float(config["temperature"]),
        "confidence_threshold": confidence_threshold,
        "base_confidence_threshold": float(config.get("base_confidence_threshold", 1.0)),
        "adaptive_power": float(config.get("adaptive_power", 1.0)),
        "cache_update_mode": update_mode,
        "prior_tau": prior_tau,
        "cache_logit_mode": mode,
        "cache_similarity_mode": similarity_mode,
        "cache_coverage": cache_coverage_value(
            cache_confidence,
            confidence_threshold=confidence_threshold,
            model_logits=outputs["logits"],
            update_mode=update_mode,
            base_confidence_threshold=float(config.get("base_confidence_threshold", 1.0)),
            adaptive_power=float(config.get("adaptive_power", 1.0)),
        ),
        **metrics_for_logits(final_logits, labels),
    }


def topk_retrieval(
    query_outputs: dict,
    cache_outputs: dict,
    query_index: int,
    k: int,
    similarity_mode: str,
    trend_similarity_weight: float,
    exclude_self_start: int | None = None,
) -> list[dict]:
    sim = segmented_similarity(query_outputs, cache_outputs, similarity_mode, trend_similarity_weight=trend_similarity_weight)
    scores = sim[query_index].clone()
    if exclude_self_start is not None:
        self_index = exclude_self_start + query_index
        if 0 <= self_index < scores.shape[0]:
            scores[self_index] = -float("inf")
    actual_k = min(max(1, int(k)), int(scores.shape[0]))
    values, indices = torch.topk(scores, k=actual_k, dim=0)
    rows = []
    for score, idx in zip(values.tolist(), indices.tolist()):
        rows.append(
            {
                "cache_index": int(idx),
                "sample_id": str(cache_outputs["sample_ids"][int(idx)]),
                "ticker": str(cache_outputs["tickers"][int(idx)]),
                "label_id": int(cache_outputs["labels"][int(idx)].item()),
                "score": float(score),
            }
        )
    return rows


def class_balanced_retrieval(pool: list[dict], example_k: int, num_classes: int) -> list[dict]:
    by_class = {class_id: [] for class_id in range(num_classes)}
    for item in pool:
        by_class[int(item["label_id"])].append(item)
    selected = []
    while len(selected) < example_k:
        added = False
        for class_id in range(num_classes):
            if by_class[class_id]:
                selected.append(by_class[class_id].pop(0))
                added = True
                if len(selected) >= example_k:
                    break
        if not added:
            break
    if len(selected) < example_k:
        used = {item["sample_id"] for item in selected}
        for item in pool:
            if item["sample_id"] not in used:
                selected.append(item)
                if len(selected) >= example_k:
                    break
    return selected


def retrieval_label_prior(pool: list[dict], num_classes: int, temperature: float) -> tuple[list[float], float, int]:
    if not pool:
        return [0.0 for _ in range(num_classes)], 0.0, 0
    scores = torch.tensor([float(item["score"]) for item in pool], dtype=torch.float32)
    weights = torch.softmax(scores / max(float(temperature), 1e-6), dim=0)
    probs = torch.zeros(num_classes, dtype=torch.float32)
    for item, weight in zip(pool, weights):
        probs[int(item["label_id"])] += weight
    confidence = float(probs.max().item())
    pred = int(probs.argmax().item())
    return [float(value) for value in probs.tolist()], confidence, pred


def tda_prior_prompt_text(
    prior: list[float],
    confidence: float,
    pred: int,
    class_names: tuple[str, ...] | list[str],
) -> str:
    parts = [f"{class_names[idx]}={prior[idx]:.3f}" for idx in range(len(class_names))]
    return (
        "TDA retrieval prior from the historical cache: "
        + ", ".join(parts)
        + f". TDA's nearest-neighbor prototype prediction is {class_names[pred]} "
        + f"with confidence {confidence:.3f}. Use this as calibration evidence, not as a hard rule."
    )


def tda_aware_user_prompt(
    example_texts: list[str],
    example_labels: list[int],
    query_text: str,
    class_names: tuple[str, ...] | list[str],
    tda_prior_text: str | None,
    prompt_style: str = "generic",
) -> str:
    if prompt_style == "timecap_finance":
        base = build_timecap_user_prompt(example_texts, example_labels, query_text, class_names)
    else:
        chunks = [
            "This is a TDA-guided in-context prediction step.",
            "The multimodal encoder retrieved historical samples that may be relevant to the current sample.",
            "Each retrieved example includes the realized label. Use examples as calibration evidence, not as hard rules.",
            f"Here are {len(example_texts)} retrieved examples.",
        ]
        for idx, (text, label) in enumerate(zip(example_texts, example_labels), start=1):
            chunks.append(f"Example {idx}:\n{text}\nOutcome: {class_names[int(label)]}")
        chunks.append("Current sample:")
        chunks.append(query_text)
        chunks.append(f"Predict the current sample label. Respond with exactly one of: {', '.join(class_names)}.")
        base = "\n\n".join(chunks)
    if not tda_prior_text:
        return base
    marker = "Current sample:\n\n"
    if marker in base:
        return base.replace(marker, tda_prior_text + "\n\n" + marker, 1)
    return tda_prior_text + "\n\n" + base


def llm_onehot_logits(
    outputs: dict,
    cache: dict,
    cache_config: dict,
    records_by_id: dict[str, dict],
    summary_text_bank: dict[str, str],
    args: argparse.Namespace,
    class_names: tuple[str, ...] | list[str],
    llm_base_url: str,
    llm_api_key: str,
    llm_model: str,
    dataset_name: str,
    exclude_self_start: int | None = None,
) -> tuple[torch.Tensor, list[dict]]:
    num_classes = len(class_names)
    llm_logits = torch.zeros((len(outputs["sample_ids"]), num_classes), dtype=torch.float32)
    rows = []

    for query_index, sample_id in enumerate(outputs["sample_ids"]):
        sample = records_by_id[sample_id]
        query_text = build_llm_prompt_text(
            sample,
            summary_text_bank.get(sample_id, ""),
            args.llm_prompt_mode,
            args.llm_summary_chars,
        )
        retrieval_pool_k = max(int(args.llm_retrieval_pool_k), int(args.llm_example_k))
        retrieved_pool = topk_retrieval(
            outputs,
            cache,
            query_index=query_index,
            k=retrieval_pool_k,
            similarity_mode=args.cache_similarity_mode,
            trend_similarity_weight=args.trend_similarity_weight,
            exclude_self_start=exclude_self_start,
        )
        use_balanced = args.llm_prompt_strategy in {"class_balanced", "class_balanced_tda_prior"}
        use_tda_prior = args.llm_prompt_strategy in {"tda_prior", "class_balanced_tda_prior"}
        retrieved = (
            class_balanced_retrieval(retrieved_pool, args.llm_example_k, num_classes)
            if use_balanced
            else retrieved_pool[: args.llm_example_k]
        )
        tda_prior, tda_confidence, tda_pred = retrieval_label_prior(
            retrieved_pool,
            num_classes,
            temperature=args.llm_prompt_temperature,
        )
        tda_prior_text = (
            tda_prior_prompt_text(tda_prior, tda_confidence, tda_pred, class_names)
            if use_tda_prior
            else None
        )
        example_texts = []
        example_labels = []
        for item in retrieved:
            neighbor = records_by_id[item["sample_id"]]
            example_texts.append(
                build_llm_prompt_text(
                    neighbor,
                    summary_text_bank.get(item["sample_id"], ""),
                    args.llm_prompt_mode,
                    args.llm_summary_chars,
                )
            )
            example_labels.append(int(item["label_id"]))

        system_text = build_llm_system_prompt(class_names, dataset_name=dataset_name, prompt_style=args.llm_prompt_style)
        user_text = tda_aware_user_prompt(
            example_texts,
            example_labels,
            query_text,
            class_names,
            tda_prior_text,
            prompt_style=args.llm_prompt_style,
        )
        response_text = "<dry-run>"
        error = None
        parsed = None
        if not args.llm_dry_run:
            try:
                response_text = chat_completion_text(
                    base_url=llm_base_url,
                    api_key=llm_api_key,
                    model=llm_model,
                    system_prompt_text=system_text,
                    user_prompt_text=user_text,
                    temperature=args.llm_temperature,
                    max_tokens=args.llm_max_tokens,
                    timeout=args.llm_timeout,
                    top_p=args.llm_top_p,
                    retries=args.llm_retries,
                    retry_backoff=args.llm_retry_backoff,
                    thinking_type=args.llm_thinking_type,
                )
                parsed = parse_label_text(response_text)
            except Exception as exc:
                error = str(exc)

        if parsed is not None:
            llm_logits[query_index, int(parsed)] = 1.0
        rows.append(
            {
                "sample_id": sample_id,
                "ticker": sample.get("ticker"),
                "y_true": int(outputs["labels"][query_index].item()),
                "llm_pred": int(parsed) if parsed is not None else None,
                "retrieved": retrieved,
                "retrieved_pool": retrieved_pool,
                "tda_prior": tda_prior,
                "tda_confidence": tda_confidence,
                "tda_pred": tda_pred,
                "system_prompt": system_text,
                "user_prompt": user_text,
                "response_text": response_text,
                "error": error,
            }
        )

    return llm_logits, rows


def evaluate_tda_llm_grid(
    outputs: dict,
    cache: dict,
    llm_logits: torch.Tensor,
    k_values: list[int],
    alpha_values: list[float],
    temperature_values: list[float],
    confidence_threshold_values: list[float],
    base_confidence_threshold_values: list[float],
    adaptive_power_values: list[float],
    update_mode: str,
    prior_tau_values: list[float],
    llm_beta_values: list[float],
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
    selection_metric: str,
    exclude_self_start: int | None = None,
) -> tuple[list[dict], dict]:
    labels = outputs["labels"].long()
    num_classes = int(outputs["logits"].shape[-1])
    rows = []
    class_prior = torch.bincount(cache["labels"].long(), minlength=num_classes).float()
    class_prior = class_prior / class_prior.sum().clamp_min(1.0)

    for k in k_values:
        for temperature in temperature_values:
            cache_logit, cache_confidence = cache_logits(
                outputs,
                cache,
                num_classes=num_classes,
                k=k,
                temperature=temperature,
                mode=mode,
                similarity_mode=similarity_mode,
                trend_similarity_weight=trend_similarity_weight,
                exclude_self_start=exclude_self_start,
            )
            for alpha in alpha_values:
                cache_updated = apply_cache_update(
                    outputs["logits"],
                    cache_logit,
                    cache_confidence,
                    alpha=float(alpha),
                    confidence_threshold=0.0,
                ) if float(alpha) != 0.0 else outputs["logits"]
                for confidence_threshold in confidence_threshold_values:
                    if float(alpha) != 0.0:
                        cache_updated = apply_cache_update(
                            outputs["logits"],
                            cache_logit,
                            cache_confidence,
                            alpha=float(alpha),
                            confidence_threshold=float(confidence_threshold),
                        )
                    for llm_beta in llm_beta_values:
                        fused_logits = cache_updated + float(llm_beta) * llm_logits
                        for prior_tau in prior_tau_values:
                            final_logits = calibrated_logits(fused_logits, class_prior, prior_tau)
                            rows.append(
                                {
                                    "k": int(k),
                                    "alpha": float(alpha),
                                    "temperature": float(temperature),
                                    "confidence_threshold": float(confidence_threshold),
                                    "prior_tau": float(prior_tau),
                                    "llm_beta": float(llm_beta),
                                    "cache_logit_mode": mode,
                                    "cache_similarity_mode": similarity_mode,
                                    "cache_coverage": float((cache_confidence >= float(confidence_threshold)).float().mean().item()),
                                    "llm_parse_rate": float((llm_logits.sum(dim=-1) > 0).float().mean().item()),
                                    **metrics_for_logits(final_logits, labels),
                                }
                            )
    best = max(rows, key=lambda row: (row[selection_metric], row["f1_macro"], row["accuracy"]))
    return rows, best


def evaluate_tda_llm_fixed(
    outputs: dict,
    cache: dict,
    llm_logits: torch.Tensor,
    config: dict,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
) -> dict:
    labels = outputs["labels"].long()
    num_classes = int(outputs["logits"].shape[-1])
    class_prior = torch.bincount(cache["labels"].long(), minlength=num_classes).float()
    class_prior = class_prior / class_prior.sum().clamp_min(1.0)
    cache_update_mode = str(config.get("cache_update_mode", "fixed"))
    base_confidence_threshold = float(config.get("base_confidence_threshold", 1.0))
    adaptive_power = float(config.get("adaptive_power", 1.0))
    cache_logit, cache_confidence = cache_logits(
        outputs,
        cache,
        num_classes=num_classes,
        k=int(config["k"]),
        temperature=float(config["temperature"]),
        mode=mode,
        similarity_mode=similarity_mode,
        trend_similarity_weight=trend_similarity_weight,
    )
    base_logits = apply_cache_update(
        outputs["logits"],
        cache_logit,
        cache_confidence,
        alpha=float(config["alpha"]),
        confidence_threshold=float(config["confidence_threshold"]),
        update_mode=cache_update_mode,
        base_confidence_threshold=base_confidence_threshold,
        adaptive_power=adaptive_power,
    ) if float(config["alpha"]) != 0.0 else outputs["logits"]
    fused_logits = base_logits + float(config.get("llm_beta", 0.0)) * llm_logits
    final_logits = calibrated_logits(fused_logits, class_prior, float(config.get("prior_tau", 0.0)))
    return {
        "k": int(config["k"]),
        "alpha": float(config["alpha"]),
        "temperature": float(config["temperature"]),
        "confidence_threshold": float(config["confidence_threshold"]),
        "base_confidence_threshold": base_confidence_threshold,
        "adaptive_power": adaptive_power,
        "cache_update_mode": cache_update_mode,
        "prior_tau": float(config.get("prior_tau", 0.0)),
        "llm_beta": float(config.get("llm_beta", 0.0)),
        "cache_logit_mode": mode,
        "cache_similarity_mode": similarity_mode,
        "cache_coverage": cache_coverage_value(
            cache_confidence,
            confidence_threshold=float(config["confidence_threshold"]),
            model_logits=outputs["logits"],
            update_mode=cache_update_mode,
            base_confidence_threshold=base_confidence_threshold,
            adaptive_power=adaptive_power,
        ),
        "llm_parse_rate": float((llm_logits.sum(dim=-1) > 0).float().mean().item()),
        **metrics_for_logits(final_logits, labels),
    }


def apply_offline_llm_update(
    base_logits: torch.Tensor,
    llm_probs: torch.Tensor,
    tda_pred: torch.Tensor,
    llm_confidence: torch.Tensor,
    beta_vector: torch.Tensor,
    fusion_mode: str,
    llm_confidence_threshold: float,
    cache_pred: torch.Tensor | None = None,
    cache_confidence: torch.Tensor | None = None,
    support_cache_confidence_threshold: float | None = None,
    fallback_logits: torch.Tensor | None = None,
    base_class_prior: torch.Tensor | None = None,
) -> torch.Tensor:
    if torch.all(beta_vector == 0):
        return base_logits
    fallback_logits = base_logits if fallback_logits is None else fallback_logits
    support_cache_confidence_threshold = (
        float(llm_confidence_threshold)
        if support_cache_confidence_threshold is None
        else float(support_cache_confidence_threshold)
    )
    llm_pred = torch.argmax(llm_probs, dim=-1)
    available = llm_probs.sum(dim=-1) > 0
    confidence_mask = llm_confidence >= float(llm_confidence_threshold)
    tda_probs = torch.softmax(base_logits, dim=-1)
    tda_confidence = torch.max(tda_probs, dim=-1).values
    if fusion_mode == "agreement_only":
        mask = available & confidence_mask & (llm_pred == tda_pred)
    elif fusion_mode == "disagreement_only":
        mask = available & confidence_mask & (llm_pred != tda_pred)
    elif fusion_mode == "confidence_gate":
        mask = available & confidence_mask
    elif fusion_mode in {"reliability_weighted_mixture", "support_routed_reliability_mixture"}:
        mask = available & confidence_mask
    elif fusion_mode == "consensus_uncertain_mixture":
        uncertain = tda_confidence <= float(llm_confidence_threshold)
        mask = available & ((llm_pred == tda_pred) | uncertain)
    elif fusion_mode in {"cache_agreement_gate", "tda_or_cache_agreement_gate", "minority_boost_agreement_gate"}:
        if cache_pred is None or cache_confidence is None:
            raise ValueError(f"{fusion_mode} requires raw cache predictions and confidence.")
        cache_support = (llm_pred == cache_pred) & (cache_confidence >= support_cache_confidence_threshold)
        if fusion_mode == "cache_agreement_gate":
            mask = available & confidence_mask & cache_support
        elif fusion_mode == "tda_or_cache_agreement_gate":
            mask = available & confidence_mask & ((llm_pred == tda_pred) | cache_support)
        else:
            if base_class_prior is None:
                raise ValueError(f"{fusion_mode} requires base_class_prior.")
            num_classes = int(llm_probs.shape[-1])
            prior = base_class_prior.to(llm_probs.device).float()
            minority = prior < (1.0 / max(num_classes, 1))
            model_confidence = torch.softmax(fallback_logits, dim=-1).max(dim=-1).values
            low_confidence = model_confidence <= torch.median(model_confidence)
            minority_boost = minority[llm_pred] & low_confidence & (cache_confidence >= support_cache_confidence_threshold)
            mask = available & confidence_mask & ((llm_pred == tda_pred) | cache_support | minority_boost)
    else:
        mask = available
    if fusion_mode in {"cache_agreement_gate", "tda_or_cache_agreement_gate", "minority_boost_agreement_gate"}:
        eps = 1e-8
        fallback_probs = torch.softmax(fallback_logits, dim=-1)
        sample_beta = torch.sum(llm_probs * beta_vector.view(1, -1), dim=-1)
        mix_weight = (sample_beta * llm_confidence).clamp(min=0.0, max=1.0) * mask.float()
        final_probs = (1.0 - mix_weight.unsqueeze(-1)) * fallback_probs + mix_weight.unsqueeze(-1) * llm_probs
        return torch.log(final_probs.clamp_min(eps))
    if fusion_mode in {"reliability_weighted_mixture", "support_routed_reliability_mixture"}:
        eps = 1e-8
        sample_beta = torch.sum(llm_probs * beta_vector.view(1, -1), dim=-1).clamp(min=0.0, max=1.0)
        llm_reliability = llm_confidence.clamp(min=0.0, max=1.0) * mask.float()
        agreement_boost = 0.5 + 0.5 * (llm_pred == tda_pred).float()
        tda_support = (llm_pred == tda_pred).float()
        if cache_pred is not None and cache_confidence is not None:
            cache_reliability = cache_confidence.clamp(min=0.0, max=1.0)
            cache_support = (
                (llm_pred == cache_pred).float()
                * (cache_confidence >= support_cache_confidence_threshold).float()
            )
            support_reliability = torch.maximum(tda_confidence * tda_support, cache_reliability * cache_support)
        else:
            cache_support = torch.zeros_like(tda_support)
            support_reliability = tda_confidence * tda_support
        if fusion_mode == "support_routed_reliability_mixture":
            tda_uncertainty = (1.0 - tda_confidence).clamp(min=0.0, max=1.0)
            llm_margin = (llm_confidence - tda_confidence).clamp(min=0.0, max=1.0)
            if base_class_prior is not None:
                num_classes = int(llm_probs.shape[-1])
                prior = base_class_prior.to(llm_probs.device).float()
                minority_route = (prior < (1.0 / max(num_classes, 1)))[llm_pred].float()
            else:
                minority_route = torch.zeros_like(tda_uncertainty)
            uncertainty_route = (
                tda_uncertainty
                * llm_margin
                * (tda_confidence <= support_cache_confidence_threshold).float()
                * (llm_margin >= 0.15).float()
                * minority_route
            )
            route_reliability = torch.maximum(support_reliability, uncertainty_route)
            route_mask = ((tda_support > 0) | (cache_support > 0) | (uncertainty_route > 0)).float()
            denominator = llm_reliability * route_reliability + tda_confidence + 1e-6
            reliability_gate = (llm_reliability * route_reliability / denominator) * route_mask
        else:
            denominator = llm_reliability + tda_confidence + 1e-6
            reliability_gate = (llm_reliability * agreement_boost + support_reliability) / denominator
        mix_weight = (sample_beta * reliability_gate).clamp(min=0.0, max=1.0) * mask.float()
        final_probs = (1.0 - mix_weight.unsqueeze(-1)) * tda_probs + mix_weight.unsqueeze(-1) * llm_probs
        return torch.log(final_probs.clamp_min(eps))
    if fusion_mode in {"prob_mixture", "adaptive_mixture", "consensus_uncertain_mixture"}:
        eps = 1e-8
        sample_beta = torch.sum(llm_probs * beta_vector.view(1, -1), dim=-1)
        mix_weight = sample_beta * llm_confidence
        if fusion_mode in {"adaptive_mixture", "consensus_uncertain_mixture"}:
            mix_weight = mix_weight * (1.0 - tda_confidence)
        mix_weight = mix_weight.clamp(min=0.0, max=1.0) * mask.float()
        final_probs = (1.0 - mix_weight.unsqueeze(-1)) * tda_probs + mix_weight.unsqueeze(-1) * llm_probs
        return torch.log(final_probs.clamp_min(eps))
    update = llm_probs * beta_vector.view(1, -1)
    return base_logits + update * mask.float().unsqueeze(-1)


def build_meta_reliability_features(
    base_logits: torch.Tensor,
    tda_logits: torch.Tensor,
    cache_confidence: torch.Tensor,
    llm_probs: torch.Tensor,
    llm_confidence: torch.Tensor,
    support_cache_pred: torch.Tensor | None,
    support_cache_confidence: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    base_probs = torch.softmax(base_logits, dim=-1)
    tda_probs = torch.softmax(tda_logits, dim=-1)
    llm_pred = torch.argmax(llm_probs, dim=-1)
    tda_pred = torch.argmax(tda_probs, dim=-1)
    base_confidence = torch.max(base_probs, dim=-1).values
    tda_confidence = torch.max(tda_probs, dim=-1).values
    available = ((llm_probs.sum(dim=-1) > 0) & (llm_confidence > 0)).float()
    entropy_norm = torch.log(torch.tensor(float(base_probs.shape[-1]), dtype=base_probs.dtype, device=base_probs.device)).clamp_min(1e-6)
    base_entropy = -(base_probs * torch.log(base_probs.clamp_min(1e-8))).sum(dim=-1) / entropy_norm
    tda_entropy = -(tda_probs * torch.log(tda_probs.clamp_min(1e-8))).sum(dim=-1) / entropy_norm
    agreement_tda = (llm_pred == tda_pred).float() * available
    margin = (llm_confidence - tda_confidence).clamp(min=-1.0, max=1.0)
    if support_cache_pred is not None and support_cache_confidence is not None:
        agreement_cache = (llm_pred == support_cache_pred).float() * available
        cache_support_confidence = support_cache_confidence.clamp(min=0.0, max=1.0)
    else:
        agreement_cache = torch.zeros_like(available)
        cache_support_confidence = cache_confidence.clamp(min=0.0, max=1.0)
    features = torch.stack(
        [
            torch.ones_like(available),
            available,
            llm_confidence.clamp(min=0.0, max=1.0),
            tda_confidence.clamp(min=0.0, max=1.0),
            base_confidence.clamp(min=0.0, max=1.0),
            cache_confidence.clamp(min=0.0, max=1.0),
            cache_support_confidence,
            agreement_tda,
            agreement_cache,
            margin,
            base_entropy.clamp(min=0.0, max=1.0),
            tda_entropy.clamp(min=0.0, max=1.0),
        ],
        dim=1,
    )
    return features, available.bool()


def train_meta_reliability_gate(
    features: torch.Tensor,
    tda_logits: torch.Tensor,
    llm_probs: torch.Tensor,
    labels: torch.Tensor,
    steps: int,
    lr: float,
    l2: float,
    init_bias: float,
    min_train_available: int,
) -> tuple[torch.Tensor, dict]:
    eps = 1e-8
    labels = labels.long()
    features = features.float()
    tda_probs = torch.softmax(tda_logits, dim=-1).float()
    llm_probs = llm_probs.float()
    weights = torch.zeros(features.shape[1], dtype=torch.float32, requires_grad=True)
    weights.data[0] = float(init_bias)
    train_available = int((features[:, 1] > 0).sum().item())
    steps = max(0, int(steps))
    train_status = "trained"
    if train_available < int(min_train_available):
        train_status = "insufficient_llm_coverage"
        steps = 0
    optimizer = torch.optim.Adam([weights], lr=float(lr))
    if steps > 0:
        for _step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            gate = torch.sigmoid(features @ weights) * features[:, 1].clamp(0.0, 1.0)
            final_probs = (1.0 - gate.unsqueeze(-1)) * tda_probs + gate.unsqueeze(-1) * llm_probs
            loss = F.nll_loss(torch.log(final_probs.clamp_min(eps)), labels)
            if float(l2) > 0.0:
                loss = loss + float(l2) * weights[1:].square().mean()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        gate = torch.sigmoid(features @ weights) * features[:, 1].clamp(0.0, 1.0)
        final_probs = (1.0 - gate.unsqueeze(-1)) * tda_probs + gate.unsqueeze(-1) * llm_probs
        final_logits = torch.log(final_probs.clamp_min(eps))
        stats = {
            "offline_llm_fusion_mode": "meta_reliability_gate",
            "llm_beta": 1.0,
            "meta_gate_steps": steps,
            "meta_gate_lr": float(lr),
            "meta_gate_l2": float(l2),
            "meta_gate_init_bias": float(init_bias),
            "meta_gate_min_train_available": int(min_train_available),
            "meta_gate_train_available": train_available,
            "meta_gate_train_status": train_status,
            "meta_gate_mean": float(gate.mean().item()),
            "meta_gate_min": float(gate.min().item()),
            "meta_gate_max": float(gate.max().item()),
            "meta_gate_weights": [float(value) for value in weights.detach().tolist()],
            **metrics_for_logits(final_logits.detach(), labels.detach()),
        }
    return weights.detach(), stats


def apply_meta_reliability_gate(
    features: torch.Tensor,
    tda_logits: torch.Tensor,
    llm_probs: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    extra: dict | None = None,
) -> dict:
    eps = 1e-8
    with torch.no_grad():
        gate = torch.sigmoid(features.float() @ weights.float()) * features[:, 1].float().clamp(0.0, 1.0)
        tda_probs = torch.softmax(tda_logits, dim=-1)
        final_probs = (1.0 - gate.unsqueeze(-1)) * tda_probs + gate.unsqueeze(-1) * llm_probs
        final_logits = torch.log(final_probs.clamp_min(eps))
        row = {
            "offline_llm_fusion_mode": "meta_reliability_gate",
            "llm_beta": 1.0,
            "meta_gate_mean": float(gate.mean().item()),
            "meta_gate_min": float(gate.min().item()),
            "meta_gate_max": float(gate.max().item()),
            **metrics_for_logits(final_logits.detach(), labels.long().detach()),
        }
        if extra:
            row.update(extra)
        return row


def evaluate_meta_reliability_gate(
    tune_outputs: dict,
    tune_cache: dict,
    eval_outputs: dict,
    eval_cache: dict,
    diagnostic_tune_incontext_probs: torch.Tensor,
    diagnostic_tune_incontext_confidence: torch.Tensor,
    eval_llm_probs: torch.Tensor,
    eval_llm_confidence: torch.Tensor,
    config: dict,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
    reliable_gate_cache_mode: str,
    steps: int,
    lr: float,
    l2: float,
    init_bias: float,
    min_train_available: int,
) -> tuple[list[dict], dict, list[dict], dict]:
    def build_parts(outputs: dict, cache: dict, llm_probs: torch.Tensor, llm_confidence: torch.Tensor):
        labels = outputs["labels"].long()
        num_classes = int(outputs["logits"].shape[-1])
        class_prior = torch.bincount(cache["labels"].long(), minlength=num_classes).float()
        class_prior = class_prior / class_prior.sum().clamp_min(1.0)
        cache_logit, cache_confidence = cache_logits(
            outputs,
            cache,
            num_classes=num_classes,
            k=int(config["k"]),
            temperature=float(config["temperature"]),
            mode=mode,
            similarity_mode=similarity_mode,
            trend_similarity_weight=trend_similarity_weight,
        )
        tda_logits = apply_cache_update(
            outputs["logits"],
            cache_logit,
            cache_confidence,
            alpha=float(config["alpha"]),
            confidence_threshold=float(config["confidence_threshold"]),
        ) if float(config["alpha"]) != 0.0 else outputs["logits"]
        tda_logits = calibrated_logits(tda_logits, class_prior, float(config.get("prior_tau", 0.0)))
        support_cache_logits, support_cache_confidence = cache_logits(
            outputs,
            cache,
            num_classes=num_classes,
            k=int(config["k"]),
            temperature=float(config["temperature"]),
            mode=reliable_gate_cache_mode,
            similarity_mode=similarity_mode,
            trend_similarity_weight=trend_similarity_weight,
        )
        support_cache_pred = torch.argmax(support_cache_logits, dim=-1)
        features, available = build_meta_reliability_features(
            outputs["logits"],
            tda_logits,
            cache_confidence,
            llm_probs,
            llm_confidence,
            support_cache_pred,
            support_cache_confidence,
        )
        llm_pred = torch.argmax(llm_probs, dim=-1)
        tda_pred = torch.argmax(tda_logits, dim=-1)
        extra = {
            "k": int(config["k"]),
            "alpha": float(config["alpha"]),
            "temperature": float(config["temperature"]),
            "confidence_threshold": float(config["confidence_threshold"]),
            "prior_tau": float(config.get("prior_tau", 0.0)),
            "cache_logit_mode": mode,
            "cache_similarity_mode": similarity_mode,
            "reliable_gate_cache_mode": reliable_gate_cache_mode,
            "cache_coverage": float((cache_confidence >= float(config["confidence_threshold"])).float().mean().item()),
            "llm_parse_rate": float(available.float().mean().item()),
            "llm_mean_confidence": float(llm_confidence[available].mean().item()) if bool(available.any()) else 0.0,
            "tda_mean_confidence": float(torch.softmax(tda_logits, dim=-1).max(dim=-1).values.mean().item()),
            "llm_tda_agreement_rate": float(
                (available & (llm_pred == tda_pred)).float().sum().item()
                / available.float().sum().clamp_min(1.0).item()
            ),
            "llm_cache_agreement_rate": float(
                (available & (llm_pred == support_cache_pred)).float().sum().item()
                / available.float().sum().clamp_min(1.0).item()
            ),
            "reliable_gate_coverage": float(available.float().mean().item()),
        }
        return features, tda_logits, labels, extra

    tune_features, tune_tda_logits, tune_labels, tune_extra = build_parts(
        tune_outputs,
        tune_cache,
        diagnostic_tune_incontext_probs,
        diagnostic_tune_incontext_confidence,
    )
    weights, tune_stats = train_meta_reliability_gate(
        tune_features,
        tune_tda_logits,
        diagnostic_tune_incontext_probs,
        tune_labels,
        steps=steps,
        lr=lr,
        l2=l2,
        init_bias=init_bias,
        min_train_available=min_train_available,
    )
    tune_row = dict(tune_extra)
    tune_row.update(tune_stats)
    eval_features, eval_tda_logits, eval_labels, eval_extra = build_parts(
        eval_outputs,
        eval_cache,
        eval_llm_probs,
        eval_llm_confidence,
    )
    actual_steps = int(tune_stats.get("meta_gate_steps", steps))
    eval_extra.update(
        {
            "meta_gate_steps": actual_steps,
            "meta_gate_lr": float(lr),
            "meta_gate_l2": float(l2),
            "meta_gate_init_bias": float(init_bias),
            "meta_gate_min_train_available": int(min_train_available),
            "meta_gate_train_available": int((tune_features[:, 1] > 0).sum().item()),
            "meta_gate_train_status": str(tune_stats.get("meta_gate_train_status", "trained")),
            "meta_gate_weights": [float(value) for value in weights.tolist()],
        }
    )
    eval_row = apply_meta_reliability_gate(
        eval_features,
        eval_tda_logits,
        eval_llm_probs,
        eval_labels,
        weights,
        extra=eval_extra,
    )
    return [tune_row], tune_row, [eval_row], eval_row


def evaluate_offline_llm_grid(
    outputs: dict,
    cache: dict,
    llm_probs: torch.Tensor,
    llm_confidence: torch.Tensor,
    config: dict,
    scalar_beta_values: list[float],
    class_beta_vectors: list[list[float]],
    confidence_threshold_values: list[float],
    support_cache_confidence_threshold_values: list[float],
    fusion_mode: str,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
    selection_metric: str,
    source_names: list[str] | None = None,
    source_probs: torch.Tensor | None = None,
    source_available: torch.Tensor | None = None,
    source_confidence: torch.Tensor | None = None,
    source_beta_vectors: list[list[float]] | None = None,
    precomputed_cache_logit: torch.Tensor | None = None,
    precomputed_cache_confidence: torch.Tensor | None = None,
    reliable_gate_cache_mode: str = "probs",
    offline_llm_fallback_source: str = "base",
) -> tuple[list[dict], dict]:
    labels = outputs["labels"].long()
    num_classes = int(outputs["logits"].shape[-1])
    class_prior = torch.bincount(cache["labels"].long(), minlength=num_classes).float()
    class_prior = class_prior / class_prior.sum().clamp_min(1.0)
    if precomputed_cache_logit is None or precomputed_cache_confidence is None:
        cache_logit, cache_confidence = cache_logits(
            outputs,
            cache,
            num_classes=num_classes,
            k=int(config["k"]),
            temperature=float(config["temperature"]),
            mode=mode,
            similarity_mode=similarity_mode,
            trend_similarity_weight=trend_similarity_weight,
        )
    else:
        cache_logit = precomputed_cache_logit
        cache_confidence = precomputed_cache_confidence
    cache_update_mode = str(config.get("cache_update_mode", "fixed"))
    base_confidence_threshold = float(config.get("base_confidence_threshold", 1.0))
    adaptive_power = float(config.get("adaptive_power", 1.0))
    tda_logits = apply_cache_update(
        outputs["logits"],
        cache_logit,
        cache_confidence,
        alpha=float(config["alpha"]),
        confidence_threshold=float(config["confidence_threshold"]),
        update_mode=cache_update_mode,
        base_confidence_threshold=base_confidence_threshold,
        adaptive_power=adaptive_power,
    ) if float(config["alpha"]) != 0.0 else outputs["logits"]
    tda_logits = calibrated_logits(tda_logits, class_prior, float(config.get("prior_tau", 0.0)))
    tda_pred = torch.argmax(torch.softmax(tda_logits, dim=-1), dim=-1)
    tda_confidence = torch.max(torch.softmax(tda_logits, dim=-1), dim=-1).values
    support_cache_pred = None
    support_cache_confidence = None
    if fusion_mode in {
        "cache_agreement_gate",
        "tda_or_cache_agreement_gate",
        "minority_boost_agreement_gate",
        "reliability_weighted_mixture",
        "support_routed_reliability_mixture",
    }:
        support_cache_logits, support_cache_confidence = cache_logits(
            outputs,
            cache,
            num_classes=num_classes,
            k=int(config["k"]),
            temperature=float(config["temperature"]),
            mode=reliable_gate_cache_mode,
            similarity_mode=similarity_mode,
            trend_similarity_weight=trend_similarity_weight,
        )
        support_cache_pred = torch.argmax(support_cache_logits, dim=-1)

    beta_vectors = []
    if class_beta_vectors:
        beta_vectors.extend(torch.tensor(vector, dtype=torch.float32) for vector in class_beta_vectors)
    else:
        beta_vectors.extend(torch.full((num_classes,), float(beta), dtype=torch.float32) for beta in scalar_beta_values)

    if source_probs is not None:
        if source_available is None or source_confidence is None:
            raise ValueError("source_available and source_confidence are required when source_probs is provided.")
        if source_beta_vectors:
            source_beta_tensors = [torch.tensor(vector, dtype=torch.float32) for vector in source_beta_vectors]
        else:
            source_beta_tensors = [torch.ones(source_probs.shape[1], dtype=torch.float32)]
    else:
        source_beta_tensors = [None]

    rows = []
    support_cache_threshold_grid = (
        support_cache_confidence_threshold_values
        if fusion_mode in {
            "cache_agreement_gate",
            "tda_or_cache_agreement_gate",
            "minority_boost_agreement_gate",
            "reliability_weighted_mixture",
            "support_routed_reliability_mixture",
        }
        else [support_cache_confidence_threshold_values[0]]
    )
    for source_beta in source_beta_tensors:
        if source_beta is None:
            current_probs = llm_probs
            current_confidence = llm_confidence
            current_source_beta = None
        else:
            current_probs, _current_coverage, current_confidence = aggregate_offline_llm_sources(
                source_probs,
                source_available,
                source_confidence,
                source_beta,
            )
            current_source_beta = [float(value) for value in source_beta.tolist()]
        current_pred = torch.argmax(current_probs, dim=-1)
        current_available = current_probs.sum(dim=-1) > 0
        agreement_rate = float(
            (current_available & (current_pred == tda_pred)).float().sum().item()
            / current_available.float().sum().clamp_min(1.0).item()
        )
        current_parse_rate = float(current_available.float().mean().item())
        current_mean_confidence = float(current_confidence[current_available].mean().item()) if bool(current_available.any()) else 0.0
        for beta_vector in beta_vectors:
            for threshold in confidence_threshold_values:
                for support_cache_threshold in support_cache_threshold_grid:
                    fallback_logits = outputs["logits"] if offline_llm_fallback_source == "base" else tda_logits
                    final_logits = apply_offline_llm_update(
                        tda_logits,
                        current_probs,
                        tda_pred,
                        current_confidence,
                        beta_vector,
                        fusion_mode=fusion_mode,
                        llm_confidence_threshold=float(threshold),
                        cache_pred=support_cache_pred,
                        cache_confidence=support_cache_confidence,
                        support_cache_confidence_threshold=float(support_cache_threshold),
                        fallback_logits=fallback_logits,
                        base_class_prior=class_prior,
                    )
                    reliable_gate_coverage = None
                    llm_cache_agreement_rate = None
                    if support_cache_pred is not None and support_cache_confidence is not None:
                        cache_support = (current_pred == support_cache_pred) & (
                            support_cache_confidence >= float(support_cache_threshold)
                        )
                        tda_support = current_pred == tda_pred
                        if fusion_mode == "cache_agreement_gate":
                            reliable_mask = current_available & cache_support
                        elif fusion_mode == "tda_or_cache_agreement_gate":
                            reliable_mask = current_available & (tda_support | cache_support)
                        elif fusion_mode == "minority_boost_agreement_gate":
                            minority = class_prior < (1.0 / max(num_classes, 1))
                            model_confidence = torch.softmax(fallback_logits, dim=-1).max(dim=-1).values
                            low_confidence = model_confidence <= torch.median(model_confidence)
                            minority_boost = minority[current_pred] & low_confidence & (
                                support_cache_confidence >= float(support_cache_threshold)
                            )
                            reliable_mask = current_available & (tda_support | cache_support | minority_boost)
                        elif fusion_mode in {"reliability_weighted_mixture", "support_routed_reliability_mixture"}:
                            if fusion_mode == "support_routed_reliability_mixture":
                                tda_uncertainty = (1.0 - tda_confidence).clamp(min=0.0, max=1.0)
                                llm_margin = (current_confidence - tda_confidence).clamp(min=0.0, max=1.0)
                                minority = class_prior < (1.0 / max(num_classes, 1))
                                uncertainty_route = (
                                    tda_uncertainty
                                    * llm_margin
                                    * (tda_confidence <= float(support_cache_threshold)).float()
                                    * (llm_margin >= 0.15).float()
                                    * minority[current_pred].float()
                                )
                                reliable_mask = (
                                    current_available
                                    & (current_confidence >= float(threshold))
                                    & (tda_support | cache_support | (uncertainty_route > 0))
                                )
                            else:
                                reliable_mask = current_available & (current_confidence >= float(threshold))
                        else:
                            reliable_mask = current_available
                        llm_cache_agreement_rate = float(
                            (current_available & (current_pred == support_cache_pred)).float().sum().item()
                            / current_available.float().sum().clamp_min(1.0).item()
                        )
                        reliable_gate_coverage = float(reliable_mask.float().mean().item())
                    row = {
                        "k": int(config["k"]),
                        "alpha": float(config["alpha"]),
                        "temperature": float(config["temperature"]),
                        "confidence_threshold": float(config["confidence_threshold"]),
                        "base_confidence_threshold": base_confidence_threshold,
                        "adaptive_power": adaptive_power,
                        "cache_update_mode": cache_update_mode,
                        "prior_tau": float(config.get("prior_tau", 0.0)),
                        "llm_beta": float(beta_vector.mean().item()),
                        "llm_class_beta": [float(value) for value in beta_vector.tolist()],
                        "llm_source_beta": current_source_beta,
                        "llm_source_names": list(source_names) if source_names is not None else None,
                        "llm_confidence_threshold": float(threshold),
                        "reliable_gate_cache_confidence_threshold": float(support_cache_threshold),
                        "offline_llm_fallback_source": offline_llm_fallback_source,
                        "offline_llm_fusion_mode": fusion_mode,
                        "cache_logit_mode": mode,
                        "cache_similarity_mode": similarity_mode,
                        "reliable_gate_cache_mode": reliable_gate_cache_mode if support_cache_pred is not None else None,
                        "cache_coverage": cache_coverage_value(
                            cache_confidence,
                            confidence_threshold=float(config["confidence_threshold"]),
                            model_logits=outputs["logits"],
                            update_mode=cache_update_mode,
                            base_confidence_threshold=base_confidence_threshold,
                            adaptive_power=adaptive_power,
                        ),
                        "llm_parse_rate": current_parse_rate,
                        "llm_mean_confidence": current_mean_confidence,
                        "tda_mean_confidence": float(tda_confidence.mean().item()),
                        "llm_tda_agreement_rate": agreement_rate,
                        "llm_cache_agreement_rate": llm_cache_agreement_rate,
                        "reliable_gate_coverage": reliable_gate_coverage,
                        **metrics_for_logits(final_logits, labels),
                    }
                    rows.append(row)
    best = max(rows, key=lambda row: (row[selection_metric], row["f1_macro"], row["accuracy"]))
    return rows, best


def evaluate_offline_llm_tda_grid(
    outputs: dict,
    cache: dict,
    llm_probs: torch.Tensor,
    llm_confidence: torch.Tensor,
    k_values: list[int],
    alpha_values: list[float],
    temperature_values: list[float],
    confidence_threshold_values: list[float],
    base_confidence_threshold_values: list[float],
    adaptive_power_values: list[float],
    update_mode: str,
    prior_tau_values: list[float],
    scalar_beta_values: list[float],
    class_beta_vectors: list[list[float]],
    offline_confidence_threshold_values: list[float],
    support_cache_confidence_threshold_values: list[float],
    fusion_mode: str,
    mode: str,
    similarity_mode: str,
    trend_similarity_weight: float,
    selection_metric: str,
    source_names: list[str] | None = None,
    source_probs: torch.Tensor | None = None,
    source_available: torch.Tensor | None = None,
    source_confidence: torch.Tensor | None = None,
    source_beta_vectors: list[list[float]] | None = None,
    reliable_gate_cache_mode: str = "probs",
    offline_llm_fallback_source: str = "base",
) -> tuple[list[dict], dict]:
    rows = []
    cache_logit_cache: dict[tuple[int, float], tuple[torch.Tensor, torch.Tensor]] = {}
    for k in k_values:
        for temperature in temperature_values:
            cache_key = (int(k), float(temperature))
            if cache_key not in cache_logit_cache:
                num_classes = int(outputs["logits"].shape[-1])
                cache_logit_cache[cache_key] = cache_logits(
                    outputs,
                    cache,
                    num_classes=num_classes,
                    k=int(k),
                    temperature=float(temperature),
                    mode=mode,
                    similarity_mode=similarity_mode,
                    trend_similarity_weight=trend_similarity_weight,
                )
            cache_logit, cache_confidence = cache_logit_cache[cache_key]
            for alpha in alpha_values:
                for confidence_threshold in confidence_threshold_values:
                    for base_confidence_threshold in base_confidence_threshold_values:
                        for adaptive_power in adaptive_power_values:
                            for prior_tau in prior_tau_values:
                                config = {
                                    "k": int(k),
                                    "alpha": float(alpha),
                                    "temperature": float(temperature),
                                    "confidence_threshold": float(confidence_threshold),
                                    "base_confidence_threshold": float(base_confidence_threshold),
                                    "adaptive_power": float(adaptive_power),
                                    "cache_update_mode": update_mode,
                                    "prior_tau": float(prior_tau),
                                }
                                config_rows, _config_best = evaluate_offline_llm_grid(
                                    outputs,
                                    cache,
                                    llm_probs,
                                    llm_confidence,
                                    config,
                                    scalar_beta_values,
                                    class_beta_vectors,
                                    offline_confidence_threshold_values,
                                    support_cache_confidence_threshold_values,
                                    fusion_mode,
                                    mode,
                                    similarity_mode,
                                    trend_similarity_weight,
                                    selection_metric,
                                    source_names=source_names,
                                    source_probs=source_probs,
                                    source_available=source_available,
                                    source_confidence=source_confidence,
                                    source_beta_vectors=source_beta_vectors,
                                    precomputed_cache_logit=cache_logit,
                                    precomputed_cache_confidence=cache_confidence,
                                    reliable_gate_cache_mode=reliable_gate_cache_mode,
                                    offline_llm_fallback_source=offline_llm_fallback_source,
                                )
                                rows.extend(config_rows)
    best = max(rows, key=lambda row: (row[selection_metric], row["f1_macro"], row["accuracy"]))
    return rows, best


def tpt_logits_for_batch(
    model: FNSPIDStructuredModel,
    batch,
    device: torch.device,
    config: dict,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    x_price, evidence, events, labels = collate_to_device(batch, device)
    num_views = max(1, int(config["num_views"]))
    steps = max(0, int(config["steps"]))
    lr = float(config["lr"])
    confident_fraction = min(max(float(config["confident_fraction"]), 0.0), 1.0)
    adapter = config.get("adapter", args.tpt_adapter)

    with torch.no_grad():
        base_logits, _base_emb, gate_info, base_raw, _labels = encode_batch_with_modalities(model, x_price, evidence, events)
    gate_bias = None
    logit_bias = None
    prompt_vectors = None
    params = []
    if adapter in {"gate", "gate_logit"}:
        if gate_info is None or gate_info.get("weights") is None:
            raise ValueError("TPT gate adapter requires a gated model.")
        gate_bias = torch.zeros(gate_info["weights"].shape[1], device=device, requires_grad=True)
        params.append(gate_bias)
    if adapter in {"logit", "gate_logit"}:
        logit_bias = torch.zeros(base_logits.shape[-1], device=device, requires_grad=True)
        params.append(logit_bias)
    if adapter in {"prompt", "prompt_logit", "prompt_gate_logit"}:
        num_modalities = int(base_raw.shape[1])
        segment_dim = int(base_raw.shape[2])
        prompt_vectors = torch.zeros(num_modalities, segment_dim, device=device, requires_grad=True)
        params.append(prompt_vectors)
    if adapter == "prompt_logit" and logit_bias is None:
        logit_bias = torch.zeros(base_logits.shape[-1], device=device, requires_grad=True)
        params.append(logit_bias)
    if adapter == "prompt_gate_logit":
        if gate_bias is None:
            if gate_info is None or gate_info.get("weights") is None:
                raise ValueError("prompt_gate_logit requires a gated model.")
            gate_bias = torch.zeros(gate_info["weights"].shape[1], device=device, requires_grad=True)
            params.append(gate_bias)
        if logit_bias is None:
            logit_bias = torch.zeros(base_logits.shape[-1], device=device, requires_grad=True)
            params.append(logit_bias)
    if not params or steps == 0 or lr == 0:
        return base_logits.detach().cpu(), labels.detach().cpu(), {"selected_views": 0, "total_views": int(labels.numel())}

    optimizer = torch.optim.Adam(params, lr=lr)
    selected_total = 0
    total_views = 0
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        price_views = augment_price_batch(
            x_price,
            num_views,
            args.tpt_noise_std,
            args.tpt_scale_std,
            args.tpt_mask_ratio,
        )
        view_logits = []
        for view_idx in range(num_views):
            logits, _emb, _gate, _raw, _modality_labels = encode_batch_with_modalities(
                model,
                price_views[view_idx],
                evidence,
                events,
                gate_bias=gate_bias,
                logit_bias=logit_bias,
                prompt_vectors=prompt_vectors,
            )
            view_logits.append(logits)
        stacked = torch.cat(view_logits, dim=0)
        ent = entropy_from_logits(stacked)
        total_views += int(ent.numel())
        keep_n = max(1, int(round(ent.numel() * confident_fraction)))
        selected = torch.topk(-ent, k=keep_n).indices
        selected_total += int(keep_n)
        loss = ent[selected].mean()
        if args.tpt_reg_lambda > 0:
            reg = torch.zeros((), device=device)
            for param in params:
                reg = reg + param.square().mean()
            loss = loss + float(args.tpt_reg_lambda) * reg
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        final_logits, _emb, _gate, _raw, _modality_labels = encode_batch_with_modalities(
            model,
            x_price,
            evidence,
            events,
            gate_bias=gate_bias,
            logit_bias=logit_bias,
            prompt_vectors=prompt_vectors,
        )
    stats = {
        "selected_views": selected_total,
        "total_views": total_views,
        "mean_abs_gate_bias": float(gate_bias.detach().abs().mean().item()) if gate_bias is not None else 0.0,
        "mean_abs_logit_bias": float(logit_bias.detach().abs().mean().item()) if logit_bias is not None else 0.0,
        "mean_abs_prompt": float(prompt_vectors.detach().abs().mean().item()) if prompt_vectors is not None else 0.0,
    }
    return final_logits.detach().cpu(), labels.detach().cpu(), stats


def evaluate_tpt_config(
    model: FNSPIDStructuredModel,
    loader: DataLoader,
    device: torch.device,
    config: dict,
    args: argparse.Namespace,
) -> dict:
    logits, labels = [], []
    selected_views = 0
    total_views = 0
    gate_bias_values = []
    logit_bias_values = []
    prompt_values = []
    model.eval()
    for batch_idx, batch in enumerate(loader):
        if args.max_batches is not None and batch_idx >= args.max_batches:
            break
        batch_logits, batch_labels, stats = tpt_logits_for_batch(model, batch, device, config, args)
        logits.append(batch_logits)
        labels.append(batch_labels)
        selected_views += int(stats.get("selected_views", 0))
        total_views += int(stats.get("total_views", 0))
        gate_bias_values.append(float(stats.get("mean_abs_gate_bias", 0.0)))
        logit_bias_values.append(float(stats.get("mean_abs_logit_bias", 0.0)))
        prompt_values.append(float(stats.get("mean_abs_prompt", 0.0)))
    if not logits:
        raise RuntimeError("No batches evaluated for TPT.")
    all_logits = torch.cat(logits, dim=0)
    all_labels = torch.cat(labels, dim=0)
    row = {
        "steps": int(config["steps"]),
        "lr": float(config["lr"]),
        "confident_fraction": float(config["confident_fraction"]),
        "num_views": int(config["num_views"]),
        "adapter": config.get("adapter", args.tpt_adapter),
        "selected_view_fraction": float(selected_views / max(total_views, 1)),
        "mean_abs_gate_bias": float(np.mean(gate_bias_values)) if gate_bias_values else 0.0,
        "mean_abs_logit_bias": float(np.mean(logit_bias_values)) if logit_bias_values else 0.0,
        "mean_abs_prompt": float(np.mean(prompt_values)) if prompt_values else 0.0,
        **metrics_for_logits(all_logits, all_labels),
    }
    return row


def evaluate_tpt_grid(
    model: FNSPIDStructuredModel,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[list[dict], dict]:
    rows = []
    for steps in parse_ints(args.tpt_steps_values):
        for lr in parse_floats(args.tpt_lr_values):
            for confident_fraction in parse_floats(args.tpt_confident_fraction_values):
                for num_views in parse_ints(args.tpt_num_views_values):
                    config = {
                        "steps": int(steps),
                        "lr": float(lr),
                        "confident_fraction": float(confident_fraction),
                        "num_views": int(num_views),
                        "adapter": args.tpt_adapter,
                    }
                    rows.append(evaluate_tpt_config(model, loader, device, config, args))
    best = max(rows, key=lambda row: (row[args.selection_metric], row["f1_macro"], row["accuracy"]))
    return rows, best


def collect_cache(model, loaders: dict, splits: list[str], device: torch.device, args: argparse.Namespace) -> dict:
    cache_parts = []
    split_ranges = {}
    cursor = 0
    for split in splits:
        part = collect_outputs(model, loaders[split], device, args.max_batches)
        size = int(part["labels"].shape[0])
        split_ranges[split] = {"start": cursor, "end": cursor + size, "n": size}
        cursor += size
        cache_parts.append(part)
    cache = {
        "embeddings": torch.cat([part["embeddings"] for part in cache_parts], dim=0),
        "labels": torch.cat([part["labels"] for part in cache_parts], dim=0),
        "raw_segments": torch.cat([part["raw_segments"] for part in cache_parts], dim=0),
        "trend_signature": torch.cat([part["trend_signature"] for part in cache_parts], dim=0),
        "modality_labels": cache_parts[0].get("modality_labels"),
        "split_ranges": split_ranges,
        "sample_ids": [sample_id for part in cache_parts for sample_id in part["sample_ids"]],
        "tickers": [ticker for part in cache_parts for ticker in part["tickers"]],
    }
    if all("gate_weights" in part for part in cache_parts):
        cache["gate_weights"] = torch.cat([part["gate_weights"] for part in cache_parts], dim=0)
    return cache


def parse_splits(value: str, datasets: dict) -> list[str]:
    splits = [split.strip() for split in value.split(",") if split.strip()]
    invalid = [split for split in splits if split not in datasets]
    if invalid:
        raise ValueError(f"Unknown split(s): {invalid}")
    if not splits:
        raise ValueError("Expected at least one split.")
    return splits


def cache_max_batches(args: argparse.Namespace) -> int | None:
    return args.cache_max_batches if args.cache_max_batches is not None else args.max_batches


def tune_max_batches(args: argparse.Namespace) -> int | None:
    return args.tune_max_batches if args.tune_max_batches is not None else args.max_batches


def eval_max_batches(args: argparse.Namespace) -> int | None:
    return args.eval_max_batches if args.eval_max_batches is not None else args.max_batches


def require_single_value(values: list, name: str):
    if len(values) != 1:
        raise ValueError(
            f"{name} must contain exactly one value in the main test-time in-context protocol. "
            "Use --offline_llm_protocol tune_calibrated_diagnostic for tune/eval LLM fusion grids."
        )
    return values[0]


def tda_config_matches(row: dict, config: dict) -> bool:
    keys = (
        "k",
        "alpha",
        "temperature",
        "confidence_threshold",
        "base_confidence_threshold",
        "adaptive_power",
        "cache_update_mode",
        "prior_tau",
    )
    for key in keys:
        if key not in config:
            continue
        left = row.get(key)
        right = config.get(key)
        if isinstance(right, float):
            if abs(float(left) - float(right)) > 1e-8:
                return False
        else:
            if left != right:
                return False
    return True


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    run_dir = Path(args.run_dir)
    summary = load_train_summary(run_dir)
    dataset_name = args.timecap_dataset or summary.get("dataset")
    if dataset_name not in TIMECAP_DATASETS:
        raise ValueError(f"Unsupported TimeCAP dataset for cache TTA: {dataset_name!r}")

    model_cfg = summary.get("model", {})
    dataset_meta = timecap_dataset_metadata(dataset_name)
    class_names = tuple(summary.get("class_names") or dataset_meta["class_names"])
    num_classes = len(class_names)
    price_features = parse_price_features(
        ",".join(model_cfg.get("price_features", [])) if model_cfg.get("price_features") else "all",
        valid_features=dataset_meta["price_features"],
    )
    records, _timecap_meta = load_timecap_records(dataset_name, args.timecap_data_root)
    summary_bank, summary_dim, summary_info = load_summary_text_embedding_bank(
        args.summary_text_embedding_path if summary.get("summary_text_mode", "none") != "none" else None
    )
    model_args = model_args_from_summary(summary)
    if summary_dim:
        model_args.summary_text_embedding_dim = summary_dim
    event_context_bank, event_context_dim, event_context_info = event_context_bank_for_dataset(
        args.event_context_adapter_path
        if model_args.event_context_mode != "none" or summary.get("event_context_mode", "none") != "none"
        else None
    )
    if event_context_dim:
        model_args.event_context_dim = event_context_dim
    top_k = len(records[0]["evidence_state"]["evidence"])
    datasets = build_datasets(
        records,
        top_k,
        price_features,
        summary_text_embeddings=summary_bank,
        summary_text_dim=summary_dim,
        event_context_features=event_context_bank,
        event_context_dim=event_context_dim,
        class_names=class_names,
    )

    device = choose_device()
    model, loaded_args, checkpoint_path = load_model(
        run_dir,
        args.checkpoint,
        summary | {
            "class_names": list(class_names),
            "model": {
                **summary.get("model", {}),
                "summary_text_embedding_dim": model_args.summary_text_embedding_dim,
                "event_context_mode": model_args.event_context_mode,
                "event_context_dim": model_args.event_context_dim,
                "num_classes": num_classes,
            },
        },
        top_k=top_k,
        num_price_features=len(price_features),
        device=device,
    )
    del loaded_args

    loaders = {split: make_loader(dataset, args) for split, dataset in datasets.items()}
    main_incontext_protocol = args.method in {"tda_llm", "tda_llm_offline"} and args.offline_llm_protocol == "test_time"
    if main_incontext_protocol and args.eval_split != "test":
        raise ValueError(
            "Main test-time in-context TTA is fixed to the test split. "
            "Remove --eval_split or set --eval_split test. "
            "Use --offline_llm_protocol tune_calibrated_diagnostic for legacy non-test LLM diagnostics."
        )
    if args.method == "tpt":
        tune_grid, best_tune = evaluate_tpt_grid(model, loaders[args.tune_split], device, args)
        eval_base_outputs = collect_outputs(model, loaders[args.eval_split], device, args.max_batches)
        eval_base = metrics_for_logits(eval_base_outputs["logits"], eval_base_outputs["labels"].long())
        eval_base = {
            "steps": 0,
            "lr": 0.0,
            "confident_fraction": 0.0,
            "num_views": 1,
            "adapter": args.tpt_adapter,
            "selected_view_fraction": 0.0,
            "mean_abs_gate_bias": 0.0,
            "mean_abs_logit_bias": 0.0,
            **eval_base,
        }
        eval_best = evaluate_tpt_config(model, loaders[args.eval_split], device, best_tune, args)
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "tpt_entropy_minimization",
            "protocol_scope": "diagnostic",
            "unified_tta_ttt_protocol": {
                "version": "self_supervised_ttt_tpt_v1",
                "protocol_scope": "diagnostic",
                "base_stage": "fixed TimeCAP-style encoder logits and embeddings",
                "tda_stage": "none in this run",
                "incontext_stage": "disabled",
                "ttt_stage": "test-time entropy minimization over a lightweight adapter",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": None,
            },
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "model": summary.get("model", {}),
            "search": {
                "tpt_steps_values": parse_ints(args.tpt_steps_values),
                "tpt_lr_values": parse_floats(args.tpt_lr_values),
                "tpt_confident_fraction_values": parse_floats(args.tpt_confident_fraction_values),
                "tpt_num_views_values": parse_ints(args.tpt_num_views_values),
                "tpt_adapter": args.tpt_adapter,
                "tpt_noise_std": args.tpt_noise_std,
                "tpt_scale_std": args.tpt_scale_std,
                "tpt_mask_ratio": args.tpt_mask_ratio,
                "tpt_reg_lambda": args.tpt_reg_lambda,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
        }
        output = Path(args.output) if args.output else run_dir / "tpt_entropy_minimization.json"
        write_json(output, payload)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_best": eval_best,
                    "eval_delta": payload["eval_delta"],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    cache_splits = parse_splits(args.cache_splits, datasets)
    eval_cache_splits = parse_splits(args.eval_cache_splits or args.cache_splits, datasets)
    original_max_batches = args.max_batches
    args.max_batches = cache_max_batches(args)
    tune_cache = collect_cache(model, loaders, cache_splits, device, args)
    eval_cache = tune_cache if eval_cache_splits == cache_splits else collect_cache(model, loaders, eval_cache_splits, device, args)
    args.max_batches = original_max_batches
    tune_outputs = collect_outputs(model, loaders[args.tune_split], device, tune_max_batches(args))
    eval_output_split = "test" if main_incontext_protocol else args.eval_split
    eval_outputs = collect_outputs(model, loaders[eval_output_split], device, eval_max_batches(args))
    base_eval_metrics_before_evidence_context = metrics_for_logits(
        eval_outputs["logits"],
        eval_outputs["labels"].long(),
    )
    evidence_context_adapter = {
        "enabled": False,
        "reason": "disabled or non-main protocol",
    }
    test_metrics_before_tda_cache = base_eval_metrics_before_evidence_context
    if main_incontext_protocol and not args.disable_evidence_context_adapter:
        evidence_bank = load_unified_evidence_context_bank(args.evidence_context_feature_path, dataset_name)
        tune_outputs, eval_outputs, evidence_context_adapter, test_metrics_before_tda_cache = fit_evidence_context_adapter(
            tune_cache,
            tune_outputs,
            eval_outputs,
            evidence_bank,
            parse_floats(args.evidence_context_c_values),
            parse_floats(args.evidence_context_gate_values),
            args.selection_metric,
        )

    k_values = parse_ints(args.k_values)
    alpha_values = parse_floats(args.alpha_values)
    temperature_values = parse_floats(args.temperature_values)
    confidence_threshold_values = parse_floats(args.confidence_threshold_values)
    prior_tau_values = parse_floats(args.prior_tau_values)
    base_confidence_threshold_values = parse_floats(args.base_confidence_threshold_values)
    adaptive_power_values = parse_floats(args.adaptive_power_values)
    tune_exclude_self_start = None
    if args.tune_split in tune_cache.get("split_ranges", {}):
        tune_exclude_self_start = int(tune_cache["split_ranges"][args.tune_split]["start"])

    if args.method == "tda_event":
        if not str(dataset_name).startswith("finance_"):
            raise ValueError("--method tda_event is currently defined only for original TimeCAP finance datasets.")
        event_bank = load_event_context_bank(args.event_context_adapter_path)
        event_beta_values = parse_floats(args.event_context_beta_values)
        event_confidence_threshold_values = parse_floats(args.event_context_confidence_threshold_values)
        support_cache_confidence_threshold_values = (
            parse_floats(args.reliable_gate_cache_confidence_threshold_values)
            if args.reliable_gate_cache_confidence_threshold_values
            else list(event_confidence_threshold_values)
        )
        tune_event_probs, tune_event_coverage, tune_event_confidence, tune_event_rows = event_context_probs(
            tune_outputs,
            event_bank,
            num_classes=int(tune_outputs["logits"].shape[-1]),
        )
        eval_event_probs, eval_event_coverage, eval_event_confidence, eval_event_rows = event_context_probs(
            eval_outputs,
            event_bank,
            num_classes=int(eval_outputs["logits"].shape[-1]),
        )
        tune_grid_raw, best_tune_raw = evaluate_offline_llm_tda_grid(
            tune_outputs,
            tune_cache,
            tune_event_probs,
            tune_event_confidence,
            k_values,
            alpha_values,
            temperature_values,
            confidence_threshold_values,
            base_confidence_threshold_values,
            adaptive_power_values,
            args.cache_update_mode,
            prior_tau_values,
            event_beta_values,
            [],
            event_confidence_threshold_values,
            support_cache_confidence_threshold_values,
            args.event_context_fusion_mode,
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
            args.selection_metric,
            reliable_gate_cache_mode=args.reliable_gate_cache_mode,
            offline_llm_fallback_source=args.event_context_fallback_source,
        )
        best_tune_raw = select_with_base_guard(
            tune_grid_raw,
            args.selection_metric,
            args.selection_min_delta,
            beta_key="llm_beta",
        )
        eval_grid_raw, eval_best_by_test_raw = evaluate_offline_llm_tda_grid(
            eval_outputs,
            eval_cache,
            eval_event_probs,
            eval_event_confidence,
            k_values,
            alpha_values,
            temperature_values,
            confidence_threshold_values,
            base_confidence_threshold_values,
            adaptive_power_values,
            args.cache_update_mode,
            prior_tau_values,
            event_beta_values,
            [],
            event_confidence_threshold_values,
            support_cache_confidence_threshold_values,
            args.event_context_fusion_mode,
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
            args.selection_metric,
            reliable_gate_cache_mode=args.reliable_gate_cache_mode,
            offline_llm_fallback_source=args.event_context_fallback_source,
        )
        eval_base = evaluate_fixed(
            eval_outputs,
            eval_cache,
            {"k": 0, "alpha": 0.0, "temperature": 0.0},
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
            args.cache_update_mode,
        )
        eval_best_raw = next(
            (
                row for row in eval_grid_raw
                if row.get("k") == best_tune_raw.get("k")
                and row.get("alpha") == best_tune_raw.get("alpha")
                and row.get("temperature") == best_tune_raw.get("temperature")
                and row.get("confidence_threshold") == best_tune_raw.get("confidence_threshold")
                and row.get("base_confidence_threshold") == best_tune_raw.get("base_confidence_threshold")
                and row.get("adaptive_power") == best_tune_raw.get("adaptive_power")
                and row.get("cache_update_mode") == best_tune_raw.get("cache_update_mode")
                and row.get("prior_tau") == best_tune_raw.get("prior_tau")
                and row.get("llm_class_beta") == best_tune_raw.get("llm_class_beta")
                and row.get("llm_confidence_threshold") == best_tune_raw.get("llm_confidence_threshold")
                and row.get("reliable_gate_cache_confidence_threshold")
                == best_tune_raw.get("reliable_gate_cache_confidence_threshold")
                and row.get("offline_llm_fallback_source") == best_tune_raw.get("offline_llm_fallback_source")
                and row.get("offline_llm_fusion_mode") == best_tune_raw.get("offline_llm_fusion_mode")
            ),
            eval_best_by_test_raw,
        )
        tune_grid = rename_event_context_rows(tune_grid_raw)
        eval_grid = rename_event_context_rows(eval_grid_raw)
        best_tune = rename_event_context_row(best_tune_raw)
        eval_best = rename_event_context_row(eval_best_raw)
        eval_best_by_test = rename_event_context_row(eval_best_by_test_raw)
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "tda_event_context_adapter",
            "protocol_scope": "diagnostic",
            "unified_tta_ttt_protocol": {
                "version": "deterministic_event_context_tta_v1",
                "protocol_scope": "diagnostic",
                "base_stage": "fixed TimeCAP-style encoder logits and embeddings",
                "tda_stage": "validation/tune selects non-LLM historical cache configuration",
                "event_context_stage": "deterministic finance event-context evidence is fused without LLM calls",
                "incontext_stage": "disabled",
                "ttt_stage": "none in this run; no gradient update is applied at test time",
                "llm_training_usage": "none",
                "validation_llm_usage": "none",
                "incontext_split": None,
            },
            "cache_splits": cache_splits,
            "eval_cache_splits": eval_cache_splits,
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "event_context_adapter": {
                "path": str(Path(args.event_context_adapter_path)),
                "data_scope": "original_timecap_finance_only",
                "llm_usage": "none_at_tta_runtime",
                "loaded_tokens": int(len(event_bank["sample_ids"])),
                "feature_dim": int(len(event_bank["feature_names"])),
                "fusion_mode": args.event_context_fusion_mode,
                "fallback_source": args.event_context_fallback_source,
                "beta_values": event_beta_values,
                "confidence_threshold_values": event_confidence_threshold_values,
                "tune_coverage": float(tune_event_coverage.mean().item()),
                "eval_coverage": float(eval_event_coverage.mean().item()),
            },
            "model": summary.get("model", {}),
            "cache": {
                "tune_n": int(tune_cache["labels"].shape[0]),
                "tune_label_counts": label_counts(tune_cache["labels"], num_classes),
                "eval_n": int(eval_cache["labels"].shape[0]),
                "eval_label_counts": label_counts(eval_cache["labels"], num_classes),
                "tune_split_ranges": tune_cache.get("split_ranges", {}),
                "eval_split_ranges": eval_cache.get("split_ranges", {}),
                "tune_exclude_self_start": tune_exclude_self_start,
            },
            "search": {
                "k_values": k_values,
                "alpha_values": alpha_values,
                "temperature_values": temperature_values,
                "confidence_threshold_values": confidence_threshold_values,
                "base_confidence_threshold_values": base_confidence_threshold_values,
                "adaptive_power_values": adaptive_power_values,
                "cache_update_mode": args.cache_update_mode,
                "prior_tau_values": prior_tau_values,
                "event_context_beta_values": event_beta_values,
                "event_context_confidence_threshold_values": event_confidence_threshold_values,
                "reliable_gate_cache_mode": args.reliable_gate_cache_mode,
                "reliable_gate_cache_confidence_threshold_values": support_cache_confidence_threshold_values,
                "cache_logit_mode": args.cache_logit_mode,
                "cache_similarity_mode": args.cache_similarity_mode,
                "trend_similarity_weight": args.trend_similarity_weight,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_best_by_test": eval_best_by_test,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
            "eval_grid": eval_grid,
        }
        output = Path(args.output) if args.output else run_dir / "cache_tta_event_context.json"
        write_json(output, payload)
        trace_root = output.parent
        write_jsonl(trace_root / f"event_context_{args.tune_split}.jsonl", tune_event_rows)
        write_jsonl(trace_root / f"event_context_{args.eval_split}.jsonl", eval_event_rows)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_best": eval_best,
                    "eval_delta": payload["eval_delta"],
                    "event_context_files": [
                        str(trace_root / f"event_context_{args.tune_split}.jsonl"),
                        str(trace_root / f"event_context_{args.eval_split}.jsonl"),
                    ],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    if args.method == "tda_llm_offline":
        if args.offline_llm_protocol == "test_time":
            if args.offline_llm_fusion_mode == "meta_reliability_gate":
                raise ValueError(
                    "meta_reliability_gate trains a reliability gate on tune LLM predictions, "
                    "so it is available only with --offline_llm_protocol tune_calibrated_diagnostic."
                )
            test_outputs = eval_outputs if args.eval_split == "test" else collect_outputs(
                model,
                loaders["test"],
                device,
                eval_max_batches(args),
            )
            tune_grid, best_tda_tune = evaluate_grid(
                tune_outputs,
                tune_cache,
                k_values,
                alpha_values,
                temperature_values,
                confidence_threshold_values,
                prior_tau_values,
                base_confidence_threshold_values,
                adaptive_power_values,
                args.cache_update_mode,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.selection_metric,
                args.selection_min_delta,
                exclude_self_start=tune_exclude_self_start,
            )
            test_base_metrics = evaluate_fixed(
                test_outputs,
                eval_cache,
                {"k": 0, "alpha": 0.0, "temperature": 0.0, "prior_tau": 0.0},
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.cache_update_mode,
            )
            test_tda_metrics = evaluate_fixed(
                test_outputs,
                eval_cache,
                best_tda_tune,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                str(best_tda_tune.get("cache_update_mode", args.cache_update_mode)),
            )
            offline_banks = load_offline_llm_prediction_banks(
                args.timecap_data_root,
                source=args.offline_llm_source,
                incontext_k=args.offline_llm_incontext_k,
            )
            source_names = list(offline_banks)

            llm_beta_values = parse_floats(args.llm_beta_values)
            class_beta_vectors = parse_class_beta_vectors(args.offline_llm_class_beta_values, num_classes)
            if class_beta_vectors:
                if len(class_beta_vectors) != 1:
                    raise ValueError(
                        "--offline_llm_class_beta_values must contain exactly one vector in the main "
                        "test-time in-context protocol."
                    )
                scalar_beta_values: list[float] = []
            else:
                scalar_beta_values = [
                    float(require_single_value(llm_beta_values, "--llm_beta_values"))
                ]
            source_beta_vectors = parse_source_beta_vectors(
                args.offline_llm_source_beta_values,
                len(source_names),
            )
            if len(source_beta_vectors) > 1:
                raise ValueError(
                    "--offline_llm_source_beta_values must contain at most one vector in the main "
                    "test-time in-context protocol."
                )
            offline_confidence_threshold_values = [
                float(
                    require_single_value(
                        parse_floats(args.offline_llm_confidence_threshold_values),
                        "--offline_llm_confidence_threshold_values",
                    )
                )
            ]
            support_cache_confidence_threshold_values = (
                [
                    float(
                        require_single_value(
                            parse_floats(args.reliable_gate_cache_confidence_threshold_values),
                            "--reliable_gate_cache_confidence_threshold_values",
                        )
                    )
                ]
                if args.reliable_gate_cache_confidence_threshold_values
                else list(offline_confidence_threshold_values)
            )
            source_names, test_source_probs, test_source_available, test_source_confidence, _ = offline_llm_source_probs(
                test_outputs,
                offline_banks,
                num_classes=int(test_outputs["logits"].shape[-1]),
            )
            test_llm_probs, test_llm_coverage, test_llm_confidence, test_llm_rows = offline_llm_vote_probs(
                test_outputs,
                offline_banks,
                num_classes=int(test_outputs["logits"].shape[-1]),
            )
            test_llm_probs, test_llm_confidence = smooth_offline_llm_bundle(
                test_llm_probs,
                test_llm_confidence,
                args.offline_llm_label_confidence,
            )
            if args.offline_llm_label_confidence < 1.0:
                test_source_probs = smooth_offline_llm_probs(test_source_probs, args.offline_llm_label_confidence)
                test_source_confidence = torch.where(
                    test_source_available,
                    torch.max(test_source_probs, dim=-1).values,
                    torch.zeros_like(test_source_confidence),
                )

            test_grid, test_best = evaluate_offline_llm_tda_grid(
                test_outputs,
                eval_cache,
                test_llm_probs,
                test_llm_confidence,
                [int(best_tda_tune.get("k", 0))],
                [float(best_tda_tune.get("alpha", 0.0))],
                [float(best_tda_tune.get("temperature", 0.0))],
                [float(best_tda_tune.get("confidence_threshold", 0.0))],
                [float(best_tda_tune.get("base_confidence_threshold", 1.0))],
                [float(best_tda_tune.get("adaptive_power", 1.0))],
                str(best_tda_tune.get("cache_update_mode", args.cache_update_mode)),
                [float(best_tda_tune.get("prior_tau", 0.0))],
                scalar_beta_values,
                class_beta_vectors,
                offline_confidence_threshold_values,
                support_cache_confidence_threshold_values,
                args.offline_llm_fusion_mode,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.selection_metric,
                source_names=source_names,
                source_probs=test_source_probs,
                source_available=test_source_available,
                source_confidence=test_source_confidence,
                source_beta_vectors=source_beta_vectors,
                reliable_gate_cache_mode=args.reliable_gate_cache_mode,
                offline_llm_fallback_source=args.offline_llm_fallback_source,
            )
            test_time_incontext_tta = {
                "enabled": True,
                "protocol": "test_time",
                "protocol_scope": "main",
                "split": "test",
                "source": args.offline_llm_source,
                "sources": list(offline_banks),
                "fusion_mode": args.offline_llm_fusion_mode,
                "incontext_k": int(args.offline_llm_incontext_k),
                "loaded_predictions": {source: int(len(bank)) for source, bank in offline_banks.items()},
                "label_confidence": float(args.offline_llm_label_confidence),
                "fixed_beta_values": scalar_beta_values,
                "fixed_class_beta_values": class_beta_vectors,
                "fixed_source_beta_values": source_beta_vectors,
                "fixed_confidence_threshold": float(offline_confidence_threshold_values[0]),
                "fixed_support_cache_confidence_threshold": float(support_cache_confidence_threshold_values[0]),
                "fallback_source": args.offline_llm_fallback_source,
                "reliable_gate_cache_mode": args.reliable_gate_cache_mode,
                "test_coverage": float(test_llm_coverage.mean().item()),
                "test_mean_confidence": float(test_llm_confidence[test_llm_coverage > 0].mean().item())
                if bool((test_llm_coverage > 0).any())
                else 0.0,
                "llm_selection_usage": "none; LLM/in-context predictions are not loaded for tune/val",
            }
            payload = {
                "dataset": dataset_name,
                "run_dir": str(run_dir),
                "checkpoint": str(checkpoint_path),
                "method": "test_time_incontext_tta",
                "protocol_scope": "main",
                "unified_tta_ttt_protocol": {
                    "version": "test_time_incontext_tta_v2",
                    "protocol_scope": "main",
                    "base_stage": "fixed TimeCAP-style encoder logits and embeddings",
                    "evidence_context_stage": (
                        "post-hoc deterministic evidence-context expert is trained on train labels "
                        "and mixed with base logits by validation selection before TDA/cache"
                    ),
                    "tda_stage": "validation/tune selects non-LLM historical cache configuration",
                    "incontext_stage": "offline in-context predictions are loaded and fused on the test split only",
                    "ttt_stage": "none in this run; no gradient update is applied at test time",
                    "llm_training_usage": "none",
                    "validation_llm_usage": "none",
                    "incontext_split": "test",
                },
                "cache_splits": cache_splits,
                "test_cache_splits": eval_cache_splits,
                "tune_split": args.tune_split,
                "test_split": "test",
                "selection_metric": args.selection_metric,
                "summary_text_embeddings": summary_info,
                "model": summary.get("model", {}),
                "cache": {
                    "tune_n": int(tune_cache["labels"].shape[0]),
                    "tune_label_counts": label_counts(tune_cache["labels"], num_classes),
                    "test_cache_n": int(eval_cache["labels"].shape[0]),
                    "test_cache_label_counts": label_counts(eval_cache["labels"], num_classes),
                    "tune_split_ranges": tune_cache.get("split_ranges", {}),
                    "test_cache_split_ranges": eval_cache.get("split_ranges", {}),
                    "tune_exclude_self_start": tune_exclude_self_start,
                },
                "search": {
                    "k_values": k_values,
                    "alpha_values": alpha_values,
                    "temperature_values": temperature_values,
                    "confidence_threshold_values": confidence_threshold_values,
                    "base_confidence_threshold_values": base_confidence_threshold_values,
                    "adaptive_power_values": adaptive_power_values,
                    "cache_update_mode": args.cache_update_mode,
                    "prior_tau_values": prior_tau_values,
                    "selection_min_delta": args.selection_min_delta,
                    "offline_llm_protocol": args.offline_llm_protocol,
                    "offline_llm_fusion_mode": args.offline_llm_fusion_mode,
                    "offline_llm_label_confidence": float(args.offline_llm_label_confidence),
                    "offline_llm_confidence_threshold_values": offline_confidence_threshold_values,
                    "reliable_gate_cache_confidence_threshold_values": support_cache_confidence_threshold_values,
                    "offline_llm_fallback_source": args.offline_llm_fallback_source,
                    "reliable_gate_cache_mode": args.reliable_gate_cache_mode,
                    "cache_logit_mode": args.cache_logit_mode,
                    "cache_similarity_mode": args.cache_similarity_mode,
                    "trend_similarity_weight": args.trend_similarity_weight,
                },
                "offline_llm": test_time_incontext_tta,
                "test_time_incontext_tta": test_time_incontext_tta,
                "evidence_context_adapter": evidence_context_adapter,
                "best_tune": best_tda_tune,
                "best_tda_tune": best_tda_tune,
                "base_test_metrics_before_evidence_context": base_eval_metrics_before_evidence_context,
                "test_metrics_before_tda_cache": test_metrics_before_tda_cache,
                "base_test_metrics_before_incontext_tta": test_base_metrics,
                "test_tda_metrics_before_incontext_tta": test_tda_metrics,
                "test_metrics": test_best,
                "test_delta": {
                    key: float(test_best[key] - test_base_metrics[key])
                    for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                    if key in test_best and key in test_base_metrics
                },
                "test_tda_delta": {
                    key: float(test_tda_metrics[key] - test_base_metrics[key])
                    for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                    if key in test_tda_metrics and key in test_base_metrics
                },
                "tune_grid": tune_grid,
                "test_grid": test_grid,
            }
            output = Path(args.output) if args.output else run_dir / f"cache_tta_llm_offline_{args.offline_llm_source}.json"
            write_json(output, payload)
            trace_root = output.parent
            test_trace = trace_root / f"offline_llm_{args.offline_llm_source}_test.jsonl"
            write_jsonl(test_trace, test_llm_rows)
            print(
                json.dumps(
                    {
                        "saved": str(output),
                        "protocol_scope": "main",
                        "best_tda_tune": best_tda_tune,
                        "base_test_metrics_before_incontext_tta": test_base_metrics,
                        "test_tda_metrics_before_incontext_tta": test_tda_metrics,
                        "test_metrics": test_best,
                        "test_time_incontext_tta": test_time_incontext_tta,
                        "offline_llm_trace": str(test_trace),
                    },
                    ensure_ascii=True,
                    allow_nan=True,
                    indent=2,
                )
            )
            return

        llm_beta_values = parse_floats(args.llm_beta_values)
        offline_banks = load_offline_llm_prediction_banks(
            args.timecap_data_root,
            source=args.offline_llm_source,
            incontext_k=args.offline_llm_incontext_k,
        )
        source_names, tune_source_probs, tune_source_available, tune_source_confidence, _ = offline_llm_source_probs(
            tune_outputs,
            offline_banks,
            num_classes=int(tune_outputs["logits"].shape[-1]),
        )
        eval_source_names, eval_source_probs, eval_source_available, eval_source_confidence, _ = offline_llm_source_probs(
            eval_outputs,
            offline_banks,
            num_classes=int(eval_outputs["logits"].shape[-1]),
        )
        diagnostic_tune_incontext_probs, diagnostic_tune_incontext_coverage, diagnostic_tune_incontext_confidence, diagnostic_tune_incontext_rows = offline_llm_vote_probs(
            tune_outputs,
            offline_banks,
            num_classes=int(tune_outputs["logits"].shape[-1]),
        )
        eval_llm_probs, eval_llm_coverage, eval_llm_confidence, eval_llm_rows = offline_llm_vote_probs(
            eval_outputs,
            offline_banks,
            num_classes=int(eval_outputs["logits"].shape[-1]),
        )
        diagnostic_tune_incontext_probs, diagnostic_tune_incontext_confidence = smooth_offline_llm_bundle(
            diagnostic_tune_incontext_probs,
            diagnostic_tune_incontext_confidence,
            args.offline_llm_label_confidence,
        )
        eval_llm_probs, eval_llm_confidence = smooth_offline_llm_bundle(
            eval_llm_probs,
            eval_llm_confidence,
            args.offline_llm_label_confidence,
        )
        if args.offline_llm_label_confidence < 1.0 and tune_source_probs is not None:
            tune_source_probs = smooth_offline_llm_probs(tune_source_probs, args.offline_llm_label_confidence)
            eval_source_probs = smooth_offline_llm_probs(eval_source_probs, args.offline_llm_label_confidence)
            tune_source_confidence = torch.where(
                tune_source_available,
                torch.max(tune_source_probs, dim=-1).values,
                torch.zeros_like(tune_source_confidence),
            )
            eval_source_confidence = torch.where(
                eval_source_available,
                torch.max(eval_source_probs, dim=-1).values,
                torch.zeros_like(eval_source_confidence),
            )
        num_classes = int(tune_outputs["logits"].shape[-1])
        class_beta_vectors = parse_class_beta_vectors(args.offline_llm_class_beta_values, num_classes)
        source_beta_vectors = parse_source_beta_vectors(args.offline_llm_source_beta_values, len(source_names))
        offline_confidence_threshold_values = parse_floats(args.offline_llm_confidence_threshold_values)
        support_cache_confidence_threshold_values = (
            parse_floats(args.reliable_gate_cache_confidence_threshold_values)
            if args.reliable_gate_cache_confidence_threshold_values
            else list(offline_confidence_threshold_values)
        )
        if args.offline_llm_fusion_mode == "meta_reliability_gate":
            if args.offline_llm_source == "all":
                source_beta = (
                    torch.tensor(source_beta_vectors[0], dtype=torch.float32)
                    if source_beta_vectors
                    else torch.ones(len(source_names), dtype=torch.float32)
                )
                diagnostic_tune_incontext_probs, _diagnostic_tune_incontext_coverage, diagnostic_tune_incontext_confidence = aggregate_offline_llm_sources(
                    tune_source_probs,
                    tune_source_available,
                    tune_source_confidence,
                    source_beta,
                )
                eval_llm_probs, _eval_llm_coverage, eval_llm_confidence = aggregate_offline_llm_sources(
                    eval_source_probs,
                    eval_source_available,
                    eval_source_confidence,
                    source_beta,
                )
            if len(k_values) != 1 or len(alpha_values) != 1 or len(temperature_values) != 1 or len(confidence_threshold_values) != 1 or len(prior_tau_values) != 1:
                raise ValueError("meta_reliability_gate expects single fixed TDA/cache values.")
            if len(offline_confidence_threshold_values) != 1:
                raise ValueError("meta_reliability_gate expects a single offline LLM confidence threshold.")
            config = {
                "k": int(k_values[0]),
                "alpha": float(alpha_values[0]),
                "temperature": float(temperature_values[0]),
                "confidence_threshold": float(confidence_threshold_values[0]),
                "prior_tau": float(prior_tau_values[0]),
            }
            tune_grid, best_tune, eval_grid, eval_best_by_test = evaluate_meta_reliability_gate(
                tune_outputs,
                tune_cache,
                eval_outputs,
                eval_cache,
                diagnostic_tune_incontext_probs,
                torch.where(
                    diagnostic_tune_incontext_confidence >= float(offline_confidence_threshold_values[0]),
                    diagnostic_tune_incontext_confidence,
                    torch.zeros_like(diagnostic_tune_incontext_confidence),
                ),
                eval_llm_probs,
                torch.where(
                    eval_llm_confidence >= float(offline_confidence_threshold_values[0]),
                    eval_llm_confidence,
                    torch.zeros_like(eval_llm_confidence),
                ),
                config,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.reliable_gate_cache_mode,
                args.meta_gate_steps,
                args.meta_gate_lr,
                args.meta_gate_l2,
                args.meta_gate_init_bias,
                args.meta_gate_min_train_available,
            )
        else:
            tune_grid, best_tune = evaluate_offline_llm_tda_grid(
                tune_outputs,
                tune_cache,
                diagnostic_tune_incontext_probs,
                diagnostic_tune_incontext_confidence,
                k_values,
                alpha_values,
                temperature_values,
                confidence_threshold_values,
                base_confidence_threshold_values,
                adaptive_power_values,
                args.cache_update_mode,
                prior_tau_values,
                llm_beta_values,
                class_beta_vectors,
                offline_confidence_threshold_values,
                support_cache_confidence_threshold_values,
                args.offline_llm_fusion_mode,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.selection_metric,
                source_names=source_names,
                source_probs=tune_source_probs,
                source_available=tune_source_available,
                source_confidence=tune_source_confidence,
                source_beta_vectors=source_beta_vectors,
                reliable_gate_cache_mode=args.reliable_gate_cache_mode,
                offline_llm_fallback_source=args.offline_llm_fallback_source,
            )
            eval_grid, eval_best_by_test = evaluate_offline_llm_tda_grid(
                eval_outputs,
                eval_cache,
                eval_llm_probs,
                eval_llm_confidence,
                k_values,
                alpha_values,
                temperature_values,
                confidence_threshold_values,
                base_confidence_threshold_values,
                adaptive_power_values,
                args.cache_update_mode,
                prior_tau_values,
                llm_beta_values,
                class_beta_vectors,
                offline_confidence_threshold_values,
                support_cache_confidence_threshold_values,
                args.offline_llm_fusion_mode,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.selection_metric,
                source_names=eval_source_names,
                source_probs=eval_source_probs,
                source_available=eval_source_available,
                source_confidence=eval_source_confidence,
                source_beta_vectors=source_beta_vectors,
                reliable_gate_cache_mode=args.reliable_gate_cache_mode,
                offline_llm_fallback_source=args.offline_llm_fallback_source,
            )
        eval_base = evaluate_tda_llm_fixed(
            eval_outputs,
            eval_cache,
            torch.zeros_like(eval_llm_probs),
            {
                "k": k_values[0],
                "alpha": 0.0,
                "temperature": temperature_values[0],
                "confidence_threshold": 0.0,
                "prior_tau": 0.0,
                "llm_beta": 0.0,
            },
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
        )
        eval_best = next(
            (
                row for row in eval_grid
                if row.get("k") == best_tune.get("k")
                and row.get("alpha") == best_tune.get("alpha")
                and row.get("temperature") == best_tune.get("temperature")
                and row.get("confidence_threshold") == best_tune.get("confidence_threshold")
                and row.get("base_confidence_threshold") == best_tune.get("base_confidence_threshold")
                and row.get("adaptive_power") == best_tune.get("adaptive_power")
                and row.get("cache_update_mode") == best_tune.get("cache_update_mode")
                and row.get("prior_tau") == best_tune.get("prior_tau")
                and row.get("llm_class_beta") == best_tune.get("llm_class_beta")
                and row.get("llm_source_beta") == best_tune.get("llm_source_beta")
                and row.get("llm_confidence_threshold") == best_tune.get("llm_confidence_threshold")
                and row.get("reliable_gate_cache_confidence_threshold") == best_tune.get("reliable_gate_cache_confidence_threshold")
                and row.get("offline_llm_fallback_source") == best_tune.get("offline_llm_fallback_source")
            ),
            eval_best_by_test,
        )
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "tda_llm_offline_fusion",
            "protocol_scope": "diagnostic",
            "cache_splits": cache_splits,
            "eval_cache_splits": eval_cache_splits,
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "offline_llm": {
                "protocol": "tune_calibrated_diagnostic",
                "protocol_scope": "diagnostic",
                "source": args.offline_llm_source,
                "sources": list(offline_banks),
                "fusion_mode": args.offline_llm_fusion_mode,
                "incontext_k": int(args.offline_llm_incontext_k),
                "loaded_predictions": {source: int(len(bank)) for source, bank in offline_banks.items()},
                "beta_values": llm_beta_values,
                "class_beta_values": class_beta_vectors,
                "source_beta_values": source_beta_vectors,
                "confidence_threshold_values": offline_confidence_threshold_values,
                "reliable_gate_cache_confidence_threshold_values": support_cache_confidence_threshold_values,
                "label_confidence": float(args.offline_llm_label_confidence),
                "reliable_gate_cache_mode": args.reliable_gate_cache_mode,
                "fallback_source": args.offline_llm_fallback_source,
            },
            "model": summary.get("model", {}),
            "cache": {
                "tune_n": int(tune_cache["labels"].shape[0]),
                "tune_label_counts": label_counts(tune_cache["labels"], num_classes),
                "eval_n": int(eval_cache["labels"].shape[0]),
                "eval_label_counts": label_counts(eval_cache["labels"], num_classes),
                "tune_split_ranges": tune_cache.get("split_ranges", {}),
                "eval_split_ranges": eval_cache.get("split_ranges", {}),
                "tune_exclude_self_start": tune_exclude_self_start,
            },
            "search": {
                "k_values": k_values,
                "alpha_values": alpha_values,
                "temperature_values": temperature_values,
                "confidence_threshold_values": confidence_threshold_values,
                "base_confidence_threshold_values": base_confidence_threshold_values,
                "adaptive_power_values": adaptive_power_values,
                "cache_update_mode": args.cache_update_mode,
                "prior_tau_values": prior_tau_values,
                "offline_llm_protocol": args.offline_llm_protocol,
                "llm_beta_values": llm_beta_values,
                "offline_llm_fusion_mode": args.offline_llm_fusion_mode,
                "offline_llm_label_confidence": float(args.offline_llm_label_confidence),
                "reliable_gate_cache_mode": args.reliable_gate_cache_mode,
                "reliable_gate_cache_confidence_threshold_values": support_cache_confidence_threshold_values,
                "offline_llm_fallback_source": args.offline_llm_fallback_source,
                "meta_gate_steps": int(args.meta_gate_steps),
                "meta_gate_lr": float(args.meta_gate_lr),
                "meta_gate_l2": float(args.meta_gate_l2),
                "meta_gate_init_bias": float(args.meta_gate_init_bias),
                "meta_gate_min_train_available": int(args.meta_gate_min_train_available),
                "cache_logit_mode": args.cache_logit_mode,
                "cache_similarity_mode": args.cache_similarity_mode,
                "trend_similarity_weight": args.trend_similarity_weight,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_best_by_test": eval_best_by_test,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
            "eval_grid": eval_grid,
        }
        output = Path(args.output) if args.output else run_dir / f"cache_tta_llm_offline_{args.offline_llm_source}.json"
        write_json(output, payload)
        trace_root = output.parent
        diagnostic_tune_trace = trace_root / f"diagnostic_llm_{args.offline_llm_source}_{args.tune_split}.jsonl"
        diagnostic_eval_trace = trace_root / f"diagnostic_llm_{args.offline_llm_source}_{args.eval_split}.jsonl"
        write_jsonl(diagnostic_tune_trace, diagnostic_tune_incontext_rows)
        write_jsonl(diagnostic_eval_trace, eval_llm_rows)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "protocol_scope": "diagnostic",
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_best": eval_best,
                    "eval_delta": payload["eval_delta"],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    if args.method == "tda_llm":
        env_candidates = []
        custom_env = os.getenv("TIMECAP_ENV_FILE")
        if custom_env:
            env_candidates.append(Path(custom_env))
        env_candidates.extend([Path.cwd() / ".env", REPO_ROOT / ".env"])
        load_env_files(env_candidates)

        llm_beta_values = parse_floats(args.llm_beta_values)
        raw_summary_bank = load_timecap_summary_text_bank(
            args.timecap_data_root,
            datasets=(dataset_name,),
            max_chars=args.llm_summary_chars,
        )
        records_by_id = {str(record["sample_id"]): record for record in records}
        llm_base_url = args.llm_base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        llm_model = args.llm_model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        llm_api_key = args.llm_api_key or os.getenv(args.llm_api_key_env, "")
        if not args.llm_dry_run and not llm_api_key:
            raise RuntimeError(f"Missing API key. Set {args.llm_api_key_env} or pass --llm-api-key.")

        if args.offline_llm_protocol == "test_time":
            test_outputs = eval_outputs if args.eval_split == "test" else collect_outputs(
                model,
                loaders["test"],
                device,
                eval_max_batches(args),
            )
            tune_grid, best_tda_tune = evaluate_grid(
                tune_outputs,
                tune_cache,
                k_values,
                alpha_values,
                temperature_values,
                confidence_threshold_values,
                prior_tau_values,
                base_confidence_threshold_values,
                adaptive_power_values,
                args.cache_update_mode,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.selection_metric,
                args.selection_min_delta,
                exclude_self_start=tune_exclude_self_start,
            )
            test_base_metrics = evaluate_fixed(
                test_outputs,
                eval_cache,
                {"k": 0, "alpha": 0.0, "temperature": 0.0, "prior_tau": 0.0},
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                args.cache_update_mode,
            )
            test_tda_metrics = evaluate_fixed(
                test_outputs,
                eval_cache,
                best_tda_tune,
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
                str(best_tda_tune.get("cache_update_mode", args.cache_update_mode)),
            )
            fixed_llm_beta = float(require_single_value(parse_floats(args.llm_beta_values), "--llm_beta_values"))
            test_llm_logits, test_llm_rows = llm_onehot_logits(
                test_outputs,
                eval_cache,
                {},
                records_by_id,
                raw_summary_bank,
                args,
                class_names,
                llm_base_url,
                llm_api_key,
                llm_model,
                dataset_name,
                exclude_self_start=None,
            )
            test_metrics = evaluate_tda_llm_fixed(
                test_outputs,
                eval_cache,
                test_llm_logits,
                {
                    **best_tda_tune,
                    "llm_beta": fixed_llm_beta,
                },
                args.cache_logit_mode,
                args.cache_similarity_mode,
                args.trend_similarity_weight,
            )
            test_time_incontext_tta = {
                "enabled": True,
                "protocol": "test_time",
                "protocol_scope": "main",
                "split": "test",
                "source": "online_llm",
                "prompt_mode": args.llm_prompt_mode,
                "prompt_style": args.llm_prompt_style,
                "prompt_strategy": args.llm_prompt_strategy,
                "summary_chars": args.llm_summary_chars,
                "example_k": args.llm_example_k,
                "retrieval_pool_k": args.llm_retrieval_pool_k,
                "prompt_temperature": args.llm_prompt_temperature,
                "fixed_beta": fixed_llm_beta,
                "model": llm_model,
                "temperature": args.llm_temperature,
                "top_p": args.llm_top_p,
                "max_tokens": args.llm_max_tokens,
                "thinking_type": args.llm_thinking_type,
                "dry_run": bool(args.llm_dry_run),
                "test_coverage": float((test_llm_logits.sum(dim=-1) > 0).float().mean().item()),
                "llm_selection_usage": "none; online LLM in-context prompts are not run for tune/val",
            }
            payload = {
                "dataset": dataset_name,
                "run_dir": str(run_dir),
                "checkpoint": str(checkpoint_path),
                "method": "test_time_incontext_tta_online",
                "protocol_scope": "main",
                "unified_tta_ttt_protocol": {
                    "version": "test_time_incontext_tta_v1",
                    "protocol_scope": "main",
                    "base_stage": "fixed TimeCAP-style encoder logits and embeddings",
                    "tda_stage": "validation/tune selects non-LLM historical cache configuration",
                    "incontext_stage": "online in-context predictions are generated and fused on the test split only",
                    "ttt_stage": "none in this run; no gradient update is applied at test time",
                    "llm_training_usage": "none",
                    "validation_llm_usage": "none",
                    "incontext_split": "test",
                },
                "cache_splits": cache_splits,
                "test_cache_splits": eval_cache_splits,
                "tune_split": args.tune_split,
                "test_split": "test",
                "selection_metric": args.selection_metric,
                "summary_text_embeddings": summary_info,
                "llm": test_time_incontext_tta,
                "model": summary.get("model", {}),
                "cache": {
                    "tune_n": int(tune_cache["labels"].shape[0]),
                    "tune_label_counts": label_counts(tune_cache["labels"], num_classes),
                    "test_cache_n": int(eval_cache["labels"].shape[0]),
                    "test_cache_label_counts": label_counts(eval_cache["labels"], num_classes),
                    "tune_split_ranges": tune_cache.get("split_ranges", {}),
                    "test_cache_split_ranges": eval_cache.get("split_ranges", {}),
                    "tune_exclude_self_start": tune_exclude_self_start,
                },
                "search": {
                    "k_values": k_values,
                    "alpha_values": alpha_values,
                    "temperature_values": temperature_values,
                    "confidence_threshold_values": confidence_threshold_values,
                    "base_confidence_threshold_values": base_confidence_threshold_values,
                    "adaptive_power_values": adaptive_power_values,
                    "cache_update_mode": args.cache_update_mode,
                    "prior_tau_values": prior_tau_values,
                    "selection_min_delta": args.selection_min_delta,
                    "offline_llm_protocol": args.offline_llm_protocol,
                    "llm_beta_values": [fixed_llm_beta],
                    "cache_logit_mode": args.cache_logit_mode,
                    "cache_similarity_mode": args.cache_similarity_mode,
                    "trend_similarity_weight": args.trend_similarity_weight,
                },
                "test_time_incontext_tta": test_time_incontext_tta,
                "best_tune": best_tda_tune,
                "best_tda_tune": best_tda_tune,
                "base_test_metrics_before_incontext_tta": test_base_metrics,
                "test_tda_metrics_before_incontext_tta": test_tda_metrics,
                "test_metrics": test_metrics,
                "test_delta": {
                    key: float(test_metrics[key] - test_base_metrics[key])
                    for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                    if key in test_metrics and key in test_base_metrics
                },
                "test_tda_delta": {
                    key: float(test_tda_metrics[key] - test_base_metrics[key])
                    for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                    if key in test_tda_metrics and key in test_base_metrics
                },
                "tune_grid": tune_grid,
            }

            output = Path(args.output) if args.output else run_dir / "cache_tta_llm_summary.json"
            write_json(output, payload)
            llm_trace_root = output.parent
            test_trace = llm_trace_root / "llm_prompts_test.jsonl"
            write_jsonl(test_trace, test_llm_rows)
            print(
                json.dumps(
                    {
                        "saved": str(output),
                        "protocol_scope": "main",
                        "best_tda_tune": best_tda_tune,
                        "base_test_metrics_before_incontext_tta": test_base_metrics,
                        "test_tda_metrics_before_incontext_tta": test_tda_metrics,
                        "test_metrics": test_metrics,
                        "test_time_incontext_tta": test_time_incontext_tta,
                        "llm_prompt_file": str(test_trace),
                    },
                    ensure_ascii=True,
                    allow_nan=True,
                    indent=2,
                )
            )
            return

        diagnostic_tune_incontext_logits, diagnostic_tune_incontext_rows = llm_onehot_logits(
            tune_outputs,
            tune_cache,
            {},
            records_by_id,
            raw_summary_bank,
            args,
            class_names,
            llm_base_url,
            llm_api_key,
            llm_model,
            dataset_name,
            exclude_self_start=tune_exclude_self_start,
        )
        eval_llm_logits, eval_llm_rows = llm_onehot_logits(
            eval_outputs,
            eval_cache,
            {},
            records_by_id,
            raw_summary_bank,
            args,
            class_names,
            llm_base_url,
            llm_api_key,
            llm_model,
            dataset_name,
            exclude_self_start=None,
        )

        tune_grid, best_tune = evaluate_tda_llm_grid(
            tune_outputs,
            tune_cache,
            diagnostic_tune_incontext_logits,
            k_values,
            alpha_values,
            temperature_values,
            confidence_threshold_values,
            prior_tau_values,
            llm_beta_values,
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
            args.selection_metric,
            exclude_self_start=tune_exclude_self_start,
        )
        eval_base = evaluate_tda_llm_fixed(
            eval_outputs,
            eval_cache,
            eval_llm_logits,
            {
                "k": 0,
                "alpha": 0.0,
                "temperature": 0.05,
                "confidence_threshold": 0.0,
                "prior_tau": 0.0,
                "llm_beta": 0.0,
            },
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
        )
        eval_best = evaluate_tda_llm_fixed(
            eval_outputs,
            eval_cache,
            eval_llm_logits,
            best_tune,
            args.cache_logit_mode,
            args.cache_similarity_mode,
            args.trend_similarity_weight,
        )
        payload = {
            "dataset": dataset_name,
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_path),
            "method": "tda_llm_incontext_fusion",
            "protocol_scope": "diagnostic",
            "cache_splits": cache_splits,
            "eval_cache_splits": eval_cache_splits,
            "tune_split": args.tune_split,
            "eval_split": args.eval_split,
            "selection_metric": args.selection_metric,
            "summary_text_embeddings": summary_info,
            "llm": {
                "protocol": "tune_calibrated_diagnostic",
                "protocol_scope": "diagnostic",
                "prompt_mode": args.llm_prompt_mode,
                "prompt_style": args.llm_prompt_style,
                "prompt_strategy": args.llm_prompt_strategy,
                "summary_chars": args.llm_summary_chars,
                "example_k": args.llm_example_k,
                "retrieval_pool_k": args.llm_retrieval_pool_k,
                "prompt_temperature": args.llm_prompt_temperature,
                "beta_values": llm_beta_values,
                "base_url": llm_base_url,
                "model": llm_model,
                "temperature": args.llm_temperature,
                "top_p": args.llm_top_p,
                "max_tokens": args.llm_max_tokens,
                "thinking_type": args.llm_thinking_type,
                "dry_run": bool(args.llm_dry_run),
            },
            "model": summary.get("model", {}),
            "cache": {
                "tune_n": int(tune_cache["labels"].shape[0]),
                "tune_label_counts": label_counts(tune_cache["labels"], num_classes),
                "eval_n": int(eval_cache["labels"].shape[0]),
                "eval_label_counts": label_counts(eval_cache["labels"], num_classes),
                "tune_split_ranges": tune_cache.get("split_ranges", {}),
                "eval_split_ranges": eval_cache.get("split_ranges", {}),
                "tune_exclude_self_start": tune_exclude_self_start,
            },
            "search": {
                "k_values": k_values,
                "alpha_values": alpha_values,
                "temperature_values": temperature_values,
                "confidence_threshold_values": confidence_threshold_values,
                "prior_tau_values": prior_tau_values,
                "offline_llm_protocol": args.offline_llm_protocol,
                "llm_beta_values": llm_beta_values,
                "cache_logit_mode": args.cache_logit_mode,
                "cache_similarity_mode": args.cache_similarity_mode,
                "trend_similarity_weight": args.trend_similarity_weight,
            },
            "best_tune": best_tune,
            "eval_base": eval_base,
            "eval_best": eval_best,
            "eval_delta": {
                key: float(eval_best[key] - eval_base[key])
                for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
                if key in eval_best and key in eval_base
            },
            "tune_grid": tune_grid,
        }

        output = Path(args.output) if args.output else run_dir / "cache_tta_llm_summary.json"
        write_json(output, payload)
        llm_trace_root = output.parent
        diagnostic_tune_trace = llm_trace_root / f"diagnostic_llm_prompts_{args.tune_split}.jsonl"
        diagnostic_eval_trace = llm_trace_root / f"diagnostic_llm_prompts_{args.eval_split}.jsonl"
        write_jsonl(diagnostic_tune_trace, diagnostic_tune_incontext_rows)
        write_jsonl(diagnostic_eval_trace, eval_llm_rows)
        print(
            json.dumps(
                {
                    "saved": str(output),
                    "protocol_scope": "diagnostic",
                    "best_tune": best_tune,
                    "eval_base": eval_base,
                    "eval_best": eval_best,
                    "eval_delta": payload["eval_delta"],
                    "llm_prompt_files": [
                        str(diagnostic_tune_trace),
                        str(diagnostic_eval_trace),
                    ],
                },
                ensure_ascii=True,
                allow_nan=True,
                indent=2,
            )
        )
        return

    tune_grid, best_tune = evaluate_grid(
        tune_outputs,
        tune_cache,
        k_values,
        alpha_values,
        temperature_values,
        confidence_threshold_values,
        prior_tau_values,
        base_confidence_threshold_values,
        adaptive_power_values,
        args.cache_update_mode,
        args.cache_logit_mode,
        args.cache_similarity_mode,
        args.trend_similarity_weight,
        args.selection_metric,
        args.selection_min_delta,
        exclude_self_start=tune_exclude_self_start,
    )
    eval_base = evaluate_fixed(
        eval_outputs,
        eval_cache,
        {"k": 0, "alpha": 0.0, "temperature": 0.0},
        args.cache_logit_mode,
        args.cache_similarity_mode,
        args.trend_similarity_weight,
        args.cache_update_mode,
    )
    eval_best = evaluate_fixed(
        eval_outputs,
        eval_cache,
        best_tune,
        args.cache_logit_mode,
        args.cache_similarity_mode,
        args.trend_similarity_weight,
        args.cache_update_mode,
    )
    payload = {
        "dataset": dataset_name,
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "method": "tda_style_historical_cache_tta",
        "protocol_scope": "main",
        "unified_tta_ttt_protocol": {
            "version": "historical_cache_tta_v1",
            "protocol_scope": "main",
            "base_stage": "fixed TimeCAP-style encoder logits and embeddings",
            "tda_stage": "validation/tune selects non-LLM historical cache configuration",
            "incontext_stage": "disabled",
            "ttt_stage": "none in this run; no gradient update is applied at test time",
            "llm_training_usage": "none",
            "validation_llm_usage": "none",
            "incontext_split": None,
        },
        "cache_splits": cache_splits,
        "eval_cache_splits": eval_cache_splits,
        "tune_split": args.tune_split,
        "eval_split": args.eval_split,
        "selection_metric": args.selection_metric,
        "summary_text_embeddings": summary_info,
        "model": summary.get("model", {}),
        "cache": {
            "tune_n": int(tune_cache["labels"].shape[0]),
            "tune_label_counts": label_counts(tune_cache["labels"], num_classes),
            "eval_n": int(eval_cache["labels"].shape[0]),
            "eval_label_counts": label_counts(eval_cache["labels"], num_classes),
            "tune_split_ranges": tune_cache.get("split_ranges", {}),
            "eval_split_ranges": eval_cache.get("split_ranges", {}),
            "tune_exclude_self_start": tune_exclude_self_start,
        },
        "search": {
            "k_values": k_values,
            "alpha_values": alpha_values,
            "temperature_values": temperature_values,
            "confidence_threshold_values": confidence_threshold_values,
            "prior_tau_values": prior_tau_values,
            "base_confidence_threshold_values": base_confidence_threshold_values,
            "adaptive_power_values": adaptive_power_values,
            "cache_update_mode": args.cache_update_mode,
            "cache_logit_mode": args.cache_logit_mode,
            "cache_similarity_mode": args.cache_similarity_mode,
            "trend_similarity_weight": args.trend_similarity_weight,
            "selection_min_delta": args.selection_min_delta,
        },
        "best_tune": best_tune,
        "eval_base": eval_base,
        "eval_best": eval_best,
        "eval_delta": {
            key: float(eval_best[key] - eval_base[key])
            for key in ("accuracy", "f1_macro", "f1_micro", "auroc")
            if key in eval_best and key in eval_base
        },
        "tune_grid": tune_grid,
    }

    output = Path(args.output) if args.output else run_dir / "cache_tta_summary.json"
    write_json(output, payload)
    print(json.dumps({"saved": str(output), "best_tune": best_tune, "eval_base": eval_base, "eval_best": eval_best, "eval_delta": payload["eval_delta"]}, ensure_ascii=True, allow_nan=True, indent=2))


if __name__ == "__main__":
    main()
