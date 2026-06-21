from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

SRC_ROOT = Path(__file__).resolve().parents[1]
FNSPID_ROOT = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))

from llm_evidence_client import OpenAICompatibleLLMClient, load_env_files  # noqa: E402

import ttt_structured_only as tta  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RUNS_ROOT = REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_fnspid_structured"
DEFAULT_OUTPUT_DIR = DEFAULT_RUNS_ROOT / "conflict_reflection_pilot"


DATASET_RUN_DIRS = {
    "finance_nikkei": "expdoc_v1_finance_nikkei_phase_summary_tokenxf_e30_seed2026",
    "finance_sp500": "expdoc_v1_finance_sp500_phase_summary_tokenxf_e30_seed2026",
    "weather_sf": "expdoc_v1_weather_sf_phase_summary_tokenxf_e30_seed2026",
    "weather_ny": "expdoc_v1_weather_ny_phase_summary_tokenxf_e30_seed2026",
    "weather_hs": "expdoc_v1_weather_hs_phase_summary_tokenxf_e30_seed2026",
    "healthcare_mortality": "expdoc_v1_healthcare_mortality_phase_summary_tokenxf_e30_seed2026",
    "healthcare_positive": "expdoc_v1_healthcare_positive_phase_summary_tokenxf_e30_seed2026",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a small LLM reflection pilot comparing direct reflection with "
            "encoder-conflict-aware reflection on TimeCAP released in-context outputs."
        )
    )
    parser.add_argument("--datasets", default="weather_sf,finance_nikkei")
    parser.add_argument("--runs_root", default=str(DEFAULT_RUNS_ROOT))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--summary_chars", type=int, default=1200)
    parser.add_argument("--prompt_mode", choices=["price", "summary", "price_plus_summary"], default="price_plus_summary")
    parser.add_argument("--conflict_per_dataset", type=int, default=3)
    parser.add_argument("--agreement_per_dataset", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=220)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--self_consistency_samples", type=int, default=0)
    parser.add_argument("--self_consistency_temperature", type=float, default=0.7)
    parser.add_argument("--self_consistency_top_p", type=float, default=0.95)
    parser.add_argument("--self_consistency_prompt_style", choices=["vanilla", "diverse"], default="vanilla")
    parser.add_argument("--gated_self_consistency_min_share", type=float, default=0.8)
    parser.add_argument("--gated_self_consistency_min_switch_votes", type=int, default=3)
    parser.add_argument("--gated_self_consistency_min_strong_votes", type=int, default=2)
    parser.add_argument("--gated_self_consistency_entropy_threshold", type=float, default=0.95)
    parser.add_argument("--gated_self_consistency_confidence_threshold", type=float, default=0.55)
    parser.add_argument("--include_reliability_packet", action="store_true", default=False)
    parser.add_argument("--reliability_min_bucket_n", type=int, default=8)
    parser.add_argument("--enable_summary_predictor", action="store_true", default=False)
    parser.add_argument(
        "--summary_predictor_context_mode",
        choices=["raw_context", "structured_ts"],
        default="raw_context",
    )
    parser.add_argument("--summary_predictor_min_confidence", choices=["low", "medium", "high"], default="high")
    parser.add_argument("--summary_predictor_min_evidence_strength", choices=["weak", "medium", "strong"], default="strong")
    parser.add_argument("--skip_legacy_llm_methods", action="store_true", default=False)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--device",
        default="auto",
        help="Model device for the small static-base forward pass: auto, cpu, cuda, or cuda:<index>.",
    )
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry_backoff", type=float, default=2.0)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--thinking_type", choices=["enabled", "disabled", "none"], default="disabled")
    parser.add_argument("--dry_run", action="store_true", default=False)
    parser.add_argument("--write_prompts", action="store_true", default=False)
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True))
            handle.write("\n")


def load_default_env() -> list[Path]:
    env_candidates = []
    custom_env = os.getenv("TIMECAP_ENV_FILE")
    if custom_env:
        env_candidates.append(Path(custom_env))
    env_candidates.extend(
        [
            Path.cwd() / ".env",
            REPO_ROOT / ".env",
            REPO_ROOT / "experiments" / "time_series_multimodal_tta" / ".env",
        ]
    )
    return load_env_files(env_candidates)


def class_names_for_dataset(dataset: str, summary: dict) -> tuple[str, ...]:
    meta = tta.timecap_dataset_metadata(dataset)
    return tuple(summary.get("class_names") or meta["class_names"])


def label_name(label_id: int | None, class_names: tuple[str, ...]) -> str:
    if label_id is None:
        return "<missing>"
    if 0 <= int(label_id) < len(class_names):
        return class_names[int(label_id)]
    return f"<label_{label_id}>"


def parse_label_text(text: str, class_names: tuple[str, ...]) -> int | None:
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        payload = extract_json_object(raw)
        value = payload.get("final_label") or payload.get("label") or payload.get("prediction")
        if value is not None:
            raw = str(value)
    except Exception:
        pass
    normalized = re.sub(r"^[\"'`*\s]+|[\"'`*\s.。,:：;；]+$", "", raw.strip().lower())
    normalized = normalized.splitlines()[0].strip() if normalized else ""
    for idx, name in sorted(enumerate(class_names), key=lambda item: len(item[1]), reverse=True):
        key = name.lower()
        if normalized == key or normalized.startswith(key + " "):
            return int(idx)
    aliases: dict[str, int] = {
        "down": 0,
        "decrease": 0,
        "lower": 0,
        "not rain": 0,
        "no rain": 0,
        "not exceed": 0,
        "stable": 1,
        "neutral": 1,
        "flat": 1,
        "rain": 1 if len(class_names) == 2 else 2,
        "exceed": 1 if len(class_names) == 2 else 2,
        "up": 2,
        "increase": 2,
        "higher": 2,
    }
    for phrase, idx in aliases.items():
        if idx < len(class_names) and re.search(rf"\b{re.escape(phrase)}\b", normalized):
            return int(idx)
    return None


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        payload = json.loads(cleaned[start : end + 1])
        if isinstance(payload, dict):
            return payload
    raise ValueError(f"Could not parse JSON object: {text[:240]!r}")


def normalized_entropy(probs: torch.Tensor) -> torch.Tensor:
    entropy = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1)
    denom = math.log(max(int(probs.shape[-1]), 2))
    return entropy / max(denom, 1e-8)


def sleep_with_exponential_backoff(
    attempt: int,
    base_seconds: float,
    max_seconds: float = 60.0,
    jitter_fraction: float = 0.25,
) -> None:
    delay = min(float(max_seconds), float(base_seconds) * (2 ** int(attempt)))
    if jitter_fraction > 0:
        jitter = random.uniform(0.0, delay * float(jitter_fraction))
        delay += jitter
    time.sleep(delay)


def make_tta_args(run_dir: Path, timecap_data_root: str) -> argparse.Namespace:
    return argparse.Namespace(
        method="incontext",
        static_base_stage="evidence_context_adapter",
        disable_evidence_context_adapter=False,
        evidence_context_feature_path=str(tta.DEFAULT_EVIDENCE_CONTEXT_FEATURE_PATH),
        evidence_context_c_values="0.01,0.03,0.1,0.3,1.0",
        evidence_context_gate_values="0,0.1,0.2,0.3,0.4,0.5",
        selection_metric="f1_macro",
        tune_split="val",
        eval_split="test",
        batch_size=128,
        num_workers=0,
        max_batches=None,
        cache_max_batches=None,
        tune_max_batches=None,
        eval_max_batches=None,
        checkpoint=None,
        run_dir=str(run_dir),
        seed=2026,
        timecap_data_root=timecap_data_root,
    )


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def collect_static_base_bundle(dataset_name: str, run_dir: Path, timecap_data_root: str, device_arg: str) -> dict:
    summary = tta.load_train_summary(run_dir)
    model_cfg = summary.get("model", {})
    dataset_meta = tta.timecap_dataset_metadata(dataset_name)
    class_names = class_names_for_dataset(dataset_name, summary)
    num_classes = len(class_names)
    price_features = tta.parse_price_features(
        ",".join(model_cfg.get("price_features", [])) if model_cfg.get("price_features") else "all",
        valid_features=dataset_meta["price_features"],
    )
    records, _ = tta.load_timecap_records(dataset_name, timecap_data_root)
    records_by_id = {str(row["sample_id"]): row for row in records}
    summary_bank, summary_dim, _ = tta.load_summary_text_embedding_bank(
        str(tta.DEFAULT_SUMMARY_EMBEDDINGS)
        if summary.get("summary_text_mode", "none") != "none"
        else None
    )
    model_args = tta.model_args_from_summary(summary)
    if summary_dim:
        model_args.summary_text_embedding_dim = summary_dim
    event_context_bank, event_context_dim, _ = tta.event_context_bank_for_dataset(
        str(tta.DEFAULT_FINANCE_EVENT_CONTEXT_PATH)
        if model_args.event_context_mode != "none" or summary.get("event_context_mode", "none") != "none"
        else None
    )
    if event_context_dim:
        model_args.event_context_dim = event_context_dim
    top_k = len(records[0]["evidence_state"]["evidence"])
    datasets = tta.build_datasets(
        records,
        top_k,
        price_features,
        summary_text_embeddings=summary_bank,
        summary_text_dim=summary_dim,
        event_context_features=event_context_bank,
        event_context_dim=event_context_dim,
        class_names=class_names,
    )
    args = make_tta_args(run_dir, timecap_data_root)
    loaders = {split: tta.make_loader(split_dataset, args) for split, split_dataset in datasets.items()}
    device = resolve_device(device_arg)
    model, _loaded_args, _checkpoint_path = tta.load_model(
        run_dir,
        None,
        summary
        | {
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
    tune_outputs = tta.collect_outputs(model, loaders["val"], device, None)
    eval_outputs = tta.collect_outputs(model, loaders["test"], device, None)
    tune_outputs, eval_outputs, static_base_stage, _context = tta.apply_static_evidence_context_base(
        model,
        loaders,
        dataset_name,
        tune_outputs,
        eval_outputs,
        args,
        device,
    )
    raw_summary_bank = tta.load_timecap_summary_text_bank(timecap_data_root, [dataset_name], max_chars=1600)
    offline_banks = tta.load_offline_llm_prediction_banks(
        timecap_data_root,
        source="incontext",
        incontext_k=5,
    )
    source_names, tune_source_probs, tune_source_available, tune_source_confidence, _tune_source_rows = (
        tta.offline_llm_source_probs(
            tune_outputs,
            offline_banks,
            num_classes=num_classes,
        )
    )
    tune_llm_probs, tune_llm_coverage, tune_llm_confidence = tta.aggregate_offline_llm_sources(
        tune_source_probs,
        tune_source_available,
        tune_source_confidence,
        torch.ones(len(source_names), dtype=torch.float32),
    )
    eval_source_names, source_probs, source_available, source_confidence, _source_rows = tta.offline_llm_source_probs(
        eval_outputs,
        offline_banks,
        num_classes=num_classes,
    )
    if eval_source_names != source_names:
        raise ValueError(f"Offline LLM source mismatch: tune={source_names}, eval={eval_source_names}")
    llm_probs, llm_coverage, llm_confidence = tta.aggregate_offline_llm_sources(
        source_probs,
        source_available,
        source_confidence,
        torch.ones(len(source_names), dtype=torch.float32),
    )
    tune_base_probs = torch.softmax(tune_outputs["logits"], dim=-1)
    base_probs = torch.softmax(eval_outputs["logits"], dim=-1)
    bundle = {
        "dataset": dataset_name,
        "summary": summary,
        "class_names": class_names,
        "records_by_id": records_by_id,
        "summary_text_bank": raw_summary_bank,
        "static_base_stage": static_base_stage,
        "tune_outputs": tune_outputs,
        "tune_base_probs": tune_base_probs,
        "tune_base_confidence": tune_base_probs.max(dim=-1).values,
        "tune_base_entropy": normalized_entropy(tune_base_probs),
        "tune_base_pred": tune_base_probs.argmax(dim=-1),
        "tune_llm_probs": tune_llm_probs,
        "tune_llm_pred": tune_llm_probs.argmax(dim=-1),
        "tune_llm_confidence": tune_llm_confidence,
        "tune_llm_coverage": tune_llm_coverage,
        "outputs": eval_outputs,
        "base_probs": base_probs,
        "base_confidence": base_probs.max(dim=-1).values,
        "base_entropy": normalized_entropy(base_probs),
        "base_pred": base_probs.argmax(dim=-1),
        "llm_probs": llm_probs,
        "llm_pred": llm_probs.argmax(dim=-1),
        "llm_confidence": llm_confidence,
        "llm_coverage": llm_coverage,
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return bundle


def select_indices(bundle: dict, conflict_n: int, agreement_n: int, seed: int) -> list[int]:
    base_pred = bundle["base_pred"]
    llm_pred = bundle["llm_pred"]
    coverage = bundle["llm_coverage"] > 0
    conflict = [idx for idx in range(len(base_pred)) if bool(coverage[idx]) and int(base_pred[idx]) != int(llm_pred[idx])]
    agreement = [idx for idx in range(len(base_pred)) if bool(coverage[idx]) and int(base_pred[idx]) == int(llm_pred[idx])]
    rng = random.Random(seed)
    rng.shuffle(conflict)
    rng.shuffle(agreement)
    return conflict[:conflict_n] + agreement[:agreement_n]


def compact_for_prompt(text: str, max_chars: int) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(0, max_chars - 3)].rstrip() + "..."


def safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result) or math.isinf(result):
        return None
    return result


def fmt_float(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:.2f}"
    if abs(value) >= 10:
        return f"{value:.3f}"
    return f"{value:.4f}"


def describe_direction(change: float, scale: float) -> str:
    if scale <= 1e-8:
        return "flat"
    ratio = change / scale
    if ratio >= 0.10:
        return "up"
    if ratio <= -0.10:
        return "down"
    return "flat"


def describe_window_position(last: float, min_value: float, max_value: float) -> str:
    span = max_value - min_value
    if span <= 1e-8:
        return "constant"
    position = (last - min_value) / span
    if position >= 0.80:
        return "near_window_high"
    if position <= 0.20:
        return "near_window_low"
    return "middle_of_window"


def target_feature_for_record(record: dict, feature_names: list[str]) -> str | None:
    dataset = str(record.get("timecap_dataset", record.get("source", ""))).lower()
    ticker = str(record.get("ticker", "")).lower()
    aliases = {
        "finance_nikkei": ["nikkei_225", "nikkei", "target"],
        "finance_sp500": ["sp500", "s&p500", "target"],
    }
    for candidate in aliases.get(dataset, []):
        if candidate in feature_names:
            return candidate
    if ticker in feature_names:
        return ticker
    ticker_normalized = ticker.replace("-", "_").replace(" ", "_")
    if ticker_normalized in feature_names:
        return ticker_normalized
    return None


def feature_series(rows: list[dict]) -> dict[str, list[float]]:
    names = []
    seen = set()
    for row in rows:
        for key, value in row.items():
            if key == "date" or key in seen:
                continue
            if safe_float(value) is not None:
                seen.add(key)
                names.append(key)
    series = {name: [] for name in names}
    for row in rows:
        for name in names:
            value = safe_float(row.get(name))
            if value is not None:
                series[name].append(value)
    return {name: values for name, values in series.items() if values}


def summarize_feature(name: str, values: list[float]) -> dict[str, Any]:
    first = values[0]
    last = values[-1]
    min_value = min(values)
    max_value = max(values)
    span = max_value - min_value
    change = last - first
    recent_anchor = values[-4] if len(values) >= 4 else first
    recent_change = last - recent_anchor
    if len(values) >= 2:
        diffs = [values[idx] - values[idx - 1] for idx in range(1, len(values))]
        mean_abs_diff = sum(abs(value) for value in diffs) / len(diffs)
    else:
        mean_abs_diff = 0.0
    volatility = mean_abs_diff / max(abs(span), 1e-8) if span > 1e-8 else 0.0
    return {
        "name": name,
        "first": first,
        "last": last,
        "min": min_value,
        "max": max_value,
        "span": span,
        "change": change,
        "recent_change": recent_change,
        "norm_change": change / max(abs(span), 1e-8) if span > 1e-8 else 0.0,
        "volatility": volatility,
        "direction": describe_direction(change, max(abs(span), 1e-8)),
        "recent_direction": describe_direction(recent_change, max(abs(span), 1e-8)),
        "position": describe_window_position(last, min_value, max_value),
    }


def select_summary_features(record: dict, stats: list[dict[str, Any]], max_features: int = 6) -> list[dict[str, Any]]:
    if not stats:
        return []
    by_name = {item["name"]: item for item in stats}
    selected: list[dict[str, Any]] = []
    target = target_feature_for_record(record, list(by_name))
    if target and target in by_name:
        selected.append(by_name[target])
    ranked = sorted(
        stats,
        key=lambda item: (abs(float(item["norm_change"])), float(item["volatility"])),
        reverse=True,
    )
    for item in ranked:
        if item["name"] not in {entry["name"] for entry in selected}:
            selected.append(item)
        if len(selected) >= max_features:
            break
    return selected


def normalized_recent_sequence(rows: list[dict], selected_stats: list[dict[str, Any]], recent_steps: int = 8) -> str:
    if not rows or not selected_stats:
        return "No normalized numeric sequence is available."
    selected_names = [item["name"] for item in selected_stats]
    stat_by_name = {item["name"]: item for item in selected_stats}
    recent_rows = rows[-recent_steps:]
    lines = []
    total = len(recent_rows)
    for offset, row in enumerate(recent_rows):
        step = offset - total + 1
        values = []
        for name in selected_names:
            value = safe_float(row.get(name))
            if value is None:
                continue
            stat = stat_by_name[name]
            span = float(stat["span"])
            normalized = 0.5 if span <= 1e-8 else (value - float(stat["min"])) / span
            values.append(f"{name}={normalized:.3f}")
        date = row.get("date", "")
        lines.append(f"t{step:+d} {date}: " + ", ".join(values))
    return "\n".join(lines)


def build_structured_sample_context(record: dict, summary_text: str, summary_chars: int) -> str:
    rows = list(record.get("x_price") or [])
    lines = [
        f"Dataset: {record.get('timecap_dataset', record.get('source', 'unknown'))}",
        f"Target: {record.get('ticker', '')}",
        f"Prediction date: {record.get('prediction_date', '')}",
        f"History window: {record.get('history_window_start', '')} to {record.get('history_window_end', '')}",
    ]
    if not rows:
        lines.append("Time-series evidence: no structured rows are available.")
    else:
        series = feature_series(rows)
        stats = [summarize_feature(name, values) for name, values in series.items()]
        selected = select_summary_features(record, stats)
        lines.append(f"Time-series evidence: {len(rows)} observed steps, {len(series)} numeric features.")
        lines.append("Feature trend summary:")
        for item in selected:
            lines.append(
                "- "
                f"{item['name']}: first={fmt_float(float(item['first']))}, "
                f"last={fmt_float(float(item['last']))}, "
                f"change={fmt_float(float(item['change']))} ({item['direction']}), "
                f"recent_change={fmt_float(float(item['recent_change']))} ({item['recent_direction']}), "
                f"position={item['position']}, volatility={float(item['volatility']):.3f}"
            )
        lines.append("Recent normalized sequence (min-max within this history window; 0=window low, 1=window high):")
        lines.append(normalized_recent_sequence(rows, selected))
    summary = compact_for_prompt(summary_text, summary_chars)
    lines.append("Text/event summary:")
    lines.append(summary if summary else "No text/event summary is available.")
    lines.append(
        "Interpretation note: numeric values above include normalized sequence evidence to avoid raw-scale confusion; "
        "use directions and relative positions more than physical units."
    )
    return "\n".join(lines)


def sample_row(bundle: dict, idx: int, prompt_mode: str, summary_chars: int) -> dict:
    outputs = bundle["outputs"]
    sample_id = str(outputs["sample_ids"][idx])
    record = bundle["records_by_id"][sample_id]
    class_names = bundle["class_names"]
    summary_text = bundle["summary_text_bank"].get(sample_id, "")
    context = tta.build_llm_prompt_text(
        record,
        summary_text,
        prompt_mode,
        summary_chars,
    )
    structured_context = build_structured_sample_context(record, summary_text, summary_chars)
    base_probs = bundle["base_probs"][idx]
    llm_probs = bundle["llm_probs"][idx]
    base_pred = int(bundle["base_pred"][idx].item())
    llm_pred = int(bundle["llm_pred"][idx].item())
    true_id = int(outputs["labels"][idx].item())
    return {
        "dataset": bundle["dataset"],
        "sample_id": sample_id,
        "index": int(idx),
        "split": "test",
        "class_names": list(class_names),
        "context": context,
        "structured_context": structured_context,
        "y_true": true_id,
        "y_true_label": label_name(true_id, class_names),
        "encoder_pred": base_pred,
        "encoder_label": label_name(base_pred, class_names),
        "encoder_confidence": float(bundle["base_confidence"][idx].item()),
        "encoder_entropy": float(bundle["base_entropy"][idx].item()),
        "encoder_probs": [float(value) for value in base_probs.tolist()],
        "llm_initial_pred": llm_pred,
        "llm_initial_label": label_name(llm_pred, class_names),
        "llm_initial_confidence": float(bundle["llm_confidence"][idx].item()),
        "llm_initial_probs": [float(value) for value in llm_probs.tolist()],
        "conflict": bool(base_pred != llm_pred),
    }


def encoder_confidence_bucket(value: float) -> str:
    if value < 0.50:
        return "low_lt_0_50"
    if value < 0.60:
        return "mid_0_50_0_60"
    return "high_ge_0_60"


def encoder_entropy_bucket(value: float) -> str:
    if value < 0.75:
        return "low_lt_0_75"
    if value < 0.90:
        return "mid_0_75_0_90"
    return "high_ge_0_90"


def reliability_profile_fields(conflict: bool, encoder_entropy: float, encoder_confidence: float) -> dict[str, Any]:
    return {
        "conflict": bool(conflict),
        "encoder_entropy_bucket": encoder_entropy_bucket(float(encoder_entropy)),
        "encoder_confidence_bucket": encoder_confidence_bucket(float(encoder_confidence)),
    }


def reliability_profile_key(fields: dict[str, Any]) -> str:
    return (
        f"conflict={int(bool(fields['conflict']))}|"
        f"entropy={fields['encoder_entropy_bucket']}|"
        f"confidence={fields['encoder_confidence_bucket']}"
    )


def encoder_profile_fields(encoder_entropy: float, encoder_confidence: float) -> dict[str, Any]:
    return {
        "encoder_entropy_bucket": encoder_entropy_bucket(float(encoder_entropy)),
        "encoder_confidence_bucket": encoder_confidence_bucket(float(encoder_confidence)),
    }


def encoder_profile_key(fields: dict[str, Any]) -> str:
    return (
        "encoder_profile|"
        f"entropy={fields['encoder_entropy_bucket']}|"
        f"confidence={fields['encoder_confidence_bucket']}"
    )


def reliability_conflict_key(conflict: bool) -> str:
    return f"conflict={int(bool(conflict))}"


def add_reliability_observation(
    groups: dict[str, dict[str, Any]],
    key: str,
    level: str,
    fields: dict[str, Any],
    encoder_correct: bool,
    llm_correct: bool | None,
) -> None:
    group = groups.setdefault(
        key,
        {
            "key": key,
            "level": level,
            **fields,
            "n": 0,
            "encoder_correct": 0,
            "llm_covered": 0,
            "incontext_llm_correct": 0,
        },
    )
    group["n"] += 1
    group["encoder_correct"] += int(bool(encoder_correct))
    if llm_correct is not None:
        group["llm_covered"] += 1
        group["incontext_llm_correct"] += int(bool(llm_correct))


def finalize_reliability_group(group: dict[str, Any], min_bucket_n: int, global_encoder_acc: float) -> dict[str, Any]:
    n = int(group["n"])
    llm_covered = int(group.get("llm_covered", 0))
    encoder_acc = float(group["encoder_correct"] / n) if n else 0.0
    llm_acc = float(group["incontext_llm_correct"] / llm_covered) if llm_covered else None
    advantage = encoder_acc - llm_acc if llm_acc is not None else None
    encoder_profile_delta = encoder_acc - global_encoder_acc
    if llm_covered >= min_bucket_n and advantage is not None and advantage >= 0.05:
        recommendation = "prefer_encoder"
    elif llm_covered >= min_bucket_n and advantage is not None and advantage <= -0.05:
        recommendation = "prefer_llm"
    elif llm_covered >= min_bucket_n:
        recommendation = "close_keep_initial"
    elif n < min_bucket_n:
        recommendation = "insufficient_bucket_keep_initial"
    elif encoder_profile_delta >= 0.05:
        recommendation = "encoder_profile_reliable"
    elif encoder_profile_delta <= -0.05:
        recommendation = "encoder_profile_unreliable"
    else:
        recommendation = "encoder_profile_average_keep_initial"
    return {
        **group,
        "encoder_acc": encoder_acc,
        "incontext_llm_acc": llm_acc,
        "encoder_minus_llm_acc": advantage,
        "encoder_profile_delta_vs_global": encoder_profile_delta,
        "recommendation": recommendation,
    }


def build_reliability_stats(bundle: dict, min_bucket_n: int) -> dict[str, Any]:
    labels = bundle["tune_outputs"]["labels"].long()
    groups: dict[str, dict[str, Any]] = {}
    covered_n = 0
    for idx in range(int(labels.shape[0])):
        true_id = int(labels[idx].item())
        encoder_pred = int(bundle["tune_base_pred"][idx].item())
        has_llm = float(bundle["tune_llm_coverage"][idx].item()) > 0
        covered_n += int(has_llm)
        llm_pred = int(bundle["tune_llm_pred"][idx].item()) if has_llm else None
        entropy = float(bundle["tune_base_entropy"][idx].item())
        confidence = float(bundle["tune_base_confidence"][idx].item())
        encoder_fields = encoder_profile_fields(entropy, confidence)
        encoder_correct = encoder_pred == true_id
        llm_correct = (llm_pred == true_id) if llm_pred is not None else None
        add_reliability_observation(
            groups,
            encoder_profile_key(encoder_fields),
            "encoder_profile",
            encoder_fields,
            encoder_correct,
            llm_correct,
        )
        add_reliability_observation(
            groups,
            "global",
            "global",
            {},
            encoder_correct,
            llm_correct,
        )
        if has_llm:
            conflict = encoder_pred != llm_pred
            fields = reliability_profile_fields(conflict, entropy, confidence)
            add_reliability_observation(
                groups,
                reliability_profile_key(fields),
                "profile",
                fields,
                encoder_correct,
                llm_correct,
            )
            add_reliability_observation(
                groups,
                reliability_conflict_key(conflict),
                "conflict",
                {"conflict": conflict},
                encoder_correct,
                llm_correct,
            )
    global_group = groups.get("global", {})
    global_n = int(global_group.get("n", 0))
    global_encoder_acc = (
        float(global_group.get("encoder_correct", 0) / global_n)
        if global_n
        else 0.0
    )
    finalized = {
        key: finalize_reliability_group(group, min_bucket_n, global_encoder_acc)
        for key, group in sorted(groups.items())
    }
    return {
        "source_split": "val",
        "min_bucket_n": int(min_bucket_n),
        "tune_total_n": int(labels.shape[0]),
        "tune_covered_n": int(covered_n),
        "global_encoder_acc": global_encoder_acc,
        "groups": finalized,
    }


def reliability_packet_for_row(row: dict, stats: dict[str, Any] | None, min_bucket_n: int) -> dict[str, Any]:
    if not stats:
        return {"enabled": False, "reason": "reliability_stats_not_built"}
    fields = reliability_profile_fields(
        bool(row["conflict"]),
        float(row["encoder_entropy"]),
        float(row["encoder_confidence"]),
    )
    encoder_fields = encoder_profile_fields(
        float(row["encoder_entropy"]),
        float(row["encoder_confidence"]),
    )
    candidates = [
        reliability_profile_key(fields),
        reliability_conflict_key(bool(fields["conflict"])),
        encoder_profile_key(encoder_fields),
        "global",
    ]
    groups = stats.get("groups", {})
    selected = None
    for key in candidates:
        group = groups.get(key)
        if group and int(group.get("n", 0)) >= min_bucket_n:
            selected = group
            break
    if selected is None:
        selected = groups.get("global")
    if not selected:
        return {
            "enabled": False,
            "reason": "no_validation_llm_coverage",
            "current_profile": fields,
        }
    recommendation = selected.get("recommendation", "insufficient_bucket_keep_initial")
    if int(selected.get("n", 0)) < min_bucket_n:
        recommendation = "insufficient_bucket_keep_initial"
    llm_acc = selected.get("incontext_llm_acc")
    advantage = selected.get("encoder_minus_llm_acc")
    return {
        "enabled": True,
        "source_split": stats.get("source_split", "val"),
        "min_bucket_n": int(min_bucket_n),
        "current_profile": fields,
        "selected_level": selected.get("level", ""),
        "selected_key": selected.get("key", ""),
        "selected_n": int(selected.get("n", 0)),
        "source_compare_n": int(selected.get("llm_covered", 0)),
        "fallback_used": selected.get("level") != "profile",
        "encoder_acc": float(selected.get("encoder_acc", 0.0)),
        "incontext_llm_acc": None if llm_acc is None else float(llm_acc),
        "encoder_minus_llm_acc": None if advantage is None else float(advantage),
        "encoder_profile_delta_vs_global": float(selected.get("encoder_profile_delta_vs_global", 0.0)),
        "recommendation": recommendation,
    }


def format_reliability_packet(packet: dict[str, Any] | None) -> str:
    if not packet or not packet.get("enabled"):
        return ""
    profile = packet.get("current_profile", {})
    llm_acc = packet.get("incontext_llm_acc")
    llm_acc_text = "NA" if llm_acc is None else f"{float(llm_acc):.3f}"
    advantage = packet.get("encoder_minus_llm_acc")
    advantage_text = "NA" if advantage is None else f"{float(advantage):+.3f}"
    return (
        "Validation source reliability packet (validation split only, not label memory):\n"
        f"- current_profile: conflict={int(bool(profile.get('conflict')))}, "
        f"encoder_entropy_bucket={profile.get('encoder_entropy_bucket')}, "
        f"encoder_confidence_bucket={profile.get('encoder_confidence_bucket')}\n"
        f"- matched_validation_group: level={packet.get('selected_level')}, key={packet.get('selected_key')}, "
        f"n={packet.get('selected_n')}, source_compare_n={packet.get('source_compare_n')}, "
        f"min_n={packet.get('min_bucket_n')}\n"
        f"- validation_accuracy: encoder={float(packet.get('encoder_acc', 0.0)):.3f}, "
        f"incontext_llm={llm_acc_text}, encoder_minus_llm={advantage_text}, "
        f"encoder_delta_vs_global={float(packet.get('encoder_profile_delta_vs_global', 0.0)):+.3f}\n"
        f"- source_reliability_recommendation: {packet.get('recommendation')}\n"
        "Use this only to calibrate which source tends to be reliable under this conflict profile.\n\n"
    )


def reflection_system_prompt(class_names: tuple[str, ...]) -> str:
    labels = ", ".join(class_names)
    return (
        "You are a cautious test-time reflection module for a multimodal time-series classifier. "
        "Use only the provided sample context and signals. Do not use external knowledge. "
        "Return exactly one compact JSON object with keys final_label, trusted_source, rationale. "
        "Keep rationale under 35 words. "
        f"final_label must be exactly one of: {labels}."
    )


def direct_reflection_prompt(row: dict) -> str:
    labels = ", ".join(row["class_names"])
    return (
        "Task: reconsider the previous in-context LLM prediction for this test sample.\n\n"
        f"Allowed labels: {labels}\n"
        f"Previous in-context LLM prediction: {row['llm_initial_label']}\n\n"
        "Current sample context:\n"
        f"{row['context']}\n\n"
        "Reflect on whether the previous prediction is supported by the current sample. "
        "Return JSON only. Use trusted_source=\"llm_reflection\" unless the evidence is uncertain."
    )


def conflict_reflection_prompt(row: dict) -> str:
    labels = ", ".join(row["class_names"])
    encoder_prob_text = ", ".join(
        f"{name}={prob:.3f}" for name, prob in zip(row["class_names"], row["encoder_probs"])
    )
    llm_prob_text = ", ".join(
        f"{name}={prob:.3f}" for name, prob in zip(row["class_names"], row["llm_initial_probs"])
    )
    return (
        "Task: resolve a test-time disagreement between a static multimodal encoder and an in-context LLM.\n\n"
        f"Allowed labels: {labels}\n"
        f"In-context LLM prediction: {row['llm_initial_label']} "
        f"(confidence={row['llm_initial_confidence']:.3f}; vote_probs: {llm_prob_text})\n"
        f"Static encoder prediction: {row['encoder_label']} "
        f"(confidence={row['encoder_confidence']:.3f}; normalized_entropy={row['encoder_entropy']:.3f}; "
        f"probs: {encoder_prob_text})\n\n"
        "Current sample context:\n"
        f"{row['context']}\n\n"
        "Decide whether the LLM or encoder is more reliable for this sample. "
        "If both seem unreliable, choose the best supported label and set trusted_source=\"uncertain\". "
        "Return JSON only."
    )


def source_verifier_prompt(row: dict) -> str:
    encoder_prob_text = ", ".join(
        f"{name}={prob:.3f}" for name, prob in zip(row["class_names"], row["encoder_probs"])
    )
    llm_prob_text = ", ".join(
        f"{name}={prob:.3f}" for name, prob in zip(row["class_names"], row["llm_initial_probs"])
    )
    return (
        "Task: choose which existing prediction source is more reliable for this test sample. "
        "Do not invent a third label.\n\n"
        f"LLM candidate: source=llm, label={row['llm_initial_label']}, "
        f"confidence={row['llm_initial_confidence']:.3f}, vote_probs: {llm_prob_text}\n"
        f"Encoder candidate: source=encoder, label={row['encoder_label']}, "
        f"confidence={row['encoder_confidence']:.3f}, normalized_entropy={row['encoder_entropy']:.3f}, "
        f"probs: {encoder_prob_text}\n\n"
        "Current sample context:\n"
        f"{row['context']}\n\n"
        "Return exactly one compact JSON object with keys selected_source and rationale. "
        "selected_source must be exactly \"encoder\" or \"llm\". Keep rationale under 30 words."
    )


def conservative_source_verifier_prompt(row: dict) -> str:
    encoder_prob_text = ", ".join(
        f"{name}={prob:.3f}" for name, prob in zip(row["class_names"], row["encoder_probs"])
    )
    llm_prob_text = ", ".join(
        f"{name}={prob:.3f}" for name, prob in zip(row["class_names"], row["llm_initial_probs"])
    )
    return (
        "Task: conservatively decide whether to keep the in-context LLM prediction or switch to the "
        "static encoder prediction for this test sample.\n\n"
        "Decision rules:\n"
        "- Default to selected_source=\"llm\" when evidence is ambiguous.\n"
        "- Do not treat LLM confidence=1.000 as overconfidence by itself; it means unanimous in-context votes.\n"
        "- Treat high encoder normalized_entropy as a sign that the encoder is uncertain.\n"
        "- Select selected_source=\"encoder\" only when the current sample context clearly contradicts the LLM label "
        "and clearly supports the encoder label.\n\n"
        f"LLM candidate: source=llm, label={row['llm_initial_label']}, "
        f"confidence={row['llm_initial_confidence']:.3f}, vote_probs: {llm_prob_text}\n"
        f"Encoder candidate: source=encoder, label={row['encoder_label']}, "
        f"confidence={row['encoder_confidence']:.3f}, normalized_entropy={row['encoder_entropy']:.3f}, "
        f"probs: {encoder_prob_text}\n\n"
        "Current sample context:\n"
        f"{row['context']}\n\n"
        "Return exactly one compact JSON object with keys selected_source and rationale. "
        "selected_source must be exactly \"encoder\" or \"llm\". Keep rationale under 30 words."
    )


def majority_vote_prompt(row: dict) -> str:
    labels = ", ".join(row["class_names"])
    encoder_prob_text = ", ".join(
        f"{name}={prob:.3f}" for name, prob in zip(row["class_names"], row["encoder_probs"])
    )
    llm_prob_text = ", ".join(
        f"{name}={prob:.3f}" for name, prob in zip(row["class_names"], row["llm_initial_probs"])
    )
    return (
        "Task: provide auxiliary evidence votes for a test-time majority-vote classifier. "
        "Do not output a final label; the caller will compute the final vote.\n\n"
        f"Allowed labels: {labels}\n\n"
        "Fixed votes already counted by the caller:\n"
        f"- incontext_llm: {row['llm_initial_label']} "
        f"(confidence={row['llm_initial_confidence']:.3f}; vote_probs: {llm_prob_text})\n"
        f"- encoder: {row['encoder_label']} "
        f"(confidence={row['encoder_confidence']:.3f}; normalized_entropy={row['encoder_entropy']:.3f}; "
        f"probs: {encoder_prob_text})\n\n"
        "You must add exactly three auxiliary votes:\n"
        "- time_series_pattern: label best supported by numeric/time-series dynamics in the current sample.\n"
        "- text_context: label best supported by summary/event/text context in the current sample.\n"
        "- reliability_audit: label from auditing which fixed source is more reliable; high encoder entropy means encoder uncertainty, "
        "and LLM confidence=1.000 means unanimous in-context votes, not overconfidence by itself.\n\n"
        "Current sample context:\n"
        f"{row['context']}\n\n"
        "Return exactly one compact JSON object with keys auxiliary_votes and rationale. "
        "auxiliary_votes must be a list of exactly three objects, each with keys source and label. "
        "The only allowed source values are time_series_pattern, text_context, reliability_audit. "
        "Every label must be exactly one allowed label. Keep rationale under 35 words."
    )


SELF_CONSISTENCY_PERSPECTIVES = [
    {
        "name": "global_balance",
        "instruction": (
            "Make a balanced independent prediction using both numeric dynamics and text/context. "
            "Do not prefer either fixed source unless the sample evidence supports it."
        ),
    },
    {
        "name": "numeric_pattern",
        "instruction": (
            "Focus on numeric and time-series dynamics only. Treat text/context as secondary. "
            "If the numeric pattern is weak or mixed, avoid switching away from the previous LLM label."
        ),
    },
    {
        "name": "text_context",
        "instruction": (
            "Focus on summary/event/text context only. Treat numeric movement as secondary. "
            "If text evidence is vague, avoid switching away from the previous LLM label."
        ),
    },
    {
        "name": "counter_evidence",
        "instruction": (
            "Actively search for counter-evidence against both the previous LLM label and the encoder label. "
            "Switch only if the previous LLM label is directly contradicted."
        ),
    },
    {
        "name": "conservative_switch",
        "instruction": (
            "Use a conservative switch rule: keep the previous LLM label unless current sample evidence clearly "
            "and strongly supports another allowed label. High encoder entropy means encoder uncertainty."
        ),
    },
]


def self_consistency_profile(prompt_style: str, sample_idx: int) -> dict[str, str]:
    if prompt_style == "diverse":
        return SELF_CONSISTENCY_PERSPECTIVES[sample_idx % len(SELF_CONSISTENCY_PERSPECTIVES)]
    return {
        "name": "vanilla",
        "instruction": "Make an independent prediction from the current sample evidence.",
    }


def parse_bool_flag(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "yes", "y", "1", "allow", "allowed"}:
        return True
    if text in {"false", "no", "n", "0", "deny", "denied"}:
        return False
    return default


def normalize_evidence_strength(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"strong", "high"}:
        return "strong"
    if text in {"weak", "low"}:
        return "weak"
    return "medium"


def normalize_confidence_level(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"high", "strong"}:
        return "high"
    if text in {"low", "weak"}:
        return "low"
    return "medium"


def level_at_least(value: str, threshold: str, order: tuple[str, ...]) -> bool:
    rank = {name: idx for idx, name in enumerate(order)}
    return rank.get(value, 0) >= rank.get(threshold, 0)


def compact_string_list(value: Any, max_items: int = 3) -> list[str]:
    if isinstance(value, list):
        items = value
    elif value is None:
        items = []
    else:
        items = [value]
    cleaned = []
    for item in items:
        text = str(item).strip()
        if text:
            cleaned.append(text[:180])
        if len(cleaned) >= max_items:
            break
    return cleaned


def label_definitions_text(class_names: list[str]) -> str:
    definitions = {
        "decrease": "future target value moves downward relative to the reference point",
        "neutral": "future target value is relatively stable or mixed without clear direction",
        "increase": "future target value moves upward relative to the reference point",
        "not rain": "rain event is not expected for the prediction target",
        "rain": "rain event is expected for the prediction target",
        "survive": "health outcome indicates survival/non-mortality for the target window",
        "mortality": "health outcome indicates mortality for the target window",
        "negative": "target clinical condition/event is negative or absent",
        "positive": "target clinical condition/event is positive or present",
    }
    lines = []
    for name in class_names:
        lines.append(f"- {name}: {definitions.get(name.lower(), 'the class named ' + name)}")
    return "\n".join(lines)


def summary_predictor_system_prompt(class_names: tuple[str, ...]) -> str:
    labels = ", ".join(class_names)
    return (
        "You are a careful summary-conditioned predictor for multimodal time-series classification. "
        "Use only the provided sample summary/context and supplementary evidence. "
        "Do not use external knowledge. Do not assume any encoder prediction or model probability. "
        "Return exactly one compact JSON object with keys final_label, confidence, evidence_strength, "
        "key_evidence, counter_evidence, rationale. "
        f"final_label must be exactly one of: {labels}."
    )


def summary_predictor_prompt(row: dict, context_mode: str) -> str:
    labels = ", ".join(row["class_names"])
    if context_mode == "structured_ts":
        evidence_header = "Structured sample evidence:"
        evidence_text = row.get("structured_context") or row["context"]
    else:
        evidence_header = "Sample summary and supplementary evidence:"
        evidence_text = row["context"]
    return (
        "Task: predict the label for this multimodal time-series sample from the sample summary "
        "and necessary context.\n\n"
        f"Allowed labels: {labels}\n"
        "Label definitions:\n"
        f"{label_definitions_text(row['class_names'])}\n\n"
        f"{evidence_header}\n"
        f"{evidence_text}\n\n"
        "Prediction rules:\n"
        "- Use numeric time-series context and text/event summary if both are present.\n"
        "- For normalized sequence values, focus on relative trend, recent direction, and window position.\n"
        "- If evidence is mixed or weak, set confidence=\"low\" or evidence_strength=\"weak\".\n"
        "- Do not mention encoder outputs, previous predictions, validation statistics, or model probabilities.\n\n"
        "Return exactly one compact JSON object with keys final_label, confidence, evidence_strength, "
        "key_evidence, counter_evidence, rationale. "
        "confidence must be low, medium, or high. evidence_strength must be weak, medium, or strong. "
        "key_evidence and counter_evidence must be short lists. Keep rationale under 30 words."
    )


def call_summary_predictor(
    client: OpenAICompatibleLLMClient | None,
    row: dict,
    retries: int,
    retry_backoff: float,
    dry_run: bool,
    enabled: bool,
    context_mode: str,
) -> dict:
    class_names = tuple(row["class_names"])
    user_prompt = summary_predictor_prompt(row, context_mode)
    if dry_run or not enabled:
        return {
            "final_pred": row["llm_initial_pred"],
            "final_label": row["llm_initial_label"],
            "confidence": "medium",
            "evidence_strength": "medium",
            "key_evidence": [],
            "counter_evidence": [],
            "rationale": "",
            "raw_response": "<dry-run>" if dry_run else "",
            "parse_error": None,
            "prompt": user_prompt,
        }
    messages = [
        {"role": "system", "content": summary_predictor_system_prompt(class_names)},
        {"role": "user", "content": user_prompt},
    ]
    assert client is not None
    last_error = None
    raw_text = ""
    for attempt in range(retries + 1):
        try:
            raw_text = client.chat_content(messages, response_format={"type": "json_object"})
            payload = extract_json_object(raw_text)
            final_pred = parse_label_text(str(payload.get("final_label", "")), class_names)
            if final_pred is None:
                raise ValueError(f"Could not parse final_label from {payload!r}")
            return {
                "final_pred": int(final_pred),
                "final_label": label_name(final_pred, class_names),
                "confidence": normalize_confidence_level(payload.get("confidence", "")),
                "evidence_strength": normalize_evidence_strength(payload.get("evidence_strength", "")),
                "key_evidence": compact_string_list(payload.get("key_evidence", []), max_items=3),
                "counter_evidence": compact_string_list(payload.get("counter_evidence", []), max_items=2),
                "rationale": str(payload.get("rationale", "")),
                "raw_response": raw_text,
                "parse_error": None,
                "prompt": user_prompt,
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt >= retries:
                break
            sleep_with_exponential_backoff(attempt, retry_backoff)
    return {
        "final_pred": row["llm_initial_pred"],
        "final_label": row["llm_initial_label"],
        "confidence": "low",
        "evidence_strength": "weak",
        "key_evidence": [],
        "counter_evidence": [],
        "rationale": "",
        "raw_response": raw_text,
        "parse_error": last_error,
        "prompt": user_prompt,
    }


def gate_summary_predictor(
    row: dict,
    prediction: dict,
    min_confidence: str,
    min_evidence_strength: str,
) -> dict:
    class_names = tuple(row["class_names"])
    initial_pred = int(row["llm_initial_pred"])
    summary_pred = int(prediction["final_pred"])
    confidence = normalize_confidence_level(prediction.get("confidence", ""))
    evidence_strength = normalize_evidence_strength(prediction.get("evidence_strength", ""))
    confidence_ok = level_at_least(confidence, min_confidence, ("low", "medium", "high"))
    strength_ok = level_at_least(evidence_strength, min_evidence_strength, ("weak", "medium", "strong"))
    gate_info = {
        "summary_pred": summary_pred,
        "summary_label": label_name(summary_pred, class_names),
        "confidence": confidence,
        "evidence_strength": evidence_strength,
        "min_confidence": min_confidence,
        "min_evidence_strength": min_evidence_strength,
        "confidence_ok": confidence_ok,
        "evidence_strength_ok": strength_ok,
        "matches_encoder": bool(summary_pred == int(row["encoder_pred"])),
        "conflict": bool(row["conflict"]),
    }
    if prediction.get("parse_error"):
        final_pred = initial_pred
        reason = "parse_error_keep_initial"
    elif summary_pred == initial_pred:
        final_pred = initial_pred
        reason = "summary_matches_initial"
    elif not row["conflict"]:
        final_pred = initial_pred
        reason = "agreement_guard_keep_initial"
    elif not confidence_ok:
        final_pred = initial_pred
        reason = "low_confidence_keep_initial"
    elif not strength_ok:
        final_pred = initial_pred
        reason = "weak_evidence_keep_initial"
    elif summary_pred != int(row["encoder_pred"]):
        final_pred = initial_pred
        reason = "summary_not_encoder_candidate_keep_initial"
    else:
        final_pred = summary_pred
        reason = "summary_strong_matches_encoder_switch"
    return {
        "final_pred": int(final_pred),
        "final_label": label_name(int(final_pred), class_names),
        "switched": bool(int(final_pred) != initial_pred),
        "reason": reason,
        "gate_info": gate_info,
    }


def self_consistency_prompt(row: dict, profile: dict[str, str] | None = None) -> str:
    labels = ", ".join(row["class_names"])
    encoder_prob_text = ", ".join(
        f"{name}={prob:.3f}" for name, prob in zip(row["class_names"], row["encoder_probs"])
    )
    llm_prob_text = ", ".join(
        f"{name}={prob:.3f}" for name, prob in zip(row["class_names"], row["llm_initial_probs"])
    )
    profile = profile or self_consistency_profile("vanilla", 0)
    reliability_text = format_reliability_packet(row.get("reliability_packet"))
    return (
        "Task: independently classify this multimodal time-series test sample. "
        "This is one stochastic draw for self-consistency voting.\n\n"
        f"Allowed labels: {labels}\n"
        f"Prompt profile: {profile['name']}\n"
        f"Profile instruction: {profile['instruction']}\n"
        f"{reliability_text}"
        f"Previous in-context LLM prediction: {row['llm_initial_label']} "
        f"(confidence={row['llm_initial_confidence']:.3f}; vote_probs: {llm_prob_text})\n"
        f"Static encoder prediction: {row['encoder_label']} "
        f"(confidence={row['encoder_confidence']:.3f}; normalized_entropy={row['encoder_entropy']:.3f}; "
        f"probs: {encoder_prob_text})\n\n"
        "Current sample context:\n"
        f"{row['context']}\n\n"
        "Return exactly one compact JSON object with keys final_label, switch_allowed, evidence_strength, rationale. "
        "final_label must be exactly one allowed label. switch_allowed is true only when this draw believes it is safe "
        "to switch away from the previous in-context LLM label. evidence_strength must be weak, medium, or strong. "
        "Keep rationale under 25 words."
    )


def call_reflection(
    client: OpenAICompatibleLLMClient | None,
    row: dict,
    mode: str,
    retries: int,
    retry_backoff: float,
    dry_run: bool,
) -> dict:
    class_names = tuple(row["class_names"])
    if mode == "direct":
        user_prompt = direct_reflection_prompt(row)
    elif mode == "conflict_aware":
        user_prompt = conflict_reflection_prompt(row)
    else:
        raise ValueError(f"Unknown reflection mode: {mode}")
    messages = [
        {"role": "system", "content": reflection_system_prompt(class_names)},
        {"role": "user", "content": user_prompt},
    ]
    if dry_run:
        return {
            "final_pred": row["llm_initial_pred"],
            "final_label": row["llm_initial_label"],
            "trusted_source": "dry_run",
            "rationale": "",
            "raw_response": "<dry-run>",
            "parse_error": None,
            "prompt": user_prompt,
        }
    assert client is not None
    last_error = None
    raw_text = ""
    for attempt in range(retries + 1):
        try:
            raw_text = client.chat_content(messages, response_format={"type": "json_object"})
            payload = extract_json_object(raw_text)
            final_pred = parse_label_text(str(payload.get("final_label", "")), class_names)
            if final_pred is None:
                raise ValueError(f"Could not parse final_label from {payload!r}")
            return {
                "final_pred": int(final_pred),
                "final_label": label_name(final_pred, class_names),
                "trusted_source": str(payload.get("trusted_source", "")),
                "rationale": str(payload.get("rationale", "")),
                "raw_response": raw_text,
                "parse_error": None,
                "prompt": user_prompt,
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt >= retries:
                break
            sleep_with_exponential_backoff(attempt, retry_backoff)
    return {
        "final_pred": row["llm_initial_pred"],
        "final_label": row["llm_initial_label"],
        "trusted_source": "fallback_initial_llm",
        "rationale": "",
        "raw_response": raw_text,
        "parse_error": last_error,
        "prompt": user_prompt,
    }


def call_source_verifier(
    client: OpenAICompatibleLLMClient | None,
    row: dict,
    retries: int,
    retry_backoff: float,
    dry_run: bool,
    conservative: bool = False,
) -> dict:
    user_prompt = conservative_source_verifier_prompt(row) if conservative else source_verifier_prompt(row)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict conservative verifier for a time-series multimodal classifier. "
                "Return JSON only. Select exactly one source: encoder or llm."
                if conservative
                else (
                    "You are a strict verifier for a time-series multimodal classifier. "
                    "Return JSON only. Select exactly one source: encoder or llm."
                )
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    if dry_run:
        return {
            "selected_source": "llm",
            "final_pred": row["llm_initial_pred"],
            "final_label": row["llm_initial_label"],
            "rationale": "",
            "raw_response": "<dry-run>",
            "parse_error": None,
            "prompt": user_prompt,
        }
    assert client is not None
    last_error = None
    raw_text = ""
    for attempt in range(retries + 1):
        try:
            raw_text = client.chat_content(messages, response_format={"type": "json_object"})
            payload = extract_json_object(raw_text)
            selected = str(payload.get("selected_source", "")).strip().lower()
            if selected not in {"encoder", "llm"}:
                raise ValueError(f"selected_source must be encoder or llm, got {selected!r}")
            if selected == "encoder":
                final_pred = int(row["encoder_pred"])
                final_label = row["encoder_label"]
            else:
                final_pred = int(row["llm_initial_pred"])
                final_label = row["llm_initial_label"]
            return {
                "selected_source": selected,
                "final_pred": final_pred,
                "final_label": final_label,
                "rationale": str(payload.get("rationale", "")),
                "raw_response": raw_text,
                "parse_error": None,
                "prompt": user_prompt,
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt >= retries:
                break
            sleep_with_exponential_backoff(attempt, retry_backoff)
    return {
        "selected_source": "llm",
        "final_pred": row["llm_initial_pred"],
        "final_label": row["llm_initial_label"],
        "rationale": "",
        "raw_response": raw_text,
        "parse_error": last_error,
        "prompt": user_prompt,
    }


def aggregate_label_votes(row: dict, predictions: list[dict]) -> dict:
    class_names = tuple(row["class_names"])
    valid_votes = [
        vote for vote in predictions if vote.get("pred") is not None and 0 <= int(vote["pred"]) < len(class_names)
    ]
    counts = Counter(int(vote["pred"]) for vote in valid_votes)
    if counts:
        max_count = max(counts.values())
        winners = [pred for pred, count in counts.items() if count == max_count]
        tie = len(winners) != 1
        final_pred = int(row["llm_initial_pred"]) if tie else int(winners[0])
    else:
        tie = False
        final_pred = int(row["llm_initial_pred"])
    return {
        "final_pred": final_pred,
        "final_label": label_name(final_pred, class_names),
        "vote_counts": {label_name(pred, class_names): int(count) for pred, count in sorted(counts.items())},
        "votes": valid_votes,
        "tie": tie,
        "valid_votes": len(valid_votes),
    }


def gate_self_consistency(
    row: dict,
    vote_result: dict,
    min_share: float,
    min_switch_votes: int,
    min_strong_votes: int,
    entropy_threshold: float,
    confidence_threshold: float,
) -> dict:
    class_names = tuple(row["class_names"])
    initial_pred = int(row["llm_initial_pred"])
    raw_pred = int(vote_result["final_pred"])
    votes = vote_result.get("votes", [])
    valid_votes = int(vote_result.get("valid_votes", 0))
    counts = Counter(int(vote["pred"]) for vote in votes if vote.get("pred") is not None)
    winner_votes = int(counts.get(raw_pred, 0))
    share = winner_votes / valid_votes if valid_votes else 0.0
    switch_votes = sum(
        int(vote.get("pred")) == raw_pred and bool(vote.get("switch_allowed"))
        for vote in votes
        if vote.get("pred") is not None
    )
    strong_votes = sum(
        int(vote.get("pred")) == raw_pred and vote.get("evidence_strength") == "strong"
        for vote in votes
        if vote.get("pred") is not None
    )
    reliability_packet = row.get("reliability_packet") or {}
    gate_info = {
        "raw_pred": raw_pred,
        "raw_label": label_name(raw_pred, class_names),
        "valid_votes": valid_votes,
        "winner_votes": winner_votes,
        "winner_share": share,
        "switch_allowed_votes": int(switch_votes),
        "strong_votes": int(strong_votes),
        "min_share": float(min_share),
        "min_switch_votes": int(min_switch_votes),
        "min_strong_votes": int(min_strong_votes),
        "entropy_threshold": float(entropy_threshold),
        "confidence_threshold": float(confidence_threshold),
        "encoder_uncertain": bool(
            float(row["encoder_entropy"]) >= entropy_threshold
            or float(row["encoder_confidence"]) < confidence_threshold
        ),
        "reliability_enabled": bool(reliability_packet.get("enabled")),
        "reliability_selected_level": reliability_packet.get("selected_level", ""),
        "reliability_selected_n": int(reliability_packet.get("selected_n", 0) or 0),
        "reliability_recommendation": reliability_packet.get("recommendation", ""),
    }
    if valid_votes <= 0:
        reason = "no_valid_votes"
        final_pred = initial_pred
    elif vote_result.get("tie"):
        reason = "tie_keep_initial"
        final_pred = initial_pred
    elif raw_pred == initial_pred:
        reason = "winner_is_initial"
        final_pred = initial_pred
    else:
        effective_min_share = min_share
        effective_min_switch_votes = min_switch_votes
        effective_min_strong_votes = min_strong_votes
        if raw_pred == int(row["encoder_pred"]) and gate_info["encoder_uncertain"]:
            effective_min_switch_votes += 1
            effective_min_strong_votes += 1
        reliability_adjustment = "none"
        recommendation = str(reliability_packet.get("recommendation", ""))
        if (
            reliability_packet.get("enabled")
            and recommendation in {"prefer_encoder", "encoder_profile_reliable"}
            and raw_pred == int(row["encoder_pred"])
        ):
            effective_min_share = max(0.60, effective_min_share - 0.10)
            effective_min_switch_votes = max(1, effective_min_switch_votes - 1)
            effective_min_strong_votes = max(1, effective_min_strong_votes - 1)
            reliability_adjustment = "ease_encoder_switch"
        elif (
            reliability_packet.get("enabled")
            and recommendation in {"prefer_llm", "encoder_profile_unreliable"}
            and raw_pred != initial_pred
        ):
            effective_min_share = min(1.0, effective_min_share + 0.10)
            effective_min_switch_votes += 1
            effective_min_strong_votes += 1
            reliability_adjustment = "tighten_switch_away_from_llm"
        gate_info["effective_min_share"] = float(effective_min_share)
        gate_info["effective_min_switch_votes"] = int(effective_min_switch_votes)
        gate_info["effective_min_strong_votes"] = int(effective_min_strong_votes)
        gate_info["reliability_gate_adjustment"] = reliability_adjustment
        if share < effective_min_share:
            reason = "weak_majority_keep_initial"
            final_pred = initial_pred
        elif switch_votes < effective_min_switch_votes:
            reason = "insufficient_switch_votes_keep_initial"
            final_pred = initial_pred
        elif strong_votes < effective_min_strong_votes:
            reason = "insufficient_strong_votes_keep_initial"
            final_pred = initial_pred
        else:
            reason = "gate_allows_switch"
            final_pred = raw_pred
    return {
        "final_pred": int(final_pred),
        "final_label": label_name(int(final_pred), class_names),
        "switched": bool(int(final_pred) != initial_pred),
        "reason": reason,
        "gate_info": gate_info,
    }


def call_self_consistency(
    client: OpenAICompatibleLLMClient | None,
    row: dict,
    samples: int,
    retries: int,
    retry_backoff: float,
    dry_run: bool,
    seed_base: int,
    prompt_style: str,
) -> dict:
    if dry_run or samples <= 0:
        vote_result = aggregate_label_votes(row, [])
        return {
            **vote_result,
            "raw_responses": ["<dry-run>"] if dry_run else [],
            "parse_errors": [],
            "prompts": [
                {
                    "sample_idx": idx,
                    "profile": self_consistency_profile(prompt_style, idx)["name"],
                    "prompt": self_consistency_prompt(row, self_consistency_profile(prompt_style, idx)),
                }
                for idx in range(samples)
            ],
        }
    assert client is not None
    class_names = tuple(row["class_names"])
    predictions: list[dict] = []
    parse_errors: list[str] = []
    raw_responses: list[str] = []
    prompts: list[dict] = []
    for sample_idx in range(samples):
        profile = self_consistency_profile(prompt_style, sample_idx)
        user_prompt = self_consistency_prompt(row, profile)
        prompts.append({"sample_idx": sample_idx, "profile": profile["name"], "prompt": user_prompt})
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a stochastic self-consistency classifier for a multimodal time-series sample. "
                    "Return JSON only."
                ),
            },
            {"role": "user", "content": user_prompt},
        ]
        last_error = None
        raw_text = ""
        for attempt in range(retries + 1):
            try:
                raw_text = client.chat_content(
                    messages,
                    response_format={"type": "json_object"},
                    seed=seed_base + sample_idx,
                )
                payload = extract_json_object(raw_text)
                final_pred = parse_label_text(str(payload.get("final_label", "")), class_names)
                if final_pred is None:
                    raise ValueError(f"Could not parse final_label from {payload!r}")
                predictions.append(
                    {
                        "sample_idx": sample_idx,
                        "profile": profile["name"],
                        "pred": int(final_pred),
                        "label": label_name(final_pred, class_names),
                        "switch_allowed": parse_bool_flag(payload.get("switch_allowed", False)),
                        "evidence_strength": normalize_evidence_strength(payload.get("evidence_strength", "")),
                        "rationale": str(payload.get("rationale", "")),
                    }
                )
                raw_responses.append(raw_text)
                last_error = None
                break
            except Exception as exc:
                last_error = str(exc)
                if attempt >= retries:
                    parse_errors.append(f"sample_{sample_idx}: {last_error}")
                    raw_responses.append(raw_text)
                    break
                sleep_with_exponential_backoff(attempt, retry_backoff)
    vote_result = aggregate_label_votes(row, predictions)
    return {
        **vote_result,
        "raw_responses": raw_responses,
        "parse_errors": parse_errors,
        "prompts": prompts,
    }


def compute_majority_vote(row: dict, auxiliary_votes: list[dict]) -> dict:
    class_names = tuple(row["class_names"])
    votes = [
        {
            "source": "incontext_llm",
            "label": row["llm_initial_label"],
            "pred": int(row["llm_initial_pred"]),
            "fixed": True,
        },
        {
            "source": "encoder",
            "label": row["encoder_label"],
            "pred": int(row["encoder_pred"]),
            "fixed": True,
        },
    ]
    allowed_aux_sources = {"time_series_pattern", "text_context", "reliability_audit"}
    seen_aux_sources: set[str] = set()
    for vote in auxiliary_votes:
        source = str(vote.get("source", "")).strip().lower()
        if source not in allowed_aux_sources or source in seen_aux_sources:
            continue
        pred = parse_label_text(str(vote.get("label", "")), class_names)
        if pred is None:
            continue
        seen_aux_sources.add(source)
        votes.append(
            {
                "source": source,
                "label": label_name(pred, class_names),
                "pred": int(pred),
                "fixed": False,
            }
        )
    counts = Counter(int(vote["pred"]) for vote in votes)
    max_count = max(counts.values()) if counts else 0
    winners = [pred for pred, count in counts.items() if count == max_count]
    tie = len(winners) != 1
    final_pred = int(row["llm_initial_pred"]) if tie else int(winners[0])
    return {
        "final_pred": final_pred,
        "final_label": label_name(final_pred, class_names),
        "votes": votes,
        "vote_counts": {label_name(pred, class_names): int(count) for pred, count in sorted(counts.items())},
        "tie": tie,
        "used_auxiliary_votes": len(votes) - 2,
    }


def call_majority_vote(
    client: OpenAICompatibleLLMClient | None,
    row: dict,
    retries: int,
    retry_backoff: float,
    dry_run: bool,
) -> dict:
    user_prompt = majority_vote_prompt(row)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict evidence voter for a multimodal time-series classifier. "
                "Return JSON only. Do not output a final label."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    if dry_run:
        vote_result = compute_majority_vote(row, [])
        return {
            **vote_result,
            "rationale": "",
            "raw_response": "<dry-run>",
            "parse_error": None,
            "prompt": user_prompt,
        }
    assert client is not None
    last_error = None
    raw_text = ""
    for attempt in range(retries + 1):
        try:
            raw_text = client.chat_content(messages, response_format={"type": "json_object"})
            payload = extract_json_object(raw_text)
            raw_votes = payload.get("auxiliary_votes", payload.get("votes", []))
            if not isinstance(raw_votes, list):
                raise ValueError(f"auxiliary_votes must be a list, got {type(raw_votes).__name__}")
            vote_result = compute_majority_vote(row, [vote for vote in raw_votes if isinstance(vote, dict)])
            if vote_result["used_auxiliary_votes"] == 0:
                raise ValueError(f"No valid auxiliary votes parsed from {payload!r}")
            return {
                **vote_result,
                "rationale": str(payload.get("rationale", "")),
                "raw_response": raw_text,
                "parse_error": None,
                "prompt": user_prompt,
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt >= retries:
                break
            sleep_with_exponential_backoff(attempt, retry_backoff)
    vote_result = compute_majority_vote(row, [])
    return {
        **vote_result,
        "rationale": "",
        "raw_response": raw_text,
        "parse_error": last_error,
        "prompt": user_prompt,
    }


def evaluate_method(rows: list[dict], pred_key: str) -> dict:
    if not rows:
        return {}
    n = len(rows)
    correct = sum(int(row[pred_key]) == int(row["y_true"]) for row in rows)
    initial_correct = sum(int(row["llm_initial_pred"]) == int(row["y_true"]) for row in rows)
    wrong_to_right = sum(
        int(row["llm_initial_pred"]) != int(row["y_true"]) and int(row[pred_key]) == int(row["y_true"])
        for row in rows
    )
    right_to_wrong = sum(
        int(row["llm_initial_pred"]) == int(row["y_true"]) and int(row[pred_key]) != int(row["y_true"])
        for row in rows
    )
    changed = sum(int(row[pred_key]) != int(row["llm_initial_pred"]) for row in rows)
    return {
        "n": n,
        "accuracy": correct / n,
        "initial_accuracy": initial_correct / n,
        "delta_accuracy": (correct - initial_correct) / n,
        "changed": changed,
        "wrong_to_right": wrong_to_right,
        "right_to_wrong": right_to_wrong,
        "net_correction": wrong_to_right - right_to_wrong,
    }


def summarize(rows: list[dict]) -> dict:
    summary: dict[str, Any] = {}
    for subset_name, subset_rows in {
        "all": rows,
        "conflict": [row for row in rows if row["conflict"]],
        "agreement": [row for row in rows if not row["conflict"]],
    }.items():
        summary[subset_name] = {
            "initial_llm": evaluate_method(subset_rows, "llm_initial_pred"),
            "direct_reflection": evaluate_method(subset_rows, "direct_pred"),
            "conflict_aware_reflection": evaluate_method(subset_rows, "conflict_aware_pred"),
            "source_verifier": evaluate_method(subset_rows, "source_verifier_pred"),
            "conservative_source_verifier": evaluate_method(subset_rows, "conservative_verifier_pred"),
            "majority_vote": evaluate_method(subset_rows, "majority_vote_pred"),
            "self_consistency": evaluate_method(subset_rows, "self_consistency_pred"),
            "gated_self_consistency": evaluate_method(subset_rows, "gated_self_consistency_pred"),
            "summary_llm": evaluate_method(subset_rows, "summary_llm_pred"),
            "gated_summary_llm": evaluate_method(subset_rows, "gated_summary_llm_pred"),
        }
    return summary


def main() -> int:
    args = parse_args()
    loaded_env = load_default_env()
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    output_dir = Path(args.output_dir)
    run_name = args.run_name or (
        f"pilot_{'_'.join(datasets)}_c{args.conflict_per_dataset}_a{args.agreement_per_dataset}_seed{args.seed}"
    )
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    api_key = args.api_key or os.getenv(args.api_key_env, "")
    if not args.dry_run and not api_key:
        raise RuntimeError(f"Missing API key. Set {args.api_key_env} or pass --api-key.")
    client = None
    self_consistency_client = None
    extra_payload = {}
    if args.thinking_type != "none":
        extra_payload["thinking"] = {"type": args.thinking_type}
    if not args.dry_run:
        client = OpenAICompatibleLLMClient(
            base_url=base_url,
            model=model,
            api_key=api_key,
            api_key_env=args.api_key_env,
            timeout=args.timeout,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            extra_payload=extra_payload,
        )
        if args.self_consistency_samples > 0:
            self_consistency_client = OpenAICompatibleLLMClient(
                base_url=base_url,
                model=model,
                api_key=api_key,
                api_key_env=args.api_key_env,
                timeout=args.timeout,
                temperature=args.self_consistency_temperature,
                max_tokens=args.max_tokens,
                top_p=args.self_consistency_top_p,
                extra_payload=extra_payload,
            )

    selected_rows: list[dict] = []
    dataset_diagnostics = {}
    for dataset in datasets:
        if dataset not in DATASET_RUN_DIRS:
            raise ValueError(f"Unsupported dataset {dataset!r}. Known: {sorted(DATASET_RUN_DIRS)}")
        dataset_run_dir = Path(args.runs_root) / DATASET_RUN_DIRS[dataset]
        bundle = collect_static_base_bundle(dataset, dataset_run_dir, args.timecap_data_root, args.device)
        reliability_stats = (
            build_reliability_stats(bundle, args.reliability_min_bucket_n)
            if args.include_reliability_packet
            else None
        )
        indices = select_indices(bundle, args.conflict_per_dataset, args.agreement_per_dataset, seed=args.seed + len(selected_rows))
        rows = [sample_row(bundle, idx, args.prompt_mode, args.summary_chars) for idx in indices]
        for row in rows:
            row["reliability_packet"] = reliability_packet_for_row(
                row,
                reliability_stats,
                args.reliability_min_bucket_n,
            )
        selected_rows.extend(rows)
        dataset_diagnostics[dataset] = {
            "selected": len(rows),
            "selected_conflict": sum(1 for row in rows if row["conflict"]),
            "selected_agreement": sum(1 for row in rows if not row["conflict"]),
            "static_evidence_context_gate": bundle["static_base_stage"].get("adapter", {}).get("gate_weight"),
            "reliability_stats": reliability_stats,
        }

    results: list[dict] = []
    for row_idx, row in enumerate(selected_rows, start=1):
        if args.skip_legacy_llm_methods:
            direct = {
                "final_pred": row["llm_initial_pred"],
                "final_label": row["llm_initial_label"],
                "trusted_source": "skipped_legacy_methods",
                "rationale": "",
                "raw_response": "",
                "parse_error": None,
                "prompt": "",
            }
        else:
            direct = call_reflection(client, row, "direct", args.retries, args.retry_backoff, args.dry_run)
        summary_llm = call_summary_predictor(
            client,
            row,
            args.retries,
            args.retry_backoff,
            args.dry_run,
            enabled=args.enable_summary_predictor,
            context_mode=args.summary_predictor_context_mode,
        )
        gated_summary_llm = gate_summary_predictor(
            row,
            summary_llm,
            min_confidence=args.summary_predictor_min_confidence,
            min_evidence_strength=args.summary_predictor_min_evidence_strength,
        )
        if row["conflict"] and not args.skip_legacy_llm_methods:
            conflict_aware = call_reflection(client, row, "conflict_aware", args.retries, args.retry_backoff, args.dry_run)
            source_verifier = call_source_verifier(client, row, args.retries, args.retry_backoff, args.dry_run)
            conservative_verifier = call_source_verifier(
                client,
                row,
                args.retries,
                args.retry_backoff,
                args.dry_run,
                conservative=True,
            )
            majority_vote = call_majority_vote(client, row, args.retries, args.retry_backoff, args.dry_run)
            self_consistency = call_self_consistency(
                self_consistency_client,
                row,
                args.self_consistency_samples,
                args.retries,
                args.retry_backoff,
                args.dry_run,
                seed_base=args.seed * 100000 + row_idx * 100,
                prompt_style=args.self_consistency_prompt_style,
            )
            gated_self_consistency = gate_self_consistency(
                row,
                self_consistency,
                min_share=args.gated_self_consistency_min_share,
                min_switch_votes=args.gated_self_consistency_min_switch_votes,
                min_strong_votes=args.gated_self_consistency_min_strong_votes,
                entropy_threshold=args.gated_self_consistency_entropy_threshold,
                confidence_threshold=args.gated_self_consistency_confidence_threshold,
            )
        else:
            legacy_reason = "skipped_legacy_methods" if args.skip_legacy_llm_methods and row["conflict"] else "not_triggered_agreement"
            conflict_aware = {
                "final_pred": row["llm_initial_pred"],
                "final_label": row["llm_initial_label"],
                "trusted_source": legacy_reason,
                "rationale": "",
                "raw_response": "",
                "parse_error": None,
                "prompt": "",
            }
            source_verifier = {
                "selected_source": legacy_reason,
                "final_pred": row["llm_initial_pred"],
                "final_label": row["llm_initial_label"],
                "rationale": "",
                "raw_response": "",
                "parse_error": None,
                "prompt": "",
            }
            conservative_verifier = {
                "selected_source": legacy_reason,
                "final_pred": row["llm_initial_pred"],
                "final_label": row["llm_initial_label"],
                "rationale": "",
                "raw_response": "",
                "parse_error": None,
                "prompt": "",
            }
            majority_vote = {
                "final_pred": row["llm_initial_pred"],
                "final_label": row["llm_initial_label"],
                "votes": [],
                "vote_counts": {},
                "tie": False,
                "used_auxiliary_votes": 0,
                "rationale": "",
                "raw_response": "",
                "parse_error": None,
                "prompt": "",
            }
            self_consistency = {
                "final_pred": row["llm_initial_pred"],
                "final_label": row["llm_initial_label"],
                "vote_counts": {},
                "votes": [],
                "tie": False,
                "valid_votes": 0,
                "raw_responses": [],
                "parse_errors": [],
                "prompts": [],
            }
            gated_self_consistency = {
                "final_pred": row["llm_initial_pred"],
                "final_label": row["llm_initial_label"],
                "switched": False,
                "reason": legacy_reason,
                "gate_info": {},
            }
        out = {
            **{key: value for key, value in row.items() if key != "context"},
            "context": row["context"] if args.write_prompts else "",
            "structured_context": row["structured_context"] if args.write_prompts else "",
            "direct_pred": int(direct["final_pred"]),
            "direct_label": direct["final_label"],
            "direct_trusted_source": direct["trusted_source"],
            "direct_rationale": direct["rationale"],
            "direct_parse_error": direct["parse_error"],
            "direct_raw_response": direct["raw_response"],
            "direct_prompt": direct["prompt"] if args.write_prompts else "",
            "conflict_aware_pred": int(conflict_aware["final_pred"]),
            "conflict_aware_label": conflict_aware["final_label"],
            "conflict_aware_trusted_source": conflict_aware["trusted_source"],
            "conflict_aware_rationale": conflict_aware["rationale"],
            "conflict_aware_parse_error": conflict_aware["parse_error"],
            "conflict_aware_raw_response": conflict_aware["raw_response"],
            "conflict_aware_prompt": conflict_aware["prompt"] if args.write_prompts else "",
            "source_verifier_pred": int(source_verifier["final_pred"]),
            "source_verifier_label": source_verifier["final_label"],
            "source_verifier_selected_source": source_verifier["selected_source"],
            "source_verifier_rationale": source_verifier["rationale"],
            "source_verifier_parse_error": source_verifier["parse_error"],
            "source_verifier_raw_response": source_verifier["raw_response"],
            "source_verifier_prompt": source_verifier["prompt"] if args.write_prompts else "",
            "conservative_verifier_pred": int(conservative_verifier["final_pred"]),
            "conservative_verifier_label": conservative_verifier["final_label"],
            "conservative_verifier_selected_source": conservative_verifier["selected_source"],
            "conservative_verifier_rationale": conservative_verifier["rationale"],
            "conservative_verifier_parse_error": conservative_verifier["parse_error"],
            "conservative_verifier_raw_response": conservative_verifier["raw_response"],
            "conservative_verifier_prompt": conservative_verifier["prompt"] if args.write_prompts else "",
            "majority_vote_pred": int(majority_vote["final_pred"]),
            "majority_vote_label": majority_vote["final_label"],
            "majority_vote_votes": majority_vote["votes"],
            "majority_vote_counts": majority_vote["vote_counts"],
            "majority_vote_tie": majority_vote["tie"],
            "majority_vote_used_auxiliary_votes": majority_vote["used_auxiliary_votes"],
            "majority_vote_rationale": majority_vote["rationale"],
            "majority_vote_parse_error": majority_vote["parse_error"],
            "majority_vote_raw_response": majority_vote["raw_response"],
            "majority_vote_prompt": majority_vote["prompt"] if args.write_prompts else "",
            "self_consistency_pred": int(self_consistency["final_pred"]),
            "self_consistency_label": self_consistency["final_label"],
            "self_consistency_counts": self_consistency["vote_counts"],
            "self_consistency_votes": self_consistency["votes"],
            "self_consistency_tie": self_consistency["tie"],
            "self_consistency_valid_votes": self_consistency["valid_votes"],
            "self_consistency_parse_errors": self_consistency["parse_errors"],
            "self_consistency_raw_responses": self_consistency["raw_responses"],
            "self_consistency_prompts": self_consistency["prompts"] if args.write_prompts else [],
            "gated_self_consistency_pred": int(gated_self_consistency["final_pred"]),
            "gated_self_consistency_label": gated_self_consistency["final_label"],
            "gated_self_consistency_switched": gated_self_consistency["switched"],
            "gated_self_consistency_reason": gated_self_consistency["reason"],
            "gated_self_consistency_gate_info": gated_self_consistency["gate_info"],
            "summary_llm_pred": int(summary_llm["final_pred"]),
            "summary_llm_label": summary_llm["final_label"],
            "summary_llm_confidence": summary_llm["confidence"],
            "summary_llm_evidence_strength": summary_llm["evidence_strength"],
            "summary_llm_key_evidence": summary_llm["key_evidence"],
            "summary_llm_counter_evidence": summary_llm["counter_evidence"],
            "summary_llm_rationale": summary_llm["rationale"],
            "summary_llm_parse_error": summary_llm["parse_error"],
            "summary_llm_raw_response": summary_llm["raw_response"],
            "summary_llm_prompt": summary_llm["prompt"] if args.write_prompts else "",
            "gated_summary_llm_pred": int(gated_summary_llm["final_pred"]),
            "gated_summary_llm_label": gated_summary_llm["final_label"],
            "gated_summary_llm_switched": gated_summary_llm["switched"],
            "gated_summary_llm_reason": gated_summary_llm["reason"],
            "gated_summary_llm_gate_info": gated_summary_llm["gate_info"],
        }
        results.append(out)
        write_jsonl(run_dir / "predictions.jsonl", results)
        if args.sleep > 0 and row_idx < len(selected_rows):
            time.sleep(args.sleep)

    summary = {
        "run_dir": str(run_dir),
        "datasets": datasets,
        "loaded_env_files": [str(path) for path in loaded_env],
        "api": {
            "base_url": base_url,
            "model": model,
            "api_key_env": args.api_key_env,
            "api_key_loaded": bool(api_key),
        },
        "config": {
            "conflict_per_dataset": args.conflict_per_dataset,
            "agreement_per_dataset": args.agreement_per_dataset,
            "seed": args.seed,
            "prompt_mode": args.prompt_mode,
            "summary_chars": args.summary_chars,
            "dry_run": args.dry_run,
            "device": args.device,
            "thinking_type": args.thinking_type,
            "self_consistency_samples": args.self_consistency_samples,
            "self_consistency_temperature": args.self_consistency_temperature,
            "self_consistency_top_p": args.self_consistency_top_p,
            "self_consistency_prompt_style": args.self_consistency_prompt_style,
            "gated_self_consistency_min_share": args.gated_self_consistency_min_share,
            "gated_self_consistency_min_switch_votes": args.gated_self_consistency_min_switch_votes,
            "gated_self_consistency_min_strong_votes": args.gated_self_consistency_min_strong_votes,
            "gated_self_consistency_entropy_threshold": args.gated_self_consistency_entropy_threshold,
            "gated_self_consistency_confidence_threshold": args.gated_self_consistency_confidence_threshold,
            "include_reliability_packet": args.include_reliability_packet,
            "reliability_min_bucket_n": args.reliability_min_bucket_n,
            "enable_summary_predictor": args.enable_summary_predictor,
            "summary_predictor_context_mode": args.summary_predictor_context_mode,
            "summary_predictor_min_confidence": args.summary_predictor_min_confidence,
            "summary_predictor_min_evidence_strength": args.summary_predictor_min_evidence_strength,
            "skip_legacy_llm_methods": args.skip_legacy_llm_methods,
        },
        "dataset_diagnostics": dataset_diagnostics,
        "metrics": summarize(results),
    }
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=True, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
