from __future__ import annotations

import argparse
import json
import math
import os
import pickle as pkl
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

SRC_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SRC_ROOT.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from llm_evidence_client import load_env_files
except ImportError:
    from .llm_evidence_client import load_env_files


DATASETS = (
    "finance_sp500",
    "finance_nikkei",
    "weather_ny",
    "weather_sf",
    "weather_hs",
    "healthcare_positive",
    "healthcare_mortality",
)

FINANCE_LABELS = ("decrease", "neutral", "increase")
WEATHER_LABELS = ("not rain", "rain")
HEALTHCARE_LABELS = ("not exceed", "exceed")

FINANCE_NAMES = {
    "sp500": "S&P 500",
    "nikkei": "Nikkei 225",
}
CITY_NAMES = {
    "ny": "New York City",
    "hs": "Houston",
    "sf": "San Francisco",
}


@dataclass(frozen=True)
class DatasetBundle:
    dataset: str
    domain: str
    target: str
    indices: list[int]
    labels: list[Any]
    summaries: dict[int, str]
    embeddings: np.ndarray
    train_positions: np.ndarray
    val_positions: np.ndarray
    test_positions: np.ndarray
    class_names: tuple[str, ...]
    window_size: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a TimeCAP-faithful summary-based in-context baseline with an "
            "OpenAI-compatible API. This mirrors the released notebooks: "
            "encoder embeddings retrieve top-k training summaries, then the LLM "
            "predicts from reference summaries plus the current summary."
        )
    )
    parser.add_argument("--datasets", default="finance_nikkei,weather_sf")
    parser.add_argument("--data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--embedding_root", default=str(REPO_ROOT / "encoder" / "embeddings"))
    parser.add_argument(
        "--output_root",
        default=str(
            REPO_ROOT
            / "experiments"
            / "time_series_multimodal_tta"
            / "runs_timecap_faithful_incontext"
        ),
    )
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--split", choices=["val", "test", "all"], default="test")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--retrieval_mode",
        choices=["nearest", "class_balanced", "contrastive", "adaptive_contrastive"],
        default="nearest",
        help=(
            "nearest reproduces the released TimeCAP notebooks. class_balanced and "
            "contrastive are LLM-side TTA variants that adapt the in-context examples "
            "for the current test sample. adaptive_contrastive only uses contrastive "
            "selection when the local retrieval pool is ambiguous."
        ),
    )
    parser.add_argument(
        "--candidate_pool_k",
        type=int,
        default=20,
        help="Nearest-neighbor pool used for retrieval diagnostics and local label-distribution calibration.",
    )
    parser.add_argument(
        "--include_retrieval_diagnostics",
        action="store_true",
        help="Append a concise retrieval-calibration note to the LLM prompt.",
    )
    parser.add_argument(
        "--adaptive_margin_threshold",
        type=float,
        default=0.4,
        help=(
            "For adaptive_contrastive, switch from nearest to contrastive when "
            "(top_pool_count - second_pool_count) / pool_k is at or below this value."
        ),
    )
    parser.add_argument("--limit_per_dataset", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Use 0.7 to match the released notebooks more closely; 0.0 is deterministic.",
    )
    parser.add_argument("--max_tokens", type=int, default=64)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--retry_backoff", type=float, default=3.0)
    parser.add_argument("--retry_backoff_max", type=float, default=60.0)
    parser.add_argument("--thinking_type", choices=["enabled", "disabled"], default="disabled")
    parser.add_argument("--sleep", type=float, default=0.8)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--write_prompts", action="store_true")
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True))
            handle.write("\n")


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pkl.load(handle)


def as_numpy_embeddings(obj: Any) -> np.ndarray:
    if isinstance(obj, torch.Tensor):
        arr = obj.detach().cpu().numpy()
    else:
        arr = np.asarray(obj)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D embeddings, got {arr.shape}")
    return arr.astype(np.float32, copy=False)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(denom, 1e-12)


def split_positions(n: int, domain: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_train = int(n * 0.6)
    num_test = int(n * 0.2)
    num_val = n - num_train - num_test
    if domain == "weather":
        seq_len_day = 1
        train = np.arange(num_train - seq_len_day)
        val = np.arange(num_train - seq_len_day, num_train + num_val - seq_len_day)
        test = np.arange(num_train + num_val - seq_len_day, num_train + num_val + num_test - seq_len_day)
        return train, val, test
    train = np.arange(num_train)
    val = np.arange(num_train, num_train + num_val)
    test = np.arange(num_train + num_val, num_train + num_val + num_test)
    return train, val, test


def dataset_parts(dataset: str) -> tuple[str, str]:
    if dataset.startswith("finance_"):
        return "finance", dataset.split("_", 1)[1]
    if dataset.startswith("weather_"):
        return "weather", dataset.split("_", 1)[1]
    if dataset.startswith("healthcare_"):
        return "healthcare", dataset.split("_", 1)[1]
    raise ValueError(f"Unsupported dataset: {dataset}")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def load_bundle(dataset: str, data_root: Path, embedding_root: Path) -> DatasetBundle:
    domain, target = dataset_parts(dataset)
    if domain == "finance":
        root = data_root / "finance"
        indices = [int(x) for x in load_pickle(root / "indices.pkl")]
        labels = list(load_pickle(root / f"labels_{target}.pkl"))
        summaries = {i: read_text(root / "gpt_summary" / f"{i}.txt") for i in indices}
        class_names = FINANCE_LABELS
        window_size = 20
    elif domain == "weather":
        root = data_root / "weather"
        indices = [int(x) for x in load_pickle(root / "indices.pkl")]
        labels = list(load_pickle(root / f"rain_{target}.pkl"))
        summaries = {i: read_text(root / "gpt_summary" / f"{target}_{i}.txt") for i in indices}
        class_names = WEATHER_LABELS
        window_size = 24
    else:
        root = data_root / "healthcare"
        indices = [int(x) for x in load_pickle(root / f"indices_{target}.pkl")]
        labels = list(load_pickle(root / f"labels_{target}.pkl"))
        summaries = {i: read_text(root / "gpt_summary" / f"{i}_{target}.txt") for i in indices}
        class_names = HEALTHCARE_LABELS
        window_size = 20

    embeddings = as_numpy_embeddings(load_pickle(embedding_root / f"{dataset}.pkl"))
    if embeddings.shape[0] not in {len(indices), len(indices) - 1}:
        raise ValueError(
            f"Embedding/sample mismatch for {dataset}: embeddings={embeddings.shape[0]}, indices={len(indices)}"
        )
    train, val, test = split_positions(len(indices), domain)
    return DatasetBundle(
        dataset=dataset,
        domain=domain,
        target=target,
        indices=indices,
        labels=labels,
        summaries=summaries,
        embeddings=normalize_rows(embeddings),
        train_positions=train,
        val_positions=val,
        test_positions=test,
        class_names=class_names,
        window_size=window_size,
    )


def label_id(bundle: DatasetBundle, split_pos: int) -> int:
    if bundle.domain == "weather":
        return int(bool(bundle.labels[split_pos + 1]))
    return int(bundle.labels[split_pos])


def label_text(bundle: DatasetBundle, label: int, past_tense: bool = False) -> str:
    if bundle.domain == "finance":
        if past_tense:
            return ("Decreased", "Neutral", "Increased")[int(label)]
        return FINANCE_LABELS[int(label)]
    if bundle.domain == "weather":
        if past_tense:
            return "It rained." if int(label) else "It did not rain."
        return WEATHER_LABELS[int(label)]
    if bundle.target == "positive":
        return "Exceeded 6.26%" if int(label) else "Did not exceed 6.26%"
    return "Exceeded 7.84%" if int(label) else "Did not exceed 7.84%"


def system_prompt(bundle: DatasetBundle) -> str:
    if bundle.domain == "finance":
        return (
            "Your job is to act as a professional financial forecaster. "
            "You will be given a summary of the financial situation of the past 20 market days. "
            f"Based on this information, your task is to predict whether the {FINANCE_NAMES[bundle.target]} "
            "price will decrease by more than 1%, increase by more than 1%, or change minimally "
            "in the next market day."
        )
    if bundle.domain == "weather":
        return (
            "Your job is to act as a professional weather forecaster. "
            "You will be given a summary of the weather from the past 24 hours. "
            "Based on this information, your task is to predict whether it will rain in the next 24 hours."
        )
    if bundle.target == "positive":
        return (
            "Your job is to act as a professional healthcare forecaster. "
            "You will be given a healthcare summary of the past 20 weeks. "
            "Based on this information, your task is to predict whether the percentage of respiratory "
            "specimens testing positive for influenza will exceed the average threshold in the comming week."
        )
    return (
        "Your job is to act as a professional healthcare forecaster. "
        "You will be given a healthcare summary of the past 20 weeks. "
        "Based on this information, your task is to predict whether the ratio of mortality from Influenza "
        "or Pneumonia to the total number of death will exceed the average threshold in the comming week."
    )


def scored_train_candidates(bundle: DatasetBundle, query_pos: int) -> list[dict[str, Any]]:
    if query_pos >= bundle.embeddings.shape[0]:
        raise IndexError(f"No embedding for query position {query_pos} in {bundle.dataset}")
    train_positions = [int(pos) for pos in bundle.train_positions if int(pos) < bundle.embeddings.shape[0]]
    train_matrix = bundle.embeddings[train_positions]
    scores = train_matrix @ bundle.embeddings[query_pos]
    order = np.argsort(-scores)
    candidates = []
    for source_rank, order_pos in enumerate(order, start=1):
        split_pos = train_positions[int(order_pos)]
        sample_index = int(bundle.indices[split_pos])
        lab = label_id(bundle, split_pos)
        candidates.append(
            {
                "source_rank": source_rank,
                "split_pos": split_pos,
                "sample_index": sample_index,
                "label_id": lab,
                "label_text": label_text(bundle, lab),
                "score": float(scores[int(order_pos)]),
                "summary": " ".join(bundle.summaries[sample_index].split()),
            }
        )
    return candidates


def _dedupe_append(
    selected: list[dict[str, Any]],
    item: dict[str, Any],
    reason: str,
    selected_positions: set[int],
) -> bool:
    split_pos = int(item["split_pos"])
    if split_pos in selected_positions:
        return False
    copied = dict(item)
    copied["selection_reason"] = reason
    selected.append(copied)
    selected_positions.add(split_pos)
    return True


def select_retrieval_examples(
    candidates: list[dict[str, Any]],
    class_count: int,
    k: int,
    mode: str,
) -> list[dict[str, Any]]:
    if mode == "nearest":
        selected = [dict(item, selection_reason="nearest") for item in candidates[:k]]
    else:
        selected: list[dict[str, Any]] = []
        selected_positions: set[int] = set()

        if mode == "contrastive":
            for item in candidates[: min(2, k)]:
                _dedupe_append(selected, item, "nearest_anchor", selected_positions)

        labels_by_best_score: list[int] = []
        for item in candidates:
            lab = int(item["label_id"])
            if lab not in labels_by_best_score:
                labels_by_best_score.append(lab)
            if len(labels_by_best_score) >= class_count:
                break

        for lab in labels_by_best_score:
            if len(selected) >= k:
                break
            for item in candidates:
                if int(item["label_id"]) == lab:
                    reason = "class_representative" if mode == "class_balanced" else "contrastive_class_representative"
                    _dedupe_append(selected, item, reason, selected_positions)
                    break

        for item in candidates:
            if len(selected) >= k:
                break
            _dedupe_append(selected, item, "nearest_fill", selected_positions)

    for rank, item in enumerate(selected[:k], start=1):
        item["rank"] = rank
    return selected[:k]


def pool_label_margin(candidates: list[dict[str, Any]], pool_k: int) -> tuple[float, Counter]:
    pool = candidates[: max(1, min(pool_k, len(candidates)))]
    counts = Counter(int(item["label_id"]) for item in pool)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    top_count = ordered[0][1] if ordered else 0
    second_count = ordered[1][1] if len(ordered) > 1 else 0
    margin = float((top_count - second_count) / max(1, len(pool)))
    return margin, counts


def effective_retrieval_mode(
    candidates: list[dict[str, Any]],
    requested_mode: str,
    pool_k: int,
    adaptive_margin_threshold: float,
) -> tuple[str, str]:
    if requested_mode != "adaptive_contrastive":
        return requested_mode, "requested"
    margin, counts = pool_label_margin(candidates, pool_k)
    has_counter_label = len(counts) > 1
    if has_counter_label and margin <= adaptive_margin_threshold:
        return "contrastive", f"adaptive_triggered_margin_{margin:.3f}"
    if not has_counter_label:
        return "nearest", "adaptive_kept_nearest_single_label_pool"
    return "nearest", f"adaptive_kept_nearest_margin_{margin:.3f}"


def retrieval_diagnostics(
    bundle: DatasetBundle,
    candidates: list[dict[str, Any]],
    retrieved: list[dict[str, Any]],
    mode: str,
    requested_mode: str,
    adaptive_reason: str,
    pool_k: int,
) -> dict[str, Any]:
    pool = candidates[: max(1, min(pool_k, len(candidates)))]
    pool_counts = Counter(int(item["label_id"]) for item in pool)
    selected_counts = Counter(int(item["label_id"]) for item in retrieved)
    ordered_pool_counts = sorted(pool_counts.items(), key=lambda item: (-item[1], item[0]))
    top_count = ordered_pool_counts[0][1] if ordered_pool_counts else 0
    second_count = ordered_pool_counts[1][1] if len(ordered_pool_counts) > 1 else 0
    label_count_payload = {
        label_text(bundle, lab): int(pool_counts.get(lab, 0))
        for lab in range(len(bundle.class_names))
    }
    selected_count_payload = {
        label_text(bundle, lab): int(selected_counts.get(lab, 0))
        for lab in range(len(bundle.class_names))
    }
    return {
        "retrieval_mode": mode,
        "requested_retrieval_mode": requested_mode,
        "adaptive_reason": adaptive_reason,
        "pool_k": int(len(pool)),
        "pool_label_counts": label_count_payload,
        "selected_label_counts": selected_count_payload,
        "pool_majority_margin": float((top_count - second_count) / max(1, len(pool))),
        "top_pool_examples": [
            {
                "source_rank": int(item["source_rank"]),
                "sample_index": int(item["sample_index"]),
                "label_text": label_text(bundle, int(item["label_id"])),
                "score": float(item["score"]),
            }
            for item in pool[: min(5, len(pool))]
        ],
        "selected_source_ranks": [int(item["source_rank"]) for item in retrieved],
        "selected_reasons": [str(item.get("selection_reason", "")) for item in retrieved],
    }


def retrieve(
    bundle: DatasetBundle,
    query_pos: int,
    k: int,
    mode: str,
    pool_k: int,
    adaptive_margin_threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates = scored_train_candidates(bundle, query_pos)
    actual_mode, adaptive_reason = effective_retrieval_mode(
        candidates,
        mode,
        pool_k,
        adaptive_margin_threshold,
    )
    retrieved = select_retrieval_examples(candidates, len(bundle.class_names), k, actual_mode)
    diagnostics = retrieval_diagnostics(
        bundle,
        candidates,
        retrieved,
        actual_mode,
        mode,
        adaptive_reason,
        pool_k,
    )
    return retrieved, diagnostics


def retrieval_diagnostics_note(bundle: DatasetBundle, diagnostics: dict[str, Any]) -> str:
    pool_counts = diagnostics.get("pool_label_counts", {})
    selected_counts = diagnostics.get("selected_label_counts", {})
    pool_text = ", ".join(f"{label}={count}" for label, count in pool_counts.items())
    selected_text = ", ".join(f"{label}={count}" for label, count in selected_counts.items())
    requested = diagnostics.get("requested_retrieval_mode")
    actual = diagnostics.get("retrieval_mode")
    if actual == "nearest":
        selection_text = "The examples above are the nearest training summaries."
    elif actual == "class_balanced":
        selection_text = (
            "The examples above were adapted at test time to include nearest representatives "
            "from different labels when available."
        )
    else:
        selection_text = (
            "The examples above were adapted at test time to keep the closest anchors and add "
            "nearest counterexamples from other labels when available."
        )
    return (
        "Retrieval calibration note:\n"
        f"- Among the nearest {diagnostics.get('pool_k')} training summaries, label counts are: {pool_text}.\n"
        f"- Among the selected examples shown above, label counts are: {selected_text}.\n"
        f"- Requested retrieval mode: {requested}; actual retrieval mode used: {actual}; reason: {diagnostics.get('adaptive_reason')}.\n"
        f"- {selection_text}\n"
        "- Use these counts only as calibration, not as a hard vote. Compare the current summary against "
        "the examples for each possible outcome before choosing one label."
    )


def build_user_prompt(
    bundle: DatasetBundle,
    query_pos: int,
    retrieved: list[dict[str, Any]],
    diagnostics: dict[str, Any] | None = None,
    include_diagnostics: bool = False,
) -> str:
    sample_index = int(bundle.indices[query_pos])
    if bundle.domain == "finance":
        name = FINANCE_NAMES[bundle.target]
        chunks = [
            f"Your task is to predict whether the {name} price will:\n"
            "(1) Decrease: decrease by more than 1%\n"
            "(2) Increase: increase by more than 1%\n"
            "(3) Neutral: change minimally, between -1% and 1%\n"
            "in the next market day. "
            f"First, review the following {len(retrieved)} examples of financial summaries and {name} "
            "outcomes so that you can refer to when making predictions.\n"
        ]
        for item in retrieved:
            chunks.append(
                f"Summary #{item['rank']}: {item['summary']}\n"
                f"Outcome #{item['rank']}: {label_text(bundle, item['label_id'], past_tense=True)}\n"
            )
        if include_diagnostics and diagnostics:
            chunks.append(retrieval_diagnostics_note(bundle, diagnostics))
        current = " ".join(bundle.summaries[sample_index].split())
        chunks.extend(
            [
                f"The financial situation of the last {bundle.window_size} market days is summarized as follows:\n",
                f"Summary: {current}\nOutcome:\n",
                "Refer to the provided examples and predict the outcome of the current financial summary. "
                "Respond your prediction with either 'decrease', 'increase' or 'neutral'. "
                "Response should not include other terms.",
            ]
        )
        return "\n".join(chunks)

    if bundle.domain == "weather":
        chunks = [
            f"Your task is to predict whether it will rain or not in {CITY_NAMES[bundle.target]} "
            f"in the next {bundle.window_size} hours. "
            f"First, review the following {len(retrieved)} examples of weather summaries and outcomes "
            "so that you can refer to when making predictions.\n"
        ]
        for item in retrieved:
            chunks.append(
                f"Summary #{item['rank']}: {bundle.summaries[item['sample_index']]}\n"
                f"Outcome #{item['rank']}: {label_text(bundle, item['label_id'], past_tense=True)}\n"
            )
        if include_diagnostics and diagnostics:
            chunks.append(retrieval_diagnostics_note(bundle, diagnostics))
        chunks.extend(
            [
                "The weather of the last 24 hours is summarized as follows:\n",
                f"Summary: {bundle.summaries[sample_index]}\nOutcome:\n",
                "Based on the understanding of the provided examples, predict the outcome of the current "
                "weather summary. Respond your prediction with either 'rain' or 'not rain'. "
                "Response should not include other terms.",
            ]
        )
        return "\n".join(chunks)

    threshold = "6.26%" if bundle.target == "positive" else "7.84%"
    if bundle.target == "positive":
        task = (
            "Your task is to predict whether the percentage of respiratory specimens testing positive "
            "for influenza will:\n"
        )
    else:
        task = (
            "Your task is to predict whether the ratio of mortality from Influenza or Pneumonia to the "
            "total number of death will:\n"
        )
    chunks = [
        task
        + f"(1) Exceed its average of {threshold}\n"
        + f"(2) Not exceed its average of {threshold}\n"
        + "in the coming week. "
        + f"First, review the following {len(retrieved)} examples of healthcare summaries and their outcomes "
        + "so that you can refer to when making predictions.\n"
    ]
    for item in retrieved:
        chunks.append(
            f"Summary #{item['rank']}: {item['summary']}\n"
            f"Outcome #{item['rank']}: {label_text(bundle, item['label_id'])}\n"
        )
    if include_diagnostics and diagnostics:
        chunks.append(retrieval_diagnostics_note(bundle, diagnostics))
    current = " ".join(bundle.summaries[sample_index].split())
    chunks.extend(
        [
            f"The healthcare situation of the last {bundle.window_size} weeks is summarized as follows:\n",
            f"Summary: {current}\nOutcome:\n",
            "Refer to the provided examples and predict the outcome of the current healthcare summary. "
            "Respond with either 'exceed' or 'not exceed'. Response should not include other terms.",
        ]
    )
    return "\n".join(chunks)


def normalize_label_text(text: str) -> str:
    return re.sub(r"[^a-z0-9%]+", " ", (text or "").lower()).strip()


def parse_prediction(text: str, domain: str) -> int | None:
    normalized = normalize_label_text(text)
    if not normalized:
        return None
    if domain == "finance":
        if re.search(r"\bneutral\b|\bstable\b|\bminimal", normalized):
            return 1
        if re.search(r"\bdecrease(?:d)?\b|\bdown\b|\bfall", normalized):
            return 0
        if re.search(r"\bincrease(?:d)?\b|\bup\b|\brise", normalized):
            return 2
        return None
    if domain == "weather":
        if re.search(r"\bnot rain\b|\bno rain\b|\bdid not rain\b|\bnot rainy\b", normalized):
            return 0
        if re.search(r"\brain(?:ed|y)?\b", normalized):
            return 1
        return None
    if re.search(r"\bnot exceed\b|\bdid not exceed\b|\bdoes not exceed\b", normalized):
        return 0
    if re.search(r"\bexceed(?:ed|s)?\b", normalized):
        return 1
    return None


def released_prediction_path(bundle: DatasetBundle, data_root: Path, sample_index: int, k: int) -> Path | None:
    if bundle.domain == "finance":
        path = data_root / "finance" / "gpt_predict_in-context" / f"k{k}_{sample_index}_{bundle.target}_ref.txt"
        return path if path.exists() else None
    if bundle.domain == "weather":
        path = data_root / "weather" / "gpt_predict_in-context" / f"{bundle.target}_k{k}_{sample_index}_ref.txt"
        return path if path.exists() else None
    root = data_root / "healthcare" / "gpt_predict_in-context"
    candidates = [
        root / f"k{k}_{sample_index}_{bundle.target}_ref_int.txt",
        root / f"k{k}_{sample_index}_{bundle.target}_ref.txt",
    ]
    return next((path for path in candidates if path.exists()), None)


def chat_completion_text(
    base_url: str,
    api_key: str,
    model: str,
    system_text: str,
    user_text: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    top_p: float,
    retries: int,
    retry_backoff: float,
    retry_backoff_max: float,
    thinking_type: str | None,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if thinking_type:
        payload["thinking"] = {"type": thinking_type}
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"

    last_error = None
    for attempt in range(retries + 1):
        request = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        retryable = True
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
            choices = body.get("choices", [])
            message = choices[0].get("message", {}) if choices else {}
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
            last_error = "empty model content"
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            last_error = f"HTTP {exc.code}: {error_body[:500]}"
            retryable = exc.code in {408, 409, 425, 429} or 500 <= exc.code < 600
        except urllib.error.URLError as exc:
            last_error = f"URL error: {exc.reason}"

        if attempt >= retries or not retryable:
            raise RuntimeError(last_error or "Unknown LLM request failure")
        cap = min(float(retry_backoff_max), float(retry_backoff) * (2**attempt))
        jitter = random.uniform(0.0, 0.25 * cap)
        time.sleep(cap + jitter)
    raise RuntimeError(last_error or "Unknown LLM request failure")


def metrics_for(rows: list[dict[str, Any]], pred_key: str) -> dict[str, Any]:
    usable = [row for row in rows if row.get(pred_key) is not None]
    y_true = [int(row["y_true"]) for row in usable]
    y_pred = [int(row[pred_key]) for row in usable]
    return {
        "n": int(len(usable)),
        "coverage": float(len(usable) / len(rows)) if rows else 0.0,
        "parse_failed": int(len(rows) - len(usable)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if usable else 0.0,
        "f1_micro": float(f1_score(y_true, y_pred, average="micro")) if usable else 0.0,
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")) if usable else 0.0,
        "pred_counts": dict(Counter(y_pred)),
    }


def select_positions(bundle: DatasetBundle, split: str) -> np.ndarray:
    if split == "val":
        return bundle.val_positions
    if split == "test":
        return bundle.test_positions
    return np.concatenate([bundle.train_positions, bundle.val_positions, bundle.test_positions])


def run_dataset(
    bundle: DatasetBundle,
    args: argparse.Namespace,
    data_root: Path,
    run_dir: Path,
    api_config: dict[str, str],
) -> list[dict[str, Any]]:
    positions = [int(pos) for pos in select_positions(bundle, args.split)]
    positions = [pos for pos in positions if pos < bundle.embeddings.shape[0]]
    if args.limit_per_dataset is not None:
        positions = positions[: args.limit_per_dataset]

    rows = []
    prompt_dir = run_dir / "prompts" / bundle.dataset
    for local_idx, split_pos in enumerate(positions, start=1):
        sample_index = int(bundle.indices[split_pos])
        retrieved, diagnostics = retrieve(
            bundle,
            split_pos,
            args.k,
            args.retrieval_mode,
            args.candidate_pool_k,
            args.adaptive_margin_threshold,
        )
        sys_prompt = system_prompt(bundle)
        user_prompt = build_user_prompt(
            bundle,
            split_pos,
            retrieved,
            diagnostics=diagnostics,
            include_diagnostics=args.include_retrieval_diagnostics,
        )

        response = "<dry-run>" if args.dry_run else ""
        error = None
        if not args.dry_run:
            try:
                response = chat_completion_text(
                    base_url=api_config["base_url"],
                    api_key=api_config["api_key"],
                    model=api_config["model"],
                    system_text=sys_prompt,
                    user_text=user_prompt,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    top_p=args.top_p,
                    retries=args.retries,
                    retry_backoff=args.retry_backoff,
                    retry_backoff_max=args.retry_backoff_max,
                    thinking_type=args.thinking_type,
                )
            except Exception as exc:
                error = str(exc)

        pred = None if args.dry_run or error else parse_prediction(response, bundle.domain)
        released_path = released_prediction_path(bundle, data_root, sample_index, args.k)
        released_text = read_text(released_path) if released_path else None
        released_pred = parse_prediction(released_text or "", bundle.domain) if released_text else None
        row = {
            "dataset": bundle.dataset,
            "domain": bundle.domain,
            "target": bundle.target,
            "split": args.split,
            "split_pos": split_pos,
            "local_query_index": local_idx,
            "sample_index": sample_index,
            "sample_id": f"{bundle.dataset}_{sample_index}",
            "y_true": label_id(bundle, split_pos),
            "y_true_text": label_text(bundle, label_id(bundle, split_pos)),
            "y_pred": pred,
            "y_pred_text": label_text(bundle, pred) if pred is not None else None,
            "response_text": response,
            "error": error,
            "released_pred": released_pred,
            "released_pred_text": label_text(bundle, released_pred) if released_pred is not None else None,
            "released_response_text": released_text,
            "released_prediction_path": str(released_path) if released_path else None,
            "retrieval_mode": args.retrieval_mode,
            "include_retrieval_diagnostics": bool(args.include_retrieval_diagnostics),
            "retrieval_diagnostics": diagnostics,
            "retrieved": [
                {key: value for key, value in item.items() if key != "summary"}
                for item in retrieved
            ],
            "system_prompt": sys_prompt,
            "user_prompt": user_prompt,
        }
        rows.append(row)

        if args.write_prompts:
            prompt_dir.mkdir(parents=True, exist_ok=True)
            (prompt_dir / f"{sample_index}.system.txt").write_text(sys_prompt, encoding="utf-8")
            (prompt_dir / f"{sample_index}.user.txt").write_text(user_prompt, encoding="utf-8")

        print(
            json.dumps(
                {
                    "dataset": bundle.dataset,
                    "i": local_idx,
                    "sample_index": sample_index,
                    "retrieval_mode": args.retrieval_mode,
                    "true": row["y_true_text"],
                    "pred": row["y_pred_text"],
                    "response": response[:120],
                    "error": error,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if args.sleep:
            time.sleep(args.sleep)
    return rows


def aggregate_summary(
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    api_config: dict[str, str],
    run_dir: Path,
) -> dict[str, Any]:
    by_dataset: dict[str, dict[str, Any]] = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        ds_rows = [row for row in rows if row["dataset"] == dataset]
        by_dataset[dataset] = {
            "api": metrics_for(ds_rows, "y_pred"),
            "released": metrics_for(ds_rows, "released_pred"),
            "n_prompts": len(ds_rows),
        }
    return {
        "method": "timecap_faithful_summary_incontext_api",
        "run_dir": str(run_dir),
        "datasets": sorted(by_dataset),
        "split": args.split,
        "k": args.k,
        "retrieval_mode": args.retrieval_mode,
        "candidate_pool_k": args.candidate_pool_k,
        "include_retrieval_diagnostics": bool(args.include_retrieval_diagnostics),
        "adaptive_margin_threshold": args.adaptive_margin_threshold,
        "limit_per_dataset": args.limit_per_dataset,
        "dry_run": args.dry_run,
        "api": {
            "base_url": api_config["base_url"],
            "model": api_config["model"],
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "top_p": args.top_p,
            "thinking_type": args.thinking_type,
            "timeout": args.timeout,
            "retries": args.retries,
            "retry_backoff": args.retry_backoff,
            "retry_backoff_max": args.retry_backoff_max,
        },
        "metrics": {
            "all_api": metrics_for(rows, "y_pred"),
            "all_released": metrics_for(rows, "released_pred"),
            "by_dataset": by_dataset,
        },
        "notes": [
            "Prompt construction mirrors dataset/*/gpt_predict_in-context.ipynb: summaries plus top-k retrieved training outcomes.",
            "retrieval_mode=nearest reproduces the released notebook retrieval; class_balanced and contrastive are LLM-side TTA variants.",
            "When include_retrieval_diagnostics is true, the prompt receives only retrieval label counts and selection notes, not encoder logits/probabilities.",
            "Weather labels follow the notebook/data_loader offset: query position i predicts rain[i+1].",
            "Released predictions are loaded only as a reference anchor and are not used in API prompting.",
        ],
    }


def main() -> int:
    env_candidates = []
    custom_env = os.getenv("TIMECAP_ENV_FILE")
    if custom_env:
        env_candidates.append(Path(custom_env))
    env_candidates.extend([Path.cwd() / ".env", REPO_ROOT / ".env"])
    load_env_files(env_candidates)

    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    unknown = [item for item in datasets if item not in DATASETS]
    if unknown:
        raise ValueError(f"Unsupported datasets: {unknown}; supported={DATASETS}")

    run_name = args.run_name or (
        f"timecap_faithful_ic_{args.split}_{args.retrieval_mode}_k{args.k}_"
        f"{'dryrun' if args.dry_run else 'api'}_seed{args.seed}"
    )
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    api_key = args.api_key or os.getenv(args.api_key_env, "")
    if not args.dry_run and not api_key:
        raise RuntimeError(f"Missing API key. Set {args.api_key_env} or pass --api-key.")
    api_config = {"base_url": base_url, "model": model, "api_key": api_key}

    data_root = Path(args.data_root)
    embedding_root = Path(args.embedding_root)
    all_rows: list[dict[str, Any]] = []
    for dataset in datasets:
        bundle = load_bundle(dataset, data_root, embedding_root)
        all_rows.extend(run_dataset(bundle, args, data_root, run_dir, api_config))

    write_jsonl(run_dir / "responses.jsonl", all_rows)
    summary = aggregate_summary(all_rows, args, api_config, run_dir)
    write_json(run_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
