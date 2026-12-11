"""Offline probability-anchor reranking for the canonical TimeCAP encoder.

The first stage retrieves a wide train-only pool with canonical z_fused cosine
similarity.  The second stage adds the frozen encoder probability assigned to
each candidate's known train label.  No query label is used for scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

SRC_ROOT = Path(__file__).resolve().parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fnspid.train_structured_only import (  # noqa: E402
    MyStructuredModel,
    apply_strict_manifest_splits,
    build_datasets,
    collate_to_device,
    load_summary_text_embedding_bank,
    load_timecap_records,
)
from fnspid.ttt_structured_only import model_args_from_summary  # noqa: E402
from run_best_encoder_deepseek_baseline import (  # noqa: E402
    DATASETS,
    DEFAULT_EMBEDDINGS,
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT as BACKBONE_ROOT,
    SEEDS,
)
from run_timecap_faithful_incontext import REPO_ROOT  # noqa: E402

NEGATIVE_CONTROL_DATASETS = ("finance_sp500", "finance_nikkei")
SELECTION_DATASETS = tuple(dataset for dataset in DATASETS if dataset not in NEGATIVE_CONTROL_DATASETS)
DEFAULT_CANONICAL = BACKBONE_ROOT / "canonical_backbone_manifest.json"
DEFAULT_OUTPUT = BACKBONE_ROOT / "probability_anchor_reranker_v1"
DEFAULT_WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
TEMPERATURE_GRID = tuple(float(value) for value in np.geomspace(0.5, 3.0, 26))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Canonical z_fused probability-anchor reranker baseline.")
    parser.add_argument("--canonical_manifest", type=Path, default=DEFAULT_CANONICAL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--summary_embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--data_root", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pool_k", type=int, default=20)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights", default=",".join(str(value) for value in DEFAULT_WEIGHTS))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--bootstrap_reps", type=int, default=2000)
    return parser.parse_args()


def load_model(manifest: dict[str, Any], dataset: str, seed: int, top_k: int, device: torch.device):
    key = f"{dataset}/seed{seed}"
    summary_path = Path(manifest["artifacts"]["summaries"][key]["path"])
    checkpoint_path = Path(manifest["artifacts"]["checkpoints"][key]["path"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    args = model_args_from_summary(summary)
    model = MyStructuredModel(
        args,
        top_k=top_k,
        num_price_features=len(summary["model"]["price_features"]),
        num_classes=int(summary["model"]["num_classes"]),
    ).float().to(device)
    try:
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_dataset(dataset: str, args: argparse.Namespace):
    records, meta = load_timecap_records(dataset, args.data_root)
    records, _ = apply_strict_manifest_splits(records, dataset, str(args.manifest))
    records = [row for row in records if row["split"] != "test"]
    allowed_ids = {str(row["sample_id"]) for row in records}
    summary_bank, summary_dim, _ = load_summary_text_embedding_bank(
        str(args.summary_embeddings), allowed_sample_ids=allowed_ids
    )
    top_k = len(records[0]["evidence_state"]["evidence"])
    datasets = build_datasets(
        records,
        top_k,
        tuple(meta["price_features"]),
        summary_text_embeddings=summary_bank,
        summary_text_dim=summary_dim,
        class_names=tuple(meta["class_names"]),
    )
    if len(datasets["test"]) != 0:
        raise RuntimeError(f"Test rows unexpectedly loaded for {dataset}")
    return datasets, top_k, len(meta["class_names"])


def encode_split(model, dataset, split: str, device: torch.device, batch_size: int) -> dict[str, Any]:
    loader = DataLoader(dataset[split], batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
    ids, labels, vectors, logits_rows = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            x_price, evidence, events, y = collate_to_device(batch, device)
            logits, embedding = model(
                x_price, evidence, events, return_embedding=True, use_retrieval=False
            )
            vectors.append(embedding.detach().cpu().numpy().astype(np.float32))
            logits_rows.append(logits.cpu().numpy().astype(np.float32))
            labels.extend(y.cpu().numpy().astype(int).tolist())
            ids.extend(str(row["sample_id"]) for row in dataset[split].records[len(ids) : len(ids) + len(y)])
    if not vectors:
        return {"ids": [], "labels": np.empty((0,), dtype=np.int64), "vectors": np.empty((0, 1)), "logits": np.empty((0, 1))}
    return {
        "ids": ids,
        "labels": np.asarray(labels, dtype=np.int64),
        "vectors": normalize(np.concatenate(vectors, axis=0)),
        "logits": np.concatenate(logits_rows, axis=0),
    }


def normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8, None)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / np.clip(values.sum(axis=1, keepdims=True), 1e-8, None)


def fit_temperature(all_data: dict[str, dict[str, Any]]) -> float:
    logits, labels = [], []
    for dataset in SELECTION_DATASETS:
        val = all_data[dataset]["val"]
        midpoint = len(val["ids"]) // 2
        logits.append(val["logits"][:midpoint])
        labels.append(val["labels"][:midpoint])
    stacked_logits = np.concatenate(logits, axis=0)
    stacked_labels = np.concatenate(labels, axis=0)
    losses = []
    for temperature in TEMPERATURE_GRID:
        probabilities = softmax(stacked_logits / temperature)
        losses.append(float(-np.log(np.clip(probabilities[np.arange(len(stacked_labels)), stacked_labels], 1e-8, 1.0)).mean()))
    return float(TEMPERATURE_GRID[int(np.argmin(losses))])


def minmax(values: np.ndarray) -> np.ndarray:
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-8:
        return np.full_like(values, 0.5, dtype=np.float64)
    return (values - low) / (high - low)


def retrieve(
    query_index: int,
    query: dict[str, Any],
    train: dict[str, Any],
    weight: float,
    pool_k: int,
    k: int,
) -> dict[str, Any]:
    base_scores = train["vectors"] @ query["vector"]
    pool_order = np.argsort(-base_scores, kind="stable")[: min(pool_k, len(base_scores))]
    pool_scores = base_scores[pool_order]
    compatibility = query["probabilities"][train["labels"][pool_order]]
    combined = minmax(pool_scores) + float(weight) * compatibility
    order = np.argsort(-combined, kind="stable")[: min(k, len(pool_order))]
    selected = pool_order[order]
    return {
        "query_index": int(query_index),
        "pool_indices": pool_order,
        "selected_indices": selected,
        "pool_scores": pool_scores,
        "selected_scores": combined[order],
        "compatibility": compatibility[order],
    }


def vote(labels: np.ndarray, scores: np.ndarray) -> int:
    counts = Counter(int(label) for label in labels)
    top = max(counts.values())
    tied = [label for label, count in counts.items() if count == top]
    if len(tied) == 1:
        return int(tied[0])
    return int(max(tied, key=lambda label: (float(scores[labels == label].sum()), -label)))


def evaluate_queries(query_data, train_data, positions: list[int], weight: float, pool_k: int, k: int, dataset: str):
    truths, predictions, purity, coverage, overlaps = [], [], [], [], []
    audit = []
    for query_index in positions:
        query = {
            "vector": query_data["vectors"][query_index],
            "probabilities": query_data["probabilities"][query_index],
        }
        result = retrieve(query_index, query, train_data, weight, pool_k, k)
        selected = result["selected_indices"]
        labels = train_data["labels"][selected]
        truth = int(query_data["labels"][query_index])
        predictions.append(vote(labels, result["selected_scores"]))
        truths.append(truth)
        purity.append(float(np.mean(labels == truth)))
        coverage.append(float(np.any(labels == truth)))
        baseline = set(result["pool_indices"][:k].tolist())
        overlaps.append(float(len(baseline.intersection(selected)) / max(1, len(selected))))
        if len(audit) < 200:
            audit.append({
                "dataset": dataset,
                "query_id": query_data["ids"][query_index],
                "truth": truth,
                "selected_ids": [train_data["ids"][int(index)] for index in selected],
                "selected_labels": labels.astype(int).tolist(),
                "selected_scores": result["selected_scores"].astype(float).tolist(),
                "selected_compatibility": result["compatibility"].astype(float).tolist(),
                "baseline_overlap": overlaps[-1],
            })
    classes = sorted(set(query_data["labels"].tolist()) | set(train_data["labels"].tolist()))
    return {
        "n": len(truths),
        "macro_f1_vote": float(f1_score(truths, predictions, labels=classes, average="macro", zero_division=0)),
        "topk_label_purity": float(np.mean(purity)),
        "topk_label_coverage": float(np.mean(coverage)),
        "mean_topk_overlap_with_recall": float(np.mean(overlaps)),
        "truths": truths,
        "predictions": predictions,
        "audit": audit,
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        metric: float(np.mean([row[metric] for row in rows]))
        for metric in ("macro_f1_vote", "topk_label_purity", "topk_label_coverage", "mean_topk_overlap_with_recall")
    }


def mcnemar_exact(corrected: int, harmful: int) -> dict[str, Any]:
    from math import comb
    discordant = corrected + harmful
    if discordant == 0:
        return {"corrected": 0, "harmful": 0, "discordant": 0, "p": 1.0}
    tail = sum(comb(discordant, index) for index in range(min(corrected, harmful) + 1))
    return {
        "corrected": int(corrected),
        "harmful": int(harmful),
        "discordant": int(discordant),
        "p": float(min(1.0, 2.0 * tail * (0.5 ** discordant))),
    }


def paired_block_bootstrap(
    paired: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    reps: int,
    block_length: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(reps):
        dataset_deltas = []
        for truth, baseline, candidate in paired.values():
            n = len(truth)
            starts = np.arange(max(1, n - block_length + 1))
            chosen = rng.choice(starts, size=int(np.ceil(n / block_length)), replace=True)
            indices = np.concatenate(
                [np.arange(start, min(start + block_length, n)) for start in chosen]
            )[:n]
            base_f1 = f1_score(truth[indices], baseline[indices], average="macro", zero_division=0)
            candidate_f1 = f1_score(truth[indices], candidate[indices], average="macro", zero_division=0)
            dataset_deltas.append(float(candidate_f1 - base_f1))
        values.append(float(np.mean(dataset_deltas)))
    values = np.asarray(values, dtype=np.float64)
    return {
        "reps": int(reps),
        "block_length": int(block_length),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
    }


def protocol(args: argparse.Namespace, weights: list[float]) -> dict[str, Any]:
    payload = {
        "experiment": "canonical_probability_anchor_reranker_v1",
        "datasets": list(DATASETS),
        "selection_datasets": list(SELECTION_DATASETS),
        "negative_control_datasets": list(NEGATIVE_CONTROL_DATASETS),
        "seeds": list(SEEDS),
        "architecture": "canonical patch+daily+frequency+DeepSeek-summary z_fused",
        "first_stage": "train-only z_fused cosine top-M",
        "second_stage": "within-pool normalized z_fused score plus encoder probability for candidate label",
        "pool_k": args.pool_k,
        "k": args.k,
        "weights": weights,
        "temperature_grid": list(TEMPERATURE_GRID),
        "selection": "validation first half, eligible-dataset equal mean macro-F1 vote; tie purity then coverage",
        "evaluation": "validation second half with one locked weight",
        "summary_embeddings_sha256": file_sha256(args.summary_embeddings),
        "canonical_manifest_sha256": file_sha256(args.canonical_manifest),
        "split_manifest_sha256": file_sha256(args.manifest),
        "test_used": False,
        "new_api_calls": 0,
        "seed": args.seed,
        "bootstrap_reps": args.bootstrap_reps,
    }
    return {**payload, "protocol_sha256": stable_hash(payload)}


def main() -> int:
    args = parse_args()
    weights = [float(value.strip()) for value in args.weights.split(",") if value.strip()]
    if not weights or any(value < 0 for value in weights):
        raise ValueError("weights must be non-negative and non-empty")
    if args.pool_k < args.k or args.k < 1:
        raise ValueError("Require pool_k >= k >= 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; refusing CPU fallback")
    device = torch.device(args.device)
    canonical = json.loads(args.canonical_manifest.read_text(encoding="utf-8"))
    if canonical.get("selected_family") != "patch_daily_freq" or canonical.get("test_used") is not False:
        raise RuntimeError("Canonical manifest is not the locked development-only patch_daily_freq backbone")
    args.output.mkdir(parents=True, exist_ok=True)
    locked_protocol = protocol(args, weights)
    write_json(args.output / "protocol.json", locked_protocol)
    all_data: dict[str, dict[str, Any]] = {}
    for dataset in DATASETS:
        datasets, top_k, _classes = load_dataset(dataset, args)
        per_seed = []
        for seed in SEEDS:
            model = load_model(canonical, dataset, seed, top_k, device)
            train = encode_split(model, datasets, "train", device, args.batch_size)
            val = encode_split(model, datasets, "val", device, args.batch_size)
            per_seed.append((train, val))
            del model
            torch.cuda.empty_cache()
        train_ids = per_seed[0][0]["ids"]
        val_ids = per_seed[0][1]["ids"]
        if any(item[0]["ids"] != train_ids or item[1]["ids"] != val_ids for item in per_seed[1:]):
            raise RuntimeError(f"Seed sample order mismatch for {dataset}")
        train = {
            "ids": train_ids,
            "labels": per_seed[0][0]["labels"],
            "vectors": normalize(np.mean([item[0]["vectors"] for item in per_seed], axis=0)),
        }
        val_logits = np.mean([item[1]["logits"] for item in per_seed], axis=0)
        val = {
            "ids": val_ids,
            "labels": per_seed[0][1]["labels"],
            "vectors": normalize(np.mean([item[1]["vectors"] for item in per_seed], axis=0)),
            "logits": val_logits,
        }
        all_data[dataset] = {"train": train, "val": val}
        print(json.dumps({"dataset": dataset, "train": len(train_ids), "val": len(val_ids)}), flush=True)

    temperature = fit_temperature(all_data)
    for dataset in DATASETS:
        all_data[dataset]["val"]["probabilities"] = softmax(
            all_data[dataset]["val"]["logits"] / temperature
        )

    grid = []
    for weight in weights:
        rows = []
        for dataset in DATASETS:
            data = all_data[dataset]
            midpoint = len(data["val"]["ids"]) // 2
            metrics = evaluate_queries(data["val"], data["train"], list(range(midpoint)), weight, args.pool_k, args.k, dataset)
            rows.append({"dataset": dataset, **{key: value for key, value in metrics.items() if key not in {"truths", "predictions", "audit"}}})
        eligible = [row for row in rows if row["dataset"] in SELECTION_DATASETS]
        grid.append({"weight": weight, "selection": aggregate(eligible), "all": aggregate(rows), "datasets": rows})
    selected = max(grid, key=lambda row: (row["selection"]["macro_f1_vote"], row["selection"]["topk_label_purity"], row["selection"]["topk_label_coverage"], -row["weight"]))
    locked_weight = float(selected["weight"])
    write_json(args.output / "calibration_grid.json", {"rows": grid, "selected_weight": locked_weight})

    select_rows = []
    baseline_select_rows = []
    audit_rows = []
    paired = {}
    for dataset in DATASETS:
        data = all_data[dataset]
        midpoint = len(data["val"]["ids"]) // 2
        metrics = evaluate_queries(data["val"], data["train"], list(range(midpoint, len(data["val"]["ids"]))), locked_weight, args.pool_k, args.k, dataset)
        baseline_metrics = evaluate_queries(data["val"], data["train"], list(range(midpoint, len(data["val"]["ids"]))), 0.0, args.pool_k, args.k, dataset)
        select_rows.append({"dataset": dataset, **{key: value for key, value in metrics.items() if key not in {"truths", "predictions", "audit"}}})
        baseline_select_rows.append({"dataset": dataset, **{key: value for key, value in baseline_metrics.items() if key not in {"truths", "predictions", "audit"}}})
        audit_rows.extend(metrics["audit"])
        paired[dataset] = (
            np.asarray(metrics["truths"], dtype=np.int64),
            np.asarray(baseline_metrics["predictions"], dtype=np.int64),
            np.asarray(metrics["predictions"], dtype=np.int64),
        )
    selection = aggregate([row for row in select_rows if row["dataset"] in SELECTION_DATASETS])
    baseline_selection = aggregate([row for row in baseline_select_rows if row["dataset"] in SELECTION_DATASETS])
    all_metrics = aggregate(select_rows)
    baseline_all = aggregate(baseline_select_rows)
    paired_selection = {dataset: paired[dataset] for dataset in SELECTION_DATASETS}
    corrected = sum(int(np.sum((base != truth) & (candidate == truth))) for truth, base, candidate in paired_selection.values())
    harmful = sum(int(np.sum((base == truth) & (candidate != truth))) for truth, base, candidate in paired_selection.values())
    baseline_grid = next(row for row in grid if row["weight"] == 0.0)
    result = {
        "protocol_sha256": locked_protocol["protocol_sha256"],
        "selected_weight": locked_weight,
        "temperature": temperature,
        "calibration_selection": selected["selection"],
        "baseline_calibration_selection": baseline_grid["selection"],
        "calibration_delta_macro_f1_vote": selected["selection"]["macro_f1_vote"] - baseline_grid["selection"]["macro_f1_vote"],
        "select_selection_datasets": selection,
        "select_baseline_selection_datasets": baseline_selection,
        "select_all_datasets": all_metrics,
        "select_baseline_all_datasets": baseline_all,
        "select_paired_block_bootstrap": paired_block_bootstrap(
            paired_selection, args.bootstrap_reps, 10, args.seed
        ),
        "select_mcnemar": mcnemar_exact(corrected, harmful),
        "select_rows": select_rows,
        "test_used": False,
        "query_labels_used_for_reranking": False,
        "candidate_labels_used": True,
    }
    write_json(args.output / "locked_policy.json", {
        "protocol_sha256": locked_protocol["protocol_sha256"],
        "selected_weight": locked_weight,
        "temperature": temperature,
        "pool_k": args.pool_k,
        "k": args.k,
        "selection_split": "validation_first_half",
        "evaluation_split": "validation_second_half",
        "selection_datasets": list(SELECTION_DATASETS),
        "negative_control_datasets": list(NEGATIVE_CONTROL_DATASETS),
        "test_used": False,
    })
    write_json(args.output / "select_summary.json", result)
    write_jsonl(args.output / "select_retrieval_audit.jsonl", audit_rows)
    print(json.dumps({"selected_weight": locked_weight, "selection": selection, "all": all_metrics}, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
