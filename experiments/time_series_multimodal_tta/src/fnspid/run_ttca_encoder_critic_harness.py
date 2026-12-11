from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
for path in (FNSPID_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from llm_evidence_client import OpenAICompatibleLLMClient, load_env_files  # noqa: E402
from run_ttca_general_adapter_bank import labels_for, split_records, windows_for  # noqa: E402
from strict_ttca_protocol import DEFAULT_STRICT_DATASETS, load_manifest, manifest_hash, split_csv, stable_hash, write_json, write_jsonl  # noqa: E402
from train_structured_only import load_timecap_records, timecap_dataset_metadata  # noqa: E402
import ttt_structured_only as tta  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[4]
RUNS_ROOT = REPO_ROOT / "experiments/time_series_multimodal_tta/runs_timecap_ttca"
CLEAN_ROOT = RUNS_ROOT / "ttca_clean_two_expert_v1"
DEFAULT_OUTPUT = RUNS_ROOT / "ttca_encoder_critic_harness_v1"
DEFAULT_MANIFEST = RUNS_ROOT / "ttca_original_split_protocol/original_train_val_test_single_val_v1/split_manifest.json"
ROUND0_ROOT = RUNS_ROOT / "ttca_strict_llm_predictions"
ROUND0_PATHS = {
    "val": ROUND0_ROOT / "original_val_promptcast_summary_deepseek_no_examples/val_llm_predictions.jsonl",
    "final_test": ROUND0_ROOT / "original_test_promptcast_summary_deepseek_no_examples/final_test_llm_predictions.jsonl",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the strict TTCA encoder-critic DeepSeek harness.")
    parser.add_argument("--stage", choices=["generate", "select", "evaluate"], required=True)
    parser.add_argument("--split", choices=["val", "final_test"], default="val")
    parser.add_argument("--datasets", default=",".join(DEFAULT_STRICT_DATASETS))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--clean_root", default=str(CLEAN_ROOT))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--round0_predictions", default="")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--base_url", default="")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max_tokens", type=int, default=600)
    parser.add_argument("--summary_chars", type=int, default=1400)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--store_prompts", action="store_true", default=False)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n")


def load_env() -> None:
    load_env_files([Path.cwd() / ".env", REPO_ROOT / ".env"])


def round0_path(args: argparse.Namespace, split: str) -> Path:
    return Path(args.round0_predictions) if args.round0_predictions else ROUND0_PATHS[split]


def load_predictions(path: Path) -> dict[str, int]:
    out = {}
    for row in read_jsonl(path):
        if row.get("llm_pred") is not None and not row.get("error"):
            out[str(row["sample_id"])] = int(row["llm_pred"])
    return out


def class_names(dataset: str) -> tuple[str, ...]:
    return tuple(str(value) for value in timecap_dataset_metadata(dataset)["class_names"])


def load_split(args: argparse.Namespace, dataset: str, split: str, include_labels: bool) -> dict[str, Any]:
    manifest = load_manifest(Path(args.manifest))
    records, _ = load_timecap_records(dataset, args.data_root)
    selected = split_records(manifest, {str(row["sample_id"]): row for row in records}, dataset)[split]
    ids = np.asarray([str(row["sample_id"]) for row in selected])
    names = tuple(timecap_dataset_metadata(dataset)["price_features"])
    windows = windows_for(selected, names)
    banks = []
    for seed in (2022, 2024, 2026):
        payload = np.load(Path(args.clean_root) / f"encoder_bank/ttca_general_adapter_v2_seed{seed}/{dataset}/{split}.npz", allow_pickle=False)
        if list(payload["sample_ids"].astype(str)) != list(ids):
            raise RuntimeError(f"{dataset}/{split} v2 bank ids do not match manifest")
        banks.append({key: np.asarray(payload[key]) for key in ("encoder_probs", "base_probs", "expert_probs", "cache_probs")})
    result = {
        "records": selected,
        "sample_ids": ids,
        "feature_names": names,
        "windows": windows,
        "encoder_probs": np.mean([row["encoder_probs"] for row in banks], axis=0),
        "base_probs": np.mean([row["base_probs"] for row in banks], axis=0),
        "expert_probs": np.mean([row["expert_probs"] for row in banks], axis=0),
        "cache_probs": np.mean([row["cache_probs"] for row in banks], axis=0),
        "seed_encoder_pred": np.stack([row["encoder_probs"].argmax(1) for row in banks], axis=1),
    }
    if include_labels:
        result["labels"] = labels_for(selected)
    return result


def probability_row(prob: np.ndarray, names: tuple[str, ...]) -> dict[str, float]:
    return {names[idx]: round(float(value), 4) for idx, value in enumerate(prob)}


def multiscale_signals(window: np.ndarray, names: tuple[str, ...]) -> list[dict[str, Any]]:
    rows = []
    recent_start = max(0, len(window) - max(3, len(window) // 4))
    for idx, name in enumerate(names):
        values = np.asarray(window[:, idx], dtype=float)
        scale = float(np.std(values)) + 1e-6
        rows.append(
            {
                "feature": name,
                "last": round(float(values[-1]), 4),
                "full_change_in_window_std": round(float((values[-1] - values[0]) / scale), 3),
                "recent_change_in_window_std": round(float((values[-1] - values[recent_start]) / scale), 3),
                "recent_vs_early_mean_in_window_std": round(float((values[recent_start:].mean() - values[: max(2, len(values) // 4)].mean()) / scale), 3),
            }
        )
    return rows


def tool_packet(data: dict[str, Any], idx: int, dataset: str) -> dict[str, Any]:
    names = class_names(dataset)
    ensemble = data["encoder_probs"][idx]
    sorted_prob = np.sort(ensemble)
    entropy = -float(np.sum(ensemble * np.log(np.clip(ensemble, 1e-8, None)))) / math.log(len(ensemble))
    seed_votes = data["seed_encoder_pred"][idx]
    return {
        "multiscale_trend_tool": multiscale_signals(data["windows"][idx], data["feature_names"]),
        "branch_audit_tool": {
            "base_encoder": probability_row(data["base_probs"][idx], names),
            "domain_context_head": probability_row(data["expert_probs"][idx], names),
            "train_only_retrieval_memory": probability_row(data["cache_probs"][idx], names),
        },
        "consensus_tool": {
            "v2_ensemble": probability_row(ensemble, names),
            "v2_label": names[int(np.argmax(ensemble))],
            "confidence": round(float(ensemble.max()), 4),
            "margin": round(float(sorted_prob[-1] - sorted_prob[-2]), 4),
            "normalized_entropy": round(entropy, 4),
            "seed_vote_labels": [names[int(value)] for value in seed_votes],
        },
    }


def messages(dataset: str, summary: str, initial_label: str, packet: dict[str, Any]) -> list[dict[str, str]]:
    names = class_names(dataset)
    system = (
        "You are the second-round critic in a locked time-series forecasting harness. "
        "An earlier DeepSeek call made an initial forecast. Deterministic encoder tools now provide numeric evidence. "
        "Reconcile them cautiously; do not blindly copy the encoder and do not use future data. Return JSON only."
    )
    user = {
        "dataset": dataset,
        "allowed_labels": list(names),
        "round0_deepseek_label": initial_label,
        "historical_summary": summary,
        "encoder_tool_results": packet,
        "decision_rules": [
            "Keep the initial label when encoder evidence is weak, unstable, or internally contradictory.",
            "Revise only when concrete multiscale or branch evidence supports another allowed label.",
            "confidence must be between 0 and 1.",
        ],
        "output_schema": {"final_label": "one allowed label", "action": "keep or revise", "confidence": 0.0, "trusted_signal": "short tool name", "reason": "under 30 words"},
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user, ensure_ascii=True, sort_keys=True)}]


def extract_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("response is not a JSON object")
    return value


def deterministic_sample_seed(base_seed: int, dataset: str, sample_id: str, prompt_sha256: str) -> int:
    digest = stable_hash(
        {
            "base_seed": int(base_seed),
            "dataset": dataset,
            "sample_id": sample_id,
            "prompt_sha256": prompt_sha256,
        }
    )
    return int(digest[:8], 16) % 2_147_483_647


def call_one(client: OpenAICompatibleLLMClient, prepared: dict[str, Any], retries: int, seed: int) -> dict[str, Any]:
    error = None
    for attempt in range(retries + 1):
        try:
            response = client.chat(prepared["messages"], response_format={"type": "json_object"}, seed=seed)
            choice = response["choices"][0]["message"]["content"]
            payload = extract_json(choice)
            names = prepared["class_names"]
            label = str(payload.get("final_label", "")).strip().lower()
            lookup = {name.lower(): idx for idx, name in enumerate(names)}
            if label not in lookup:
                raise ValueError(f"invalid final_label: {label!r}")
            confidence = min(1.0, max(0.0, float(payload.get("confidence", 0.0))))
            return {**prepared["row"], "round1_pred": int(lookup[label]), "round1_label": names[lookup[label]], "action": "revise" if lookup[label] != prepared["row"]["round0_pred"] else "keep", "confidence": confidence, "trusted_signal": str(payload.get("trusted_signal", ""))[:120], "reason": str(payload.get("reason", ""))[:300], "raw_response": choice[:2000], "usage": response.get("usage", {}), "error": None}
        except Exception as exc:  # API errors are persisted for auditable resume.
            error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(3.0 * (2**attempt))
    return {**prepared["row"], "round1_pred": None, "error": error}


def generate(args: argparse.Namespace) -> int:
    load_env()
    key = os.getenv("OPENAI_API_KEY", "")
    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "")
    if not key or not base_url:
        raise RuntimeError("DeepSeek harness requires OPENAI_API_KEY and OPENAI_BASE_URL")
    output = Path(args.output_root)
    raw_path = output / f"raw/{args.split}.jsonl"
    prompt_path = output / f"prompts/{args.split}.jsonl"
    latest = {str(row["sample_id"]): row for row in read_jsonl(raw_path)}
    done = {sample_id for sample_id, row in latest.items() if row.get("round1_pred") is not None and not row.get("error")}
    round0 = load_predictions(round0_path(args, args.split))
    summaries = tta.load_timecap_summary_text_bank(args.data_root, split_csv(args.datasets), max_chars=args.summary_chars)
    prepared = []
    for dataset in split_csv(args.datasets):
        data = load_split(args, dataset, args.split, include_labels=False)
        names = class_names(dataset)
        for idx, sample_id in enumerate(data["sample_ids"].astype(str)):
            if sample_id not in round0:
                raise RuntimeError(f"Missing Round-0 DeepSeek prediction: {sample_id}")
            encoder_pred = int(np.argmax(data["encoder_probs"][idx]))
            if encoder_pred == int(round0[sample_id]) or sample_id in done:
                continue
            packet = tool_packet(data, idx, dataset)
            msg = messages(dataset, summaries.get(sample_id, ""), names[int(round0[sample_id])], packet)
            prompt_sha256 = stable_hash(msg)
            row = {"dataset": dataset, "sample_id": sample_id, "split": args.split, "round0_pred": int(round0[sample_id]), "encoder_pred": encoder_pred, "encoder_confidence": float(data["encoder_probs"][idx].max()), "prompt_sha256": prompt_sha256, "tool_packet_sha256": stable_hash(packet), "model": args.model, "strict_manifest_sha256": manifest_hash(Path(args.manifest)), "llm_seed": deterministic_sample_seed(args.seed, dataset, sample_id, prompt_sha256)}
            prepared.append({"row": row, "messages": msg, "class_names": names})
    if args.limit is not None:
        prepared = prepared[: max(0, int(args.limit))]
    client = OpenAICompatibleLLMClient(
        base_url=base_url,
        model=args.model,
        api_key=key,
        timeout=args.timeout,
        temperature=0.0,
        max_tokens=args.max_tokens,
        extra_payload={"thinking": {"type": "disabled"}},
    )
    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, min(4, args.workers))) as pool:
        futures = {
            pool.submit(call_one, client, item, args.retries, int(item["row"]["llm_seed"])): item
            for item in prepared
        }
        for future in as_completed(futures):
            item = futures[future]
            result = future.result()
            append_jsonl(raw_path, result)
            if args.store_prompts:
                append_jsonl(prompt_path, {**item["row"], "messages": item["messages"]})
            completed += int(result.get("round1_pred") is not None)
            if completed % 25 == 0:
                print(json.dumps({"split": args.split, "completed": completed, "scheduled": len(prepared)}), flush=True)
    summary = {"stage": "generate", "split": args.split, "model": args.model, "scheduled": len(prepared), "completed_this_run": completed, "total_success": len({str(row["sample_id"]) for row in read_jsonl(raw_path) if row.get("round1_pred") is not None and not row.get("error")}), "round0_predictions": str(round0_path(args, args.split)), "call_gate": "round0_pred != aggregate_v2_encoder_pred", "uses_labels": False}
    write_json(output / f"generate_{args.split}_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=True, indent=2), flush=True)
    return 0 if completed == len(prepared) else 2


def hard_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {"f1_macro": float(f1_score(y, pred, average="macro")), "accuracy": float(accuracy_score(y, pred))}


def apply_policy(round0: np.ndarray, encoder: np.ndarray, rows: dict[str, dict], ids: list[str], policy: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    pred = round0.copy()
    adopted = np.zeros(len(pred), dtype=bool)
    for idx, sample_id in enumerate(ids):
        row = rows.get(sample_id)
        if row is None or row.get("round1_pred") is None:
            continue
        changed = int(row["round1_pred"]) != int(round0[idx])
        accept = policy["mode"] == "direct" or changed
        accept &= float(row.get("confidence", 0.0)) >= float(policy.get("confidence", 0.0))
        if policy.get("encoder_confirmed", False):
            accept &= int(row["round1_pred"]) == int(encoder[idx])
        if accept:
            pred[idx] = int(row["round1_pred"])
            adopted[idx] = changed
    return pred, adopted


def split_arrays(args: argparse.Namespace, split: str, include_labels: bool) -> dict[str, dict[str, Any]]:
    round0 = load_predictions(round0_path(args, split))
    rows = {str(row["sample_id"]): row for row in read_jsonl(Path(args.output_root) / f"raw/{split}.jsonl") if row.get("round1_pred") is not None and not row.get("error")}
    out = {}
    for dataset in split_csv(args.datasets):
        data = load_split(args, dataset, split, include_labels=include_labels)
        ids = data["sample_ids"].astype(str).tolist()
        out[dataset] = {**data, "ids": ids, "round0": np.asarray([round0[item] for item in ids], dtype=int), "encoder": data["encoder_probs"].argmax(1), "rows": rows}
    return out


def candidate_grid() -> list[dict[str, Any]]:
    rows = []
    for mode in ("direct", "changed_only"):
        for threshold in (0.0, 0.55, 0.65, 0.75):
            for confirmed in (False, True):
                rows.append({"mode": mode, "confidence": threshold, "encoder_confirmed": confirmed})
    return rows


def evaluate_candidate(data: dict[str, dict[str, Any]], policy: dict[str, Any]) -> dict[str, Any]:
    per_dataset, harmful, corrected, adopted_n = {}, 0, 0, 0
    for dataset, row in data.items():
        pred, adopted = apply_policy(row["round0"], row["encoder"], row["rows"], row["ids"], policy)
        y = row["labels"]
        per_dataset[dataset] = hard_metrics(y, pred)
        harmful += int(np.sum(adopted & (row["round0"] == y) & (pred != y)))
        corrected += int(np.sum(adopted & (row["round0"] != y) & (pred == y)))
        adopted_n += int(adopted.sum())
    return {**policy, "mean_f1": float(np.mean([value["f1_macro"] for value in per_dataset.values()])), "mean_accuracy": float(np.mean([value["accuracy"] for value in per_dataset.values()])), "adopted_n": adopted_n, "corrected_n": corrected, "harmful_n": harmful, "per_dataset": per_dataset}


def static_grid(data: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for threshold in (0.0, 0.4, 0.5, 0.6, 0.7, 0.8):
        per_dataset = {}
        for dataset, row in data.items():
            pred = row["round0"].copy()
            mask = (row["round0"] != row["encoder"]) & (row["encoder_probs"].max(1) >= threshold)
            pred[mask] = row["encoder"][mask]
            per_dataset[dataset] = hard_metrics(row["labels"], pred)
        output.append({"encoder_confidence": threshold, "mean_f1": float(np.mean([value["f1_macro"] for value in per_dataset.values()])), "per_dataset": per_dataset})
    return output


def prediction_rows(data: dict[str, dict[str, Any]], policy: dict[str, Any], split: str, model: str, manifest_sha: str) -> list[dict[str, Any]]:
    output = []
    for dataset, row in data.items():
        pred, _ = apply_policy(row["round0"], row["encoder"], row["rows"], row["ids"], policy)
        for sample_id, value in zip(row["ids"], pred):
            output.append({"dataset": dataset, "sample_id": sample_id, "split": split, "llm_pred": int(value), "model": model, "prediction_source": "deepseek_encoder_critic_harness_v1", "strict_manifest_sha256": manifest_sha})
    return output


def select(args: argparse.Namespace) -> int:
    output = Path(args.output_root)
    data = split_arrays(args, "val", include_labels=True)
    candidates = [evaluate_candidate(data, policy) for policy in candidate_grid()]
    selected = max(candidates, key=lambda row: (row["mean_f1"], -row["harmful_n"], -row["adopted_n"]))
    static_rows = static_grid(data)
    static_selected = max(static_rows, key=lambda row: row["mean_f1"])
    baseline = {dataset: {"round0": hard_metrics(row["labels"], row["round0"]), "encoder": hard_metrics(row["labels"], row["encoder"])} for dataset, row in data.items()}
    locked = {"protocol": "ttca_encoder_critic_harness_v1", "selection_split": "val", "call_gate": "round0_pred != aggregate_v2_encoder_pred", "selected_policy": {key: selected[key] for key in ("mode", "confidence", "encoder_confirmed")}, "selected_val": selected, "static_selected": static_selected, "baseline_val": baseline, "model": args.model, "strict_manifest_sha256": manifest_hash(Path(args.manifest)), "uses_final_test": False}
    write_json(output / "locked_policy.json", locked)
    write_jsonl(output / "val_harness_predictions.jsonl", prediction_rows(data, locked["selected_policy"], "val", args.model, locked["strict_manifest_sha256"]))
    write_json(output / "val_candidate_grid.json", {"harness": candidates, "static": static_rows})
    print(json.dumps({"selected_policy": locked["selected_policy"], "selected_val_mean_f1": selected["mean_f1"], "static_val_mean_f1": static_selected["mean_f1"]}, ensure_ascii=True, indent=2), flush=True)
    return 0


def evaluate(args: argparse.Namespace) -> int:
    output = Path(args.output_root)
    locked = json.loads((output / "locked_policy.json").read_text(encoding="utf-8"))
    if locked["strict_manifest_sha256"] != manifest_hash(Path(args.manifest)):
        raise RuntimeError("Locked policy manifest mismatch")
    data = split_arrays(args, "final_test", include_labels=True)
    harness = evaluate_candidate(data, locked["selected_policy"])
    static_threshold = float(locked["static_selected"]["encoder_confidence"])
    static_rows = static_grid(data)
    static = next(row for row in static_rows if float(row["encoder_confidence"]) == static_threshold)
    baseline = {dataset: {"round0": hard_metrics(row["labels"], row["round0"]), "encoder": hard_metrics(row["labels"], row["encoder"])} for dataset, row in data.items()}
    result = {"protocol": locked["protocol"], "status": "ok", "locked_policy": locked["selected_policy"], "harness_final": harness, "static_final": static, "baseline_final": baseline, "final_labels_used_only_for_metrics": True, "uses_final_for_selection": False}
    write_json(output / "final_metrics.json", result)
    rows = prediction_rows(data, locked["selected_policy"], "final_test", args.model, locked["strict_manifest_sha256"])
    write_jsonl(output / "final_test_harness_predictions.jsonl", rows)
    print(json.dumps({"harness_mean_f1": harness["mean_f1"], "static_mean_f1": static["mean_f1"], "corrected_n": harness["corrected_n"], "harmful_n": harness["harmful_n"]}, ensure_ascii=True, indent=2), flush=True)
    return 0


def main() -> int:
    args = parse_args()
    if args.stage == "generate":
        return generate(args)
    if args.stage == "select":
        return select(args)
    return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
