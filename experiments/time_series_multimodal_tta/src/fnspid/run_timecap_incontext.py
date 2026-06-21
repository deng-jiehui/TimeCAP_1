from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from llm_evidence_client import load_env_files

try:
    from .common import IC_JSONL, LABEL_NAMES, REPO_ROOT, read_jsonl, write_json, write_jsonl
    from .run_incontext import chat_completion_text, parse_label_text
    from .train_structured_only import (
        TIMECAP_FINANCE_DATASETS,
        TIMECAP_FINANCE_FEATURES,
        TIMECAP_FINANCE_LABEL_NAMES,
        MyStructuredModel,
        build_datasets,
        collate_to_device,
        load_event_context_feature_bank,
        load_summary_text_embedding_bank,
        load_timecap_finance_records,
        parse_price_features,
    )
except ImportError:
    from common import IC_JSONL, LABEL_NAMES, REPO_ROOT, read_jsonl, write_json, write_jsonl
    from run_incontext import chat_completion_text, parse_label_text
    from train_structured_only import (
        TIMECAP_FINANCE_DATASETS,
        TIMECAP_FINANCE_FEATURES,
        TIMECAP_FINANCE_LABEL_NAMES,
        MyStructuredModel,
        build_datasets,
        collate_to_device,
        load_event_context_feature_bank,
        load_summary_text_embedding_bank,
        load_timecap_finance_records,
        parse_price_features,
    )


DEFAULT_ENCODER_INPUT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "data"
    / "fnspid"
    / "fnspid_subset_llm_structured_reflect.jsonl"
)
DEFAULT_PRICE_CHECKPOINT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "fnspid_price_only_e20"
    / "best_model.pth"
)
DEFAULT_REFLECT_CHECKPOINT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "fnspid_llm_reflect_e20"
    / "best_model.pth"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a TimeCAP-style FNSPID pipeline: encoder embeddings -> top-k retrieval -> LLM in-context prompt."
    )
    parser.add_argument("--encoder_input", default=str(DEFAULT_ENCODER_INPUT))
    parser.add_argument("--prompt_input", default=str(IC_JSONL))
    parser.add_argument(
        "--timecap_dataset",
        choices=["none", *TIMECAP_FINANCE_DATASETS],
        default="none",
        help="Use an original TimeCAP finance dataset instead of FNSPID JSONL inputs.",
    )
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--checkpoint_summary",
        default=None,
        help="Optional summary.json for checkpoint architecture; defaults to checkpoint parent/summary.json.",
    )
    parser.add_argument("--retrieval_encoder", choices=["price", "structured"], default="price")
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="test")
    parser.add_argument("--example_k", type=int, default=4)
    parser.add_argument("--retrieval_scope", choices=["all", "same_ticker"], default="all")
    parser.add_argument("--prompt_mode", choices=["price", "news", "price_plus_news"], default="price_plus_news")
    parser.add_argument("--news_chars", type=int, default=500)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output_root", default=str(REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_fnspid_timecap_incontext"))
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=24)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry_backoff", type=float, default=2.0)
    parser.add_argument("--thinking_type", choices=["enabled", "disabled"], default="disabled")
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--dry_run", action="store_true", default=False)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--price_features", default="all")
    parser.add_argument(
        "--timeseries_tokenizer",
        choices=["daily", "patch", "phase"],
        default=None,
        help=(
            "daily: one token per time step; patch: sliding-window patch tokens; "
            "phase: periodic phase-grouped tokens."
        ),
    )
    parser.add_argument("--patch_encoder", choices=["daily", "patch", "phase"], default=None, help=argparse.SUPPRESS)
    parser.add_argument("--patch_len", type=int, default=16, help="Window length used only when --timeseries_tokenizer patch.")
    parser.add_argument("--patch_stride", type=int, default=8, help="Stride used only when --timeseries_tokenizer patch.")
    parser.add_argument("--phase_period", type=int, default=5, help="Period used only when --timeseries_tokenizer phase.")
    parser.add_argument("--fusion_mode", choices=["append", "gated_append", "sigmoid_gated_append", "token_transformer"], default="append")
    parser.add_argument("--summary_text_embedding_path", default=None)
    parser.add_argument("--event_context_path", default=None)
    args = parser.parse_args()
    if args.timeseries_tokenizer is None:
        args.timeseries_tokenizer = args.patch_encoder or "daily"
    elif args.patch_encoder is not None and args.patch_encoder != args.timeseries_tokenizer:
        raise ValueError("--timeseries_tokenizer and deprecated --patch_encoder disagree.")
    args.patch_encoder = args.timeseries_tokenizer
    return args


def choose_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment; refusing to fall back to CPU.")
    return torch.device("cuda")


def label_phrase(label_id: int, class_names: tuple[str, ...] | list[str] = LABEL_NAMES) -> str:
    return class_names[int(label_id)]


def render_timecap_finance_price_context(sample: dict) -> str:
    lines = [
        f"Target index: {sample['ticker']}",
        f"Prediction date: {sample['prediction_date']}",
        f"History window: {sample['history_window_start']} to {sample['history_window_end']}",
        "Daily rows:",
    ]
    for row in sample.get("x_price", []):
        values = ", ".join(
            f"{feature}={float(row.get(feature, 0.0) or 0.0):.6g}"
            for feature in TIMECAP_FINANCE_FEATURES
        )
        lines.append(f"{row.get('date', '')}: {values}")
    return "\n".join(lines)


def build_prompt_text(sample: dict, prompt_mode: str, news_chars: int) -> str:
    parts = [
        f"Ticker: {sample['ticker']}",
        f"Prediction date: {sample['prediction_date']}",
    ]
    if prompt_mode in {"price", "price_plus_news"}:
        parts.append("Price context:")
        parts.append(sample.get("price_context") or render_timecap_finance_price_context(sample))
    if prompt_mode in {"news", "price_plus_news"}:
        parts.append("Recent news:")
        news = sample.get("news_context", "")[:news_chars].strip()
        parts.append(news if news else "No news")
    return "\n".join(parts)


def system_prompt(class_names: tuple[str, ...] | list[str]) -> str:
    labels = ", ".join(class_names)
    return (
        "You are a cautious financial analyst. "
        "Use the retrieved examples only as calibration cases. "
        "Predict the next trading day's market direction. "
        f"Respond with exactly one label: {labels}."
    )


def user_prompt(
    example_texts: list[str],
    example_labels: list[int],
    query_text: str,
    class_names: tuple[str, ...] | list[str],
) -> str:
    chunks = [
        "This is a TimeCAP-style in-context prediction step.",
        "The encoder has retrieved similar training samples. Each example has the realized next-day label.",
        f"Here are {len(example_texts)} retrieved examples.",
    ]
    for idx, (text, label) in enumerate(zip(example_texts, example_labels), start=1):
        chunks.append(f"Example {idx}:\n{text}\nOutcome: {label_phrase(label, class_names)}")
    chunks.append("Current sample:")
    chunks.append(query_text)
    chunks.append(f"Predict the current sample label. Respond with one of: {', '.join(class_names)}.")
    return "\n\n".join(chunks)


def load_prompt_records(path: Path) -> dict[str, dict]:
    return {row["sample_id"]: row for row in read_jsonl(path)}


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(denom, 1e-12)


def load_json(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_summary_path(args) -> Path | None:
    if args.checkpoint_summary:
        return Path(args.checkpoint_summary)
    if args.checkpoint:
        candidate = Path(args.checkpoint).parent / "summary.json"
        if candidate.exists():
            return candidate
    return None


def model_args(args, evidence_mode: str, summary: dict | None = None):
    class Args:
        pass

    summary = summary or {}
    model_cfg = summary.get("model", {}) if isinstance(summary.get("model"), dict) else {}
    cfg = Args()
    cfg.evidence_mode = model_cfg.get("evidence_mode", summary.get("evidence_mode", evidence_mode))
    cfg.d_model = int(model_cfg.get("d_model", args.d_model))
    cfg.n_heads = int(model_cfg.get("n_heads", args.n_heads))
    cfg.layers = int(model_cfg.get("layers", args.layers))
    cfg.dropout = float(model_cfg.get("dropout", args.dropout))
    cfg.timeseries_tokenizer = model_cfg.get(
        "timeseries_tokenizer",
        summary.get(
            "timeseries_tokenizer",
            model_cfg.get("patch_encoder", summary.get("patch_encoder", args.timeseries_tokenizer)),
        ),
    )
    cfg.patch_encoder = cfg.timeseries_tokenizer
    cfg.patch_len = int(model_cfg.get("patch_len", summary.get("patch_len", args.patch_len)))
    cfg.patch_stride = int(model_cfg.get("patch_stride", summary.get("patch_stride", args.patch_stride)))
    cfg.phase_period = int(model_cfg.get("phase_period", summary.get("phase_period", args.phase_period)))
    cfg.frequency_mode = model_cfg.get("frequency_mode", summary.get("frequency_mode", "none"))
    cfg.fusion_mode = model_cfg.get("fusion_mode", summary.get("fusion_mode", args.fusion_mode))
    cfg.gate_context = model_cfg.get("gate_context", "self")
    cfg.gate_floor = float(model_cfg.get("gate_floor", 0.0) or 0.0)
    cfg.gate_init_bias = float(model_cfg.get("gate_init_bias", 0.0) or 0.0)
    event_mode = model_cfg.get("event_mode", summary.get("event_mode", "none"))
    cfg.event_mode = event_mode if event_mode == "timeline" else "none"
    cfg.event_text_embedding_dim = int(model_cfg.get("event_text_embedding_dim", 0) or 0)
    cfg.summary_text_mode = model_cfg.get("summary_text_mode", summary.get("summary_text_mode", "none"))
    cfg.summary_text_embedding_dim = int(model_cfg.get("summary_text_embedding_dim", 0) or 0)
    cfg.event_context_mode = model_cfg.get("event_context_mode", summary.get("event_context_mode", "none"))
    cfg.event_context_dim = int(model_cfg.get("event_context_dim", 0) or 0)
    cfg.num_classes = int(model_cfg.get("num_classes", len(summary.get("class_names", LABEL_NAMES))))
    return cfg


def load_checkpoint(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def load_records_and_metadata(args, summary: dict) -> tuple[list[dict], tuple[str, ...], tuple[str, ...], dict]:
    if args.timecap_dataset != "none":
        records = load_timecap_finance_records(args.timecap_dataset, args.timecap_data_root)
        price_features = parse_price_features(args.price_features, valid_features=TIMECAP_FINANCE_FEATURES)
        return records, price_features, TIMECAP_FINANCE_LABEL_NAMES, {
            "type": "timecap_finance",
            "dataset": args.timecap_dataset,
            "data_root": str(Path(args.timecap_data_root)),
        }

    records = list(read_jsonl(Path(args.encoder_input)))
    if not records:
        raise RuntimeError(f"No encoder records in {args.encoder_input}")
    price_features = tuple(summary.get("price_features") or parse_price_features(args.price_features))
    return records, price_features, LABEL_NAMES, {
        "type": "fnspid_jsonl",
        "encoder_input": str(Path(args.encoder_input)),
        "prompt_input": str(Path(args.prompt_input)),
    }


def build_embedding_bank(args, device: torch.device) -> tuple[list[dict], np.ndarray, dict]:
    summary = load_json(checkpoint_summary_path(args))
    records, price_features, class_names, data_source = load_records_and_metadata(args, summary)
    top_k = len(records[0]["evidence_state"]["evidence"])
    evidence_mode = summary.get("evidence_mode", "none" if args.retrieval_encoder == "price" else "structured")
    cfg = model_args(args, evidence_mode, summary=summary)
    summary_info = summary.get("summary_text_embeddings", {}) if isinstance(summary.get("summary_text_embeddings"), dict) else {}
    summary_path = args.summary_text_embedding_path or summary_info.get("path")
    summary_bank, summary_dim, loaded_summary_info = load_summary_text_embedding_bank(
        summary_path if cfg.summary_text_mode != "none" else None
    )
    if summary_dim:
        cfg.summary_text_embedding_dim = summary_dim
    event_context_info = summary.get("event_context_features", {}) if isinstance(summary.get("event_context_features"), dict) else {}
    event_context_path = args.event_context_path or event_context_info.get("path")
    event_context_bank, event_context_dim, loaded_event_context_info = load_event_context_feature_bank(
        event_context_path if cfg.event_context_mode != "none" else None
    )
    if event_context_dim:
        cfg.event_context_dim = event_context_dim
    datasets = build_datasets(
        records,
        top_k,
        price_features=price_features,
        summary_text_embeddings=summary_bank,
        summary_text_dim=summary_dim,
        event_context_features=event_context_bank,
        event_context_dim=event_context_dim,
        class_names=class_names,
    )

    checkpoint = Path(args.checkpoint) if args.checkpoint else (
        DEFAULT_PRICE_CHECKPOINT if args.retrieval_encoder == "price" else DEFAULT_REFLECT_CHECKPOINT
    )
    if not checkpoint.exists():
        raise FileNotFoundError(f"Missing encoder checkpoint: {checkpoint}")

    model = MyStructuredModel(cfg, top_k=top_k, num_price_features=len(price_features), num_classes=len(class_names)).float().to(device)
    model.load_state_dict(load_checkpoint(checkpoint, device), strict=True)
    model.eval()

    embeddings = []
    ordered_records = []
    with torch.no_grad():
        for split_name in ("train", "val", "test"):
            ds = datasets[split_name]
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)
            for batch_idx, batch in enumerate(loader):
                x_price, evidence, events, _labels = collate_to_device(batch, device)
                _logits, emb = model(
                    x_price,
                    evidence,
                    events,
                    return_embedding=True,
                    use_retrieval=False,
                )
                embeddings.append(emb.detach().cpu())
                start = batch_idx * args.batch_size
                ordered_records.extend(ds.records[start : start + emb.shape[0]])
    return ordered_records, torch.cat(embeddings, dim=0).numpy().astype(np.float32), {
        "class_names": list(class_names),
        "data_source": data_source,
        "price_features": list(price_features),
        "checkpoint": str(checkpoint),
        "checkpoint_summary": str(checkpoint_summary_path(args)) if checkpoint_summary_path(args) else None,
        "encoder_config": {
            "evidence_mode": cfg.evidence_mode,
            "timeseries_tokenizer": cfg.timeseries_tokenizer,
            "patch_len": cfg.patch_len,
            "patch_stride": cfg.patch_stride,
            "phase_period": cfg.phase_period,
            "fusion_mode": cfg.fusion_mode,
            "event_mode": cfg.event_mode,
            "summary_text_mode": cfg.summary_text_mode,
            "summary_text_embeddings": loaded_summary_info,
            "event_context_mode": cfg.event_context_mode,
            "event_context_features": loaded_event_context_info,
        },
    }


def retrieve(query_vec: np.ndarray, matrix: np.ndarray, candidates: list[dict], query_sample_id: str, query_ticker: str, k: int, scope: str) -> list[dict]:
    q = query_vec / max(float(np.linalg.norm(query_vec)), 1e-12)
    scores = matrix @ q
    order = np.argsort(-scores)
    retrieved = []
    for idx in order:
        candidate = candidates[int(idx)]
        if candidate["sample_id"] == query_sample_id:
            continue
        if candidate["split"] != "train":
            continue
        if scope == "same_ticker" and candidate["ticker"] != query_ticker:
            continue
        retrieved.append(
            {
                "sample_id": candidate["sample_id"],
                "label_id": int(candidate["label_id"]),
                "score": float(scores[int(idx)]),
                "ticker": candidate["ticker"],
            }
        )
        if len(retrieved) >= k:
            break
    return retrieved


def main() -> int:
    env_candidates = []
    custom_env = os.getenv("TIMECAP_ENV_FILE")
    if custom_env:
        env_candidates.append(Path(custom_env))
    env_candidates.extend([Path.cwd() / ".env", REPO_ROOT / ".env"])
    load_env_files(env_candidates)

    args = parse_args()
    np.random.seed(args.seed)
    device = choose_device()
    ordered_records, emb, metadata = build_embedding_bank(args, device)
    class_names = tuple(metadata["class_names"])
    if args.timecap_dataset != "none":
        prompt_by_id = {record["sample_id"]: record for record in ordered_records}
    else:
        prompt_by_id = load_prompt_records(Path(args.prompt_input))
    emb = normalize_rows(emb)
    emb_by_id = {record["sample_id"]: emb[idx] for idx, record in enumerate(ordered_records)}

    records = [
        row for row in ordered_records
        if args.split == "all" or row["split"] == args.split
    ]
    if args.limit is not None:
        records = records[: args.limit]

    run_name = args.run_name or (
        f"{metadata['data_source'].get('dataset', 'fnspid')}_timecap_ic_{args.retrieval_encoder}_{args.prompt_mode}"
        f"_k{args.example_k}_split{args.split}_seed{args.seed}"
    )
    run_dir = Path(args.output_root) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model_name = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    api_key = args.api_key or os.getenv(args.api_key_env, "")
    if not args.dry_run and not api_key:
        raise RuntimeError(f"Missing API key. Set {args.api_key_env} or pass --api-key.")

    rows = []
    y_true = []
    y_pred = []
    parse_failed = 0
    for record in records:
        prompt_record = prompt_by_id.get(record["sample_id"], record)
        query_text = build_prompt_text(prompt_record, args.prompt_mode, args.news_chars)
        retrieved = retrieve(
            query_vec=emb_by_id[record["sample_id"]],
            matrix=emb,
            candidates=ordered_records,
            query_sample_id=record["sample_id"],
            query_ticker=record["ticker"],
            k=args.example_k,
            scope=args.retrieval_scope,
        )
        example_texts = [
            build_prompt_text(prompt_by_id.get(item["sample_id"], item), args.prompt_mode, args.news_chars)
            for item in retrieved
        ]
        example_labels = [item["label_id"] for item in retrieved]
        system_text = system_prompt(class_names)
        user_text = user_prompt(example_texts, example_labels, query_text, class_names)

        response = "<dry-run>" if args.dry_run else ""
        error = None
        if not args.dry_run:
            try:
                response = chat_completion_text(
                    base_url=base_url,
                    api_key=api_key,
                    model=model_name,
                    system_prompt_text=system_text,
                    user_prompt_text=user_text,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    timeout=args.timeout,
                    top_p=args.top_p,
                    retries=args.retries,
                    retry_backoff=args.retry_backoff,
                    thinking_type=args.thinking_type,
                )
            except Exception as exc:
                error = str(exc)

        parsed = parse_label_text(response) if not args.dry_run else None
        if parsed is None:
            parse_failed += 1
        else:
            y_true.append(int(record["label_id"]))
            y_pred.append(parsed)

        rows.append(
            {
                "sample_id": record["sample_id"],
                "ticker": record["ticker"],
                "y_true": int(record["label_id"]),
                "y_pred": int(parsed) if parsed is not None else None,
                "retrieved": retrieved,
                "system_prompt": system_text,
                "user_prompt": user_text,
                "response_text": response,
                "error": error,
            }
        )
        if args.sleep:
            time.sleep(args.sleep)

    write_jsonl(run_dir / "responses.jsonl", rows)
    if args.dry_run:
        write_json(
            run_dir / "dry_run.json",
            {
                "num_prompts": len(rows),
                "run_name": run_name,
                "metadata": metadata,
                "example_k": args.example_k,
                "split": args.split,
            },
        )
        print(json.dumps({"run_dir": str(run_dir), "num_prompts": len(rows)}, ensure_ascii=True, indent=2))
        return 0

    metrics = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true else 0.0,
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")) if y_true else 0.0,
        "f1_micro": float(f1_score(y_true, y_pred, average="micro")) if y_true else 0.0,
        "parse_failed": int(parse_failed),
    }
    summary = {
        "dataset": metadata["data_source"].get("dataset", "fnspid_subset"),
        "method": "timecap_style_incontext",
        "metadata": metadata,
        "retrieval_encoder": args.retrieval_encoder,
        "prompt_mode": args.prompt_mode,
        "retrieval_scope": args.retrieval_scope,
        "example_k": args.example_k,
        "split": args.split,
        "encoder_input": str(Path(args.encoder_input)),
        "prompt_input": str(Path(args.prompt_input)),
        "metrics": metrics,
        "run_dir": str(run_dir),
        "model": model_name,
        "note": "Encoder embeddings retrieve top-k training examples, then an LLM predicts from the in-context prompt.",
    }
    write_json(run_dir / "metrics.json", summary)
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
