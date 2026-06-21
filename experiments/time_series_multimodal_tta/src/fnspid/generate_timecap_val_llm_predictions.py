from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import ttt_structured_only as tta  # noqa: E402
from llm_evidence_client import load_env_files  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RUNS_ROOT = REPO_ROOT / "experiments" / "time_series_multimodal_tta" / "runs_fnspid_structured"
DEFAULT_OUTPUT_ROOT = DEFAULT_RUNS_ROOT / "timecap_table2_val_llm_qwen_summary_v1"

DATASET_RUNS = {
    "weather_ny": "weather_ny_summary_freq_gate_e50_seed2026",
    "weather_sf": "weather_sf_summary_freq_gate_e50_seed2026",
    "weather_hs": "weather_hs_summary_freq_gate_e50_seed2026",
    "finance_sp500": "timecap_finance_sp500_price_summary_freq_qwen_sigmoid_gated_e50_seed2022",
    "finance_nikkei": "timecap_finance_nikkei_price_summary_freq_qwen_sigmoid_gated_e50_seed2024",
    "healthcare_mortality": "healthcare_mortality_summary_freq_gate_e50_seed2026",
    "healthcare_positive": "healthcare_positive_summary_freq_gate_e50_seed2026",
}


def summary_embedding_path_from_run(summary: dict, fallback: str | None) -> str | None:
    if summary.get("summary_text_mode", "none") == "none":
        return None
    info = summary.get("summary_text_embeddings")
    if isinstance(info, dict) and info.get("path"):
        path = Path(str(info["path"]))
        if not path.is_absolute():
            path = REPO_ROOT / path
        return str(path)
    return fallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate validation-only TimeCAP in-context LLM prediction traces for legal fusion-mode tuning."
    )
    parser.add_argument("--dataset", choices=sorted(DATASET_RUNS), required=True)
    parser.add_argument("--run_dir", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--summary_text_embedding_path", default=str(tta.DEFAULT_SUMMARY_EMBEDDINGS))
    parser.add_argument("--event_context_adapter_path", default=str(tta.DEFAULT_EVIDENCE_CONTEXT_FEATURE_PATH))
    parser.add_argument("--cache_splits", default="train")
    parser.add_argument("--split", choices=["val"], default="val")
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--output", default=None)
    parser.add_argument("--prompt_mode", choices=["price", "summary", "price_plus_summary"], default="price_plus_summary")
    parser.add_argument("--prompt_style", choices=["generic", "timecap_finance"], default="generic")
    parser.add_argument(
        "--prompt_strategy",
        choices=["nearest", "class_balanced", "tda_prior", "class_balanced_tda_prior"],
        default="nearest",
    )
    parser.add_argument("--summary_chars", type=int, default=1200)
    parser.add_argument("--example_k", type=int, default=5)
    parser.add_argument("--retrieval_pool_k", type=int, default=20)
    parser.add_argument("--prompt_temperature", type=float, default=0.1)
    parser.add_argument("--cache_similarity_mode", choices=["fused", "trend_fused", "query_gate", "query_cache_gate"], default="fused")
    parser.add_argument("--trend_similarity_weight", type=float, default=0.5)
    parser.add_argument("--cache_max_batches", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of validation samples to send to the LLM.")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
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
    parser.add_argument("--dry_run", action="store_true", default=False)
    return parser.parse_args()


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


def prepare_namespace(args: argparse.Namespace) -> argparse.Namespace:
    # llm_onehot_logits expects the larger ttt_structured_only argument names.
    args.llm_prompt_mode = args.prompt_mode
    args.llm_prompt_style = args.prompt_style
    args.llm_prompt_strategy = args.prompt_strategy
    args.llm_summary_chars = args.summary_chars
    args.llm_example_k = args.example_k
    args.llm_retrieval_pool_k = args.retrieval_pool_k
    args.llm_prompt_temperature = args.prompt_temperature
    args.llm_temperature = args.temperature
    args.llm_max_tokens = args.max_tokens
    args.llm_timeout = args.timeout
    args.llm_top_p = args.top_p
    args.llm_retries = args.retries
    args.llm_retry_backoff = args.retry_backoff
    args.llm_thinking_type = args.thinking_type
    args.llm_dry_run = args.dry_run
    args.max_batches = args.cache_max_batches
    args.tune_max_batches = None
    args.eval_max_batches = None
    return args


def slice_outputs(outputs: dict, limit: int | None) -> dict:
    if limit is None:
        return outputs
    n = max(0, int(limit))
    sliced = {}
    for key, value in outputs.items():
        if torch.is_tensor(value):
            sliced[key] = value[:n]
        elif isinstance(value, list):
            sliced[key] = value[:n]
        else:
            sliced[key] = value
    return sliced


def build_model_and_data(args: argparse.Namespace):
    run_dir = Path(args.run_dir) if args.run_dir else DEFAULT_RUNS_ROOT / DATASET_RUNS[args.dataset]
    summary = tta.load_train_summary(run_dir)
    dataset_name = args.dataset
    model_cfg = summary.get("model", {})
    dataset_meta = tta.timecap_dataset_metadata(dataset_name)
    class_names = tuple(summary.get("class_names") or dataset_meta["class_names"])
    num_classes = len(class_names)
    price_features = tta.parse_price_features(
        ",".join(model_cfg.get("price_features", [])) if model_cfg.get("price_features") else "all",
        valid_features=dataset_meta["price_features"],
    )
    records, _timecap_meta = tta.load_timecap_records(dataset_name, args.timecap_data_root)
    summary_bank, summary_dim, _summary_info = tta.load_summary_text_embedding_bank(
        summary_embedding_path_from_run(summary, args.summary_text_embedding_path)
    )
    model_args = tta.model_args_from_summary(summary)
    if summary_dim:
        model_args.summary_text_embedding_dim = summary_dim
    event_context_bank, event_context_dim, _event_context_info = tta.event_context_bank_for_dataset(
        args.event_context_adapter_path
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
    device = tta.choose_device()
    model, _loaded_args, checkpoint_path = tta.load_model(
        run_dir,
        args.checkpoint,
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
    loaders = {split: tta.make_loader(dataset, args) for split, dataset in datasets.items()}
    return run_dir, summary, records, datasets, loaders, model, device, class_names, checkpoint_path


def main() -> int:
    args = prepare_namespace(parse_args())
    tta.set_seed(args.seed)
    load_default_env()
    llm_base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    llm_model = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    llm_api_key = args.api_key or os.getenv(args.api_key_env, "")
    if not args.dry_run and not llm_api_key:
        raise RuntimeError(f"Missing API key. Set {args.api_key_env} or pass --api_key.")

    run_dir, _summary, records, datasets, loaders, model, device, class_names, checkpoint_path = build_model_and_data(args)
    cache_splits = tta.parse_splits(args.cache_splits, datasets)
    cache = tta.collect_cache(model, loaders, cache_splits, device, args)
    outputs = slice_outputs(tta.collect_outputs(model, loaders[args.split], device, None), args.limit)
    records_by_id = {str(row.get("sample_id", "")): row for row in records}
    summary_text_bank = tta.load_timecap_summary_text_bank(args.timecap_data_root, [args.dataset], args.summary_chars)
    exclude_self_start = None
    if args.split in cache.get("split_ranges", {}):
        exclude_self_start = int(cache["split_ranges"][args.split]["start"])

    llm_logits, rows = tta.llm_onehot_logits(
        outputs,
        cache,
        {},
        records_by_id,
        summary_text_bank,
        args,
        class_names,
        llm_base_url,
        llm_api_key,
        llm_model,
        args.dataset,
        exclude_self_start=exclude_self_start,
    )
    output_path = Path(args.output) if args.output else Path(args.output_root) / args.dataset / "offline_llm_incontext_val.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tta.write_jsonl(output_path, rows)
    parse_rate = float((llm_logits.sum(dim=-1) > 0).float().mean().item())
    manifest = {
        "dataset": args.dataset,
        "split": args.split,
        "protocol_scope": "validation_tuning_only",
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint_path),
        "cache_splits": cache_splits,
        "output": str(output_path),
        "n": int(len(rows)),
        "parse_rate": parse_rate,
        "dry_run": bool(args.dry_run),
        "model": llm_model,
        "prompt_mode": args.prompt_mode,
        "prompt_strategy": args.prompt_strategy,
        "prompt_style": args.prompt_style,
        "no_test_usage": True,
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), **manifest}, indent=2, sort_keys=True))
    # Help CUDA release memory promptly in long shell loops.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
