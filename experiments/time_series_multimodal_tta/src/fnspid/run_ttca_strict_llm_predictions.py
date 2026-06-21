from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

FNSPID_ROOT = Path(__file__).resolve().parent
SRC_ROOT = FNSPID_ROOT.parent
if str(FNSPID_ROOT) not in sys.path:
    sys.path.insert(0, str(FNSPID_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from llm_evidence_client import OpenAICompatibleLLMClient, load_env_files  # noqa: E402

import ttt_structured_only as tta  # noqa: E402
from run_conflict_reflection_pilot import (  # noqa: E402
    DEFAULT_RUNS_ROOT,
    REPO_ROOT,
    build_structured_sample_context,
    class_names_for_dataset,
    compact_for_prompt,
    parse_label_text,
    sleep_with_exponential_backoff,
)
from strict_ttca_protocol import (  # noqa: E402
    FORBIDDEN_LABEL_FIELDS,
    assert_manifest_strict_ok,
    json_safe,
    load_manifest,
    manifest_hash,
    manifest_rows,
    manifest_sample_ids,
    read_jsonl,
    split_csv,
    stable_hash,
    write_json,
    write_jsonl,
)


DEFAULT_OUTPUT_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "runs_fnspid_structured"
    / "ttca_strict_llm_predictions"
)
DEFAULT_CACHE_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "cache"
    / "ttca_strict_llm_predictions"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate strict TTCA LLM prediction files. Outputs contain dataset, "
            "sample_id, split, and llm_pred only; ground-truth labels are never written."
        )
    )
    parser.add_argument(
        "--datasets",
        default="finance_sp500,finance_nikkei,weather_ny,weather_sf,weather_hs,healthcare_positive,healthcare_mortality",
    )
    parser.add_argument("--timecap_data_root", default=str(REPO_ROOT / "dataset"))
    parser.add_argument("--strict_manifest", required=True)
    parser.add_argument("--split", choices=["calib", "dev", "final_test"], required=True)
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--cache_root", default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument("--mode", choices=["online", "cached", "refresh", "dry_run"], default="online")
    parser.add_argument(
        "--allowed_sample_ids",
        default="",
        help=(
            "Optional comma-separated sample ids or JSON/JSONL path. Required by convention "
            "for final_test called-only generation, except preregistered 100% budget runs."
        ),
    )
    parser.add_argument("--prompt_mode", choices=["price", "summary", "price_plus_summary"], default="price_plus_summary")
    parser.add_argument("--summary_chars", type=int, default=1200)
    parser.add_argument("--context_mode", choices=["raw_context", "structured_ts"], default="structured_ts")
    parser.add_argument("--example_k", type=int, default=5)
    parser.add_argument("--example_chars", type=int, default=700)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=160)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry_backoff", type=float, default=2.0)
    parser.add_argument("--thinking_type", choices=["enabled", "disabled", "none"], default="disabled")
    parser.add_argument("--write_prompts", action="store_true", default=False)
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


def slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "value"


def read_allowed_sample_ids(value: str) -> set[str] | None:
    text = str(value or "").strip()
    if not text:
        return None
    path = Path(text)
    if path.exists():
        ids: set[str] = set()
        if path.suffix.lower() == ".jsonl":
            for row in read_jsonl(path):
                sample_id = row.get("sample_id")
                if sample_id is not None:
                    ids.add(str(sample_id))
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                for item in payload:
                    if isinstance(item, dict) and item.get("sample_id") is not None:
                        ids.add(str(item["sample_id"]))
                    elif item is not None:
                        ids.add(str(item))
            elif isinstance(payload, dict):
                for key in ("sample_ids", "called_sample_ids", "ids"):
                    values = payload.get(key)
                    if isinstance(values, list):
                        ids.update(str(item) for item in values)
        return ids
    return {item.strip() for item in text.split(",") if item.strip()}


def load_records_by_id(dataset: str, data_root: str) -> dict[str, dict[str, Any]]:
    records, _meta = tta.load_timecap_records(dataset, data_root)
    return {str(row.get("sample_id", "")): row for row in records}


def load_summary_bank(data_root: str, datasets: list[str], summary_chars: int) -> dict[str, str]:
    return tta.load_timecap_summary_text_bank(data_root, datasets, max_chars=summary_chars)


def render_context(
    record: dict[str, Any],
    summary_bank: dict[str, str],
    prompt_mode: str,
    context_mode: str,
    summary_chars: int,
) -> str:
    sample_id = str(record.get("sample_id", ""))
    summary_text = summary_bank.get(sample_id, "")
    if context_mode == "structured_ts":
        return build_structured_sample_context(record, summary_text, summary_chars)
    return tta.build_llm_prompt_text(record, summary_text, prompt_mode, summary_chars)


def strict_system_prompt(dataset: str, class_names: tuple[str, ...]) -> str:
    labels = ", ".join(class_names)
    return (
        "You are a strict time-series forecasting classifier. "
        "Use only the provided current-sample evidence. Do not use future outcomes, labels, or external data. "
        "Return exactly one compact JSON object with keys final_label, confidence, rationale. "
        f"Dataset: {dataset}. final_label must be exactly one of: {labels}."
    )


def strict_user_prompt(dataset: str, class_names: tuple[str, ...], context: str) -> str:
    labels = ", ".join(class_names)
    return (
        "Task: classify this TimeCAP sample under a locked no-peeking protocol.\n\n"
        f"Dataset: {dataset}\n"
        f"Allowed labels: {labels}\n\n"
        "Current sample evidence:\n"
        f"{context}\n\n"
        "Rules:\n"
        "- Do not infer or mention any ground-truth label.\n"
        "- Do not use target test-set statistics or future samples.\n"
        "- Keep rationale under 25 words.\n\n"
        "Return JSON only."
    )


def label_name(label_id: int, class_names: tuple[str, ...]) -> str:
    if 0 <= int(label_id) < len(class_names):
        return class_names[int(label_id)]
    return f"<label_{label_id}>"


def build_incontext_examples(
    dataset: str,
    query_manifest_row: dict[str, Any],
    train_manifest_rows: list[dict[str, Any]],
    records_by_id: dict[str, dict[str, Any]],
    summary_bank: dict[str, str],
    prompt_mode: str,
    context_mode: str,
    summary_chars: int,
    example_chars: int,
    class_names: tuple[str, ...],
    example_k: int,
) -> list[dict[str, Any]]:
    if int(example_k) <= 0:
        return []
    query_order = float(query_manifest_row.get("order_value", 0.0))
    candidates = [
        row for row in train_manifest_rows
        if float(row.get("order_value", 0.0)) < query_order
    ]
    if len(candidates) < int(example_k):
        candidates = list(train_manifest_rows)
    candidates = candidates[-int(example_k):]
    examples = []
    for row in candidates:
        sample_id = str(row["sample_id"])
        record = records_by_id.get(sample_id)
        if record is None:
            continue
        label_id = record.get("label_id")
        if label_id is None:
            raise ValueError(f"Train in-context example {dataset}/{sample_id} lacks label_id.")
        context = render_context(record, summary_bank, prompt_mode, context_mode, summary_chars)
        examples.append(
            {
                "sample_id": sample_id,
                "context": compact_for_prompt(context, int(example_chars)),
                "label": label_name(int(label_id), class_names),
            }
        )
    return examples


def strict_incontext_user_prompt(
    dataset: str,
    class_names: tuple[str, ...],
    examples: list[dict[str, Any]],
    context: str,
) -> str:
    labels = ", ".join(class_names)
    chunks = [
        "Task: classify this TimeCAP sample under a locked no-peeking protocol.",
        "",
        f"Dataset: {dataset}",
        f"Allowed labels: {labels}",
    ]
    if examples:
        chunks.extend(
            [
                "",
                "Historical train examples with realized labels:",
            ]
        )
        for idx, example in enumerate(examples, start=1):
            chunks.extend(
                [
                    f"Example {idx}:",
                    example["context"],
                    f"Outcome: {example['label']}",
                ]
            )
    chunks.extend(
        [
            "",
            "Current sample evidence:",
            context,
            "",
            "Rules:",
            "- Use train examples only as calibration cases.",
            "- Do not infer or mention any ground-truth label for the current sample.",
            "- Do not use target test-set statistics or future samples.",
            "- Keep rationale under 25 words.",
            "",
            "Return JSON only.",
        ]
    )
    return "\n".join(chunks)


def cache_key(
    dataset: str,
    split: str,
    sample_id: str,
    model: str,
    prompt_hash: str,
) -> str:
    return "_".join(
        slugify(item)
        for item in (dataset, split, sample_id, model, prompt_hash[:12])
    )


def load_cached_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Cached payload is not an object: {path}")
    return payload


def prediction_row_from_payload(
    payload: dict[str, Any],
    class_names: tuple[str, ...],
    fallback_text: str = "",
) -> tuple[int | None, str | None]:
    text = ""
    if isinstance(payload.get("response_json"), dict):
        response_json = payload["response_json"]
        text = str(response_json.get("final_label") or response_json.get("label") or response_json.get("prediction") or "")
    if not text:
        text = str(payload.get("raw_response") or fallback_text or "")
    pred = parse_label_text(text, class_names)
    return (int(pred) if pred is not None else None), (None if pred is not None else f"could_not_parse_label_from={text[:120]!r}")


def extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        payload = json.loads(cleaned)
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            payload = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None
    return None


def call_llm_prediction(
    client: OpenAICompatibleLLMClient,
    messages: list[dict[str, str]],
    class_names: tuple[str, ...],
    retries: int,
    retry_backoff: float,
    seed: int,
) -> dict[str, Any]:
    last_error = None
    raw_text = ""
    for attempt in range(retries + 1):
        try:
            raw_text = client.chat_content(
                messages,
                response_format={"type": "json_object"},
                seed=seed + attempt,
            )
            payload = extract_json_object(raw_text) or {}
            pred, parse_error = prediction_row_from_payload(
                {"response_json": payload, "raw_response": raw_text},
                class_names,
            )
            if pred is None:
                raise ValueError(parse_error or "Could not parse final_label.")
            return {
                "raw_response": raw_text,
                "response_json": payload,
                "llm_pred": int(pred),
                "parse_error": None,
                "error": None,
            }
        except Exception as exc:
            last_error = str(exc)
            if attempt >= retries:
                break
            sleep_with_exponential_backoff(attempt, retry_backoff)
    return {
        "raw_response": raw_text,
        "response_json": extract_json_object(raw_text) or {},
        "llm_pred": None,
        "parse_error": last_error,
        "error": last_error,
    }


def scrub_prediction_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in FORBIDDEN_LABEL_FIELDS}


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    loaded_env = load_default_env()
    manifest_path = Path(args.strict_manifest)
    manifest = load_manifest(manifest_path)
    assert_manifest_strict_ok(manifest)
    datasets = split_csv(args.datasets)
    if set(datasets) != set(manifest.get("datasets", [])):
        raise ValueError("LLM prediction datasets must match strict manifest datasets exactly.")

    allowed_ids = read_allowed_sample_ids(args.allowed_sample_ids)
    if args.split == "final_test" and allowed_ids is None:
        raise ValueError(
            "Strict final_test LLM generation requires --allowed_sample_ids from the locked call plan "
            "or an explicit preregistered full-stream id list."
        )

    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    api_key = args.api_key or os.getenv(args.api_key_env, "")
    if args.mode in {"online", "refresh"} and not api_key:
        raise RuntimeError(f"Missing API key. Set {args.api_key_env} or pass --api-key.")

    run_name = args.run_name or f"strict_llm_{args.split}_{slugify(model)}"
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_root) / slugify(model)
    cache_dir.mkdir(parents=True, exist_ok=True)

    extra_payload = {}
    if args.thinking_type != "none":
        extra_payload["thinking"] = {"type": args.thinking_type}
    client = None
    if args.mode in {"online", "refresh"}:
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

    summary_bank = load_summary_bank(args.timecap_data_root, datasets, args.summary_chars)
    records_by_dataset = {dataset: load_records_by_id(dataset, args.timecap_data_root) for dataset in datasets}
    all_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []
    response_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    reused = 0
    generated = 0
    dry_run_n = 0

    for dataset in datasets:
        records_by_id = records_by_dataset[dataset]
        class_names = tuple(tta.timecap_dataset_metadata(dataset)["class_names"])
        # Keep this call as a compatibility check with training summaries when available.
        try:
            class_names = tuple(class_names_for_dataset(dataset, {"class_names": list(class_names)}))
        except Exception:
            pass
        split_rows = manifest_rows(manifest, dataset, args.split)
        train_rows = manifest_rows(manifest, dataset, "train")
        split_ids = manifest_sample_ids(manifest, dataset, args.split)
        if allowed_ids is not None:
            disallowed = sorted(sample_id for sample_id in allowed_ids if sample_id.startswith(dataset) and sample_id not in split_ids)
            if disallowed:
                raise ValueError(f"--allowed_sample_ids contains ids outside {dataset}/{args.split}: {disallowed[:5]}")
            split_rows = [row for row in split_rows if str(row["sample_id"]) in allowed_ids]
        for manifest_row in split_rows:
            sample_id = str(manifest_row["sample_id"])
            record = records_by_id.get(sample_id)
            if record is None:
                raise KeyError(f"Manifest sample {sample_id!r} for {dataset} is missing from local records.")
            context = render_context(record, summary_bank, args.prompt_mode, args.context_mode, args.summary_chars)
            examples = build_incontext_examples(
                dataset,
                manifest_row,
                train_rows,
                records_by_id,
                summary_bank,
                args.prompt_mode,
                args.context_mode,
                args.summary_chars,
                args.example_chars,
                class_names,
                args.example_k,
            )
            system_text = strict_system_prompt(dataset, class_names)
            user_text = strict_incontext_user_prompt(dataset, class_names, examples, context)
            prompt_payload = {
                "system": system_text,
                "user": user_text,
                "dataset": dataset,
                "split": args.split,
                "sample_id": sample_id,
                "class_names": list(class_names),
                "prompt_mode": args.prompt_mode,
                "context_mode": args.context_mode,
                "example_k": int(args.example_k),
                "example_ids": [example["sample_id"] for example in examples],
            }
            prompt_hash = stable_hash(prompt_payload)
            cache_path = cache_dir / f"{cache_key(dataset, args.split, sample_id, model, prompt_hash)}.json"
            raw_response = ""
            response_json: dict[str, Any] = {}
            parse_error = None
            error = None
            pred = None
            source = "online"
            if args.mode != "refresh" and cache_path.exists():
                cached = load_cached_payload(cache_path)
                pred, parse_error = prediction_row_from_payload(cached, class_names)
                raw_response = str(cached.get("raw_response", ""))
                response_json = cached.get("response_json", {}) if isinstance(cached.get("response_json"), dict) else {}
                source = "cache"
                reused += 1
            elif args.mode == "cached":
                error = f"missing_cache:{cache_path}"
                failures.append({"dataset": dataset, "sample_id": sample_id, "error": error})
            elif args.mode == "dry_run":
                pred = None
                raw_response = "<dry-run>"
                source = "dry_run"
                dry_run_n += 1
            else:
                assert client is not None
                payload = call_llm_prediction(
                    client,
                    [{"role": "system", "content": system_text}, {"role": "user", "content": user_text}],
                    class_names,
                    args.retries,
                    args.retry_backoff,
                    args.seed + generated,
                )
                raw_response = str(payload.get("raw_response", ""))
                response_json = payload.get("response_json", {}) if isinstance(payload.get("response_json"), dict) else {}
                pred = payload.get("llm_pred")
                parse_error = payload.get("parse_error")
                error = payload.get("error")
                if pred is not None:
                    cache_payload = {
                        "dataset": dataset,
                        "sample_id": sample_id,
                        "split": args.split,
                        "model": model,
                        "prompt_hash": prompt_hash,
                        "raw_response": raw_response,
                        "response_json": response_json,
                        "llm_pred": int(pred),
                    }
                    write_json(cache_path, cache_payload)
                else:
                    failures.append({"dataset": dataset, "sample_id": sample_id, "error": error or parse_error})
                generated += 1

            row = scrub_prediction_row(
                {
                    "dataset": dataset,
                    "sample_id": sample_id,
                    "split": args.split,
                    "llm_pred": int(pred) if pred is not None else None,
                    "prediction_source": source,
                    "prompt_hash": prompt_hash,
                    "model": model,
                    "model_hash": stable_hash({"base_url": base_url, "model": model}),
                    "strict_manifest_sha256": manifest_hash(manifest_path),
                    "parse_error": parse_error,
                    "error": error,
                }
            )
            all_rows.append(row)
            write_jsonl(run_dir / f"{args.split}_llm_predictions.jsonl", all_rows)
            response_rows.append(
                {
                    "dataset": dataset,
                    "sample_id": sample_id,
                    "split": args.split,
                    "prompt_hash": prompt_hash,
                    "raw_response": raw_response,
                    "response_json": response_json,
                    "parse_error": parse_error,
                    "error": error,
                }
            )
            write_jsonl(run_dir / f"{args.split}_llm_responses.jsonl", response_rows)
            if args.write_prompts:
                prompt_rows.append(
                    {
                        "dataset": dataset,
                        "sample_id": sample_id,
                        "split": args.split,
                        "prompt_hash": prompt_hash,
                        "model": model,
                        "class_names": list(class_names),
                        "example_ids": [example["sample_id"] for example in examples],
                        "system_prompt": system_text,
                        "user_prompt": user_text,
                    }
                )
                write_jsonl(run_dir / f"{args.split}_llm_prompts.jsonl", prompt_rows)
            if args.limit is not None and len(all_rows) >= int(args.limit):
                break
            if args.sleep and args.mode in {"online", "refresh"}:
                time.sleep(args.sleep)
        if args.limit is not None and len(all_rows) >= int(args.limit):
            break

    missing_pred = [row for row in all_rows if row.get("llm_pred") is None]
    status = "ok" if not missing_pred and not failures and args.mode != "dry_run" else "blocked"
    if args.mode == "dry_run":
        status = "dry_run"
    summary = {
        "method": "ttca_strict_llm_predictions",
        "status": status,
        "run_dir": str(run_dir),
        "prediction_path": str(run_dir / f"{args.split}_llm_predictions.jsonl"),
        "strict_manifest": str(manifest_path),
        "strict_manifest_sha256": manifest_hash(manifest_path),
        "split": args.split,
        "datasets": datasets,
        "n": len(all_rows),
        "generated": generated,
        "reused": reused,
        "dry_run_n": dry_run_n,
        "failures": failures[:50],
        "missing_prediction_n": len(missing_pred),
        "loaded_env_files": [str(path) for path in loaded_env],
        "api": {
            "base_url": base_url,
            "model": model,
            "api_key_env": args.api_key_env,
            "api_key_loaded": bool(api_key),
        },
        "no_peeking_flags": {
            "writes_y_true": False,
            "writes_label_id": False,
            "reads_final_labels": False,
            "uses_full_target_distribution": False,
            "final_test_requires_allowed_sample_ids": args.split == "final_test",
        },
        "args": vars(args),
    }
    write_json(run_dir / "summary.json", json_safe(summary))
    print(json.dumps(json_safe(summary), ensure_ascii=True, indent=2, sort_keys=True), flush=True)
    return 0 if status in {"ok", "dry_run"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
