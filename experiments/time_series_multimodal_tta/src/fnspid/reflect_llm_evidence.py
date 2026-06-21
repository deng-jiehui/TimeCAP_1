from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from llm_evidence_client import OpenAICompatibleLLMClient, load_env_files

try:
    from .common import OUTPUT_ROOT, RAW_JSONL, REPO_ROOT, read_jsonl, write_json, write_jsonl
    from .generate_llm_evidence import (
        build_context_text,
        compact_text,
        normalize_state,
        price_signals,
        validate_state,
    )
    from .llm_modules import event_context_text
except ImportError:
    from common import OUTPUT_ROOT, RAW_JSONL, REPO_ROOT, read_jsonl, write_json, write_jsonl
    from generate_llm_evidence import build_context_text, compact_text, normalize_state, price_signals, validate_state
    from llm_modules import event_context_text


REFLECTION_SCHEMA_VERSION = "fnspid_reflect_v1"
DEFAULT_INPUT = OUTPUT_ROOT / "fnspid_subset_llm_structured.jsonl"
DEFAULT_OUTPUT = OUTPUT_ROOT / "fnspid_subset_llm_structured_reflect.jsonl"
DEFAULT_CACHE_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "cache"
    / "fnspid_llm_reflection"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Reflect and refine cached FNSPID LLM evidence states.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cache_root", default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument("--variant", default=REFLECTION_SCHEMA_VERSION)
    parser.add_argument("--mode", choices=["online", "cached", "refresh"], default="online")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--continue_on_error", action="store_true", default=False)
    parser.add_argument("--max_news_chars", type=int, default=900)
    parser.add_argument("--max_price_rows", type=int, default=20)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=1200)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--thinking_type", choices=["enabled", "disabled"], default="disabled")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "model"


def build_reflection_messages(
    record: dict[str, Any],
    draft_state: dict[str, Any],
    max_news_chars: int,
    max_price_rows: int,
) -> list[dict[str, str]]:
    context = build_context_text(record, max_news_chars=max_news_chars, max_price_rows=max_price_rows)
    react_context = event_context_text(record, max_chars=max_news_chars * 4)
    draft_text = json.dumps(draft_state, ensure_ascii=True, indent=2, sort_keys=True)
    system = (
        "You are a strict reflection pass for financial evidence states. "
        "Revise the draft state to be more conservative and more directly supported by the context. "
        "Return one JSON object only, with no markdown and no extra commentary."
    )
    user_lines = [
        "Task: review the draft evidence state, correct unsupported optimism, and keep only auditable evidence.",
        f"schema_version: {draft_state.get('schema_version', 'fnspid_llm_v1')}",
        f"dataset: fnspid_subset",
        f"task: {draft_state.get('task', 'next_day_stock_direction')}",
        "",
        "Reflection rules:",
        "- Keep exactly one item per allowed feature, in this exact order: price_momentum_20d, price_momentum_5d, volatility_5d, volume_zscore_20d, news_attention.",
        "- Use the same numeric values from the context; do not invent future information.",
        "- If a feature is only weakly supported, reduce strength and move support toward stable.",
        "- news_attention should usually be stable unless the news is clearly ticker-specific and materially informative.",
        "- If ReAct context is present, prefer article-backed event evidence over title-only evidence.",
        "- Downgrade broad-market, sector-only, watchlist, and price-action-only items unless they are clearly ticker-specific.",
        "- Prefer conservative uncertainty when signals are mixed or broad-market only.",
        "- Return two extra top-level fields: reflection_summary and reflection_flags.",
        "- reflection_flags should be a short list of compact tags such as broad_market_news, weak_ticker_specificity, overconfident_support, noisy_volume_signal, title_only_evidence.",
        "",
        "Input metadata:",
        json.dumps(
            {
                "sample_id": record.get("sample_id"),
                "ticker": record.get("ticker"),
                "prediction_date": record.get("prediction_date"),
            },
            ensure_ascii=True,
            indent=2,
            sort_keys=True,
        ),
        "",
        "Draft evidence state:",
        draft_text,
        "",
        "Original context:",
        context,
    ]
    if react_context:
        user_lines.extend(["", "ReAct event/tool context:", react_context])
    user = "\n".join(user_lines)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_reflection_payload(raw: dict[str, Any], record: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    state = normalize_state(raw, record)
    errors = validate_state(state)
    if errors:
        raise ValueError(f"Invalid reflected state: {errors}")

    summary = compact_text(str(raw.get("reflection_summary", "")), 360)
    flags = raw.get("reflection_flags", [])
    if not isinstance(flags, list):
        flags = []
    flags = [compact_text(str(flag), 64) for flag in flags if str(flag).strip()]
    reflection = {
        "schema_version": REFLECTION_SCHEMA_VERSION,
        "sample_id": str(record["sample_id"]),
        "summary": summary,
        "flags": flags,
        "prompt_signals": price_signals(record),
    }
    return state, reflection


def generate_reflection(
    client: OpenAICompatibleLLMClient,
    record: dict[str, Any],
    draft_state: dict[str, Any],
    retries: int,
    max_news_chars: int,
    max_price_rows: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    messages = build_reflection_messages(
        record=record,
        draft_state=draft_state,
        max_news_chars=max_news_chars,
        max_price_rows=max_price_rows,
    )
    last_errors = []
    last_raw = None
    for attempt in range(retries + 1):
        raw = client.chat_json(messages, response_format={"type": "json_object"}, seed=seed + attempt)
        last_raw = raw
        try:
            return parse_reflection_payload(raw, record)
        except Exception as exc:
            last_errors = [str(exc)]
            messages = [
                {
                    "role": "system",
                    "content": "Repair the reflection JSON. Return exactly one valid JSON object.",
                },
                {
                    "role": "user",
                    "content": (
                        "The previous output was invalid.\n"
                        f"Errors: {last_errors}\n\n"
                        f"Previous output:\n{json.dumps(raw, ensure_ascii=True, indent=2, sort_keys=True)}\n\n"
                        "Please keep the same schema, preserve the feature order, and make the state conservative."
                    ),
                },
            ]
    raise ValueError(
        f"Failed to generate valid reflection for {record.get('sample_id')}: {last_errors}\n"
        f"last_output={json.dumps(last_raw, ensure_ascii=True) if last_raw is not None else '<none>'}"
    )


def main() -> None:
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
    load_env_files(env_candidates)

    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    model = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    cache_dir = Path(args.cache_root) / args.variant / slugify(model)
    cache_dir.mkdir(parents=True, exist_ok=True)

    client = None
    if args.mode in {"online", "refresh"}:
        extra_payload = {}
        if args.thinking_type:
            extra_payload["thinking"] = {"type": args.thinking_type}
        client = OpenAICompatibleLLMClient(
            base_url=base_url,
            model=model,
            api_key=args.api_key,
            api_key_env=args.api_key_env,
            timeout=args.timeout,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            extra_payload=extra_payload,
        )

    output_rows = []
    failures = []
    generated = 0
    reused = 0
    records = list(read_jsonl(input_path))
    for idx, record in enumerate(records):
        if args.limit is not None and idx >= args.limit:
            break
        sample_id = str(record["sample_id"])
        cache_path = cache_dir / f"{sample_id}.json"
        try:
            if args.mode != "refresh" and cache_path.exists():
                row = json.loads(cache_path.read_text(encoding="utf-8"))
                if "evidence_state" not in row:
                    raise ValueError(f"Cached reflection missing evidence_state: {cache_path}")
                reused += 1
            elif args.mode == "cached":
                raise FileNotFoundError(f"Missing cached reflection: {cache_path}")
            else:
                draft_state = record.get("evidence_state")
                if not isinstance(draft_state, dict):
                    raise ValueError("Each input row must contain a draft evidence_state.")
                if client is None:
                    raise RuntimeError("LLM client was not initialized.")
                reflected_state, reflection = generate_reflection(
                    client=client,
                    record=record,
                    draft_state=draft_state,
                    retries=args.retries,
                    max_news_chars=args.max_news_chars,
                    max_price_rows=args.max_price_rows,
                    seed=args.seed + idx,
                )
                row = dict(record)
                row["evidence_state_initial"] = draft_state
                row["evidence_state"] = reflected_state
                row["reflection"] = reflection
                write_json(cache_path, row)
                generated += 1

            output_rows.append(row)
        except Exception as exc:
            failures.append({"sample_id": sample_id, "error": str(exc)})
            if not args.continue_on_error:
                raise
        finally:
            if args.sleep > 0:
                time.sleep(args.sleep)

    count = write_jsonl(output_path, output_rows)
    manifest = {
        "dataset": "fnspid_subset",
        "variant": args.variant,
        "mode": args.mode,
        "input": str(input_path),
        "output": str(output_path),
        "cache_dir": str(cache_dir),
        "base_url": base_url,
        "model": model,
        "thinking_type": args.thinking_type,
        "records_seen": min(len(records), args.limit) if args.limit is not None else len(records),
        "records_written": count,
        "generated": generated,
        "reused": reused,
        "failed": len(failures),
        "failures": failures[:10],
    }
    write_json(cache_dir / "manifest.json", manifest)
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
