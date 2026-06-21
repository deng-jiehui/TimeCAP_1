from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Optional

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

try:
    from .common import OUTPUT_ROOT, REPO_ROOT, compact_text, read_jsonl, write_json, write_jsonl
    from .llm_modules import build_client_from_args, json_call_with_repair, load_default_env_files, slugify
except ImportError:
    from common import OUTPUT_ROOT, REPO_ROOT, compact_text, read_jsonl, write_json, write_jsonl
    from llm_modules import build_client_from_args, json_call_with_repair, load_default_env_files, slugify


DEFAULT_INPUT = OUTPUT_ROOT / "fnspid_strict_v2_raw.jsonl"
DEFAULT_OUTPUT = OUTPUT_ROOT / "fnspid_strict_v2_timecap_price_summary.jsonl"
DEFAULT_CACHE_ROOT = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "cache"
    / "fnspid_timecap_sample_summary"
)
SUMMARY_SCHEMA_VERSION = "fnspid_timecap_sample_summary_v1"

PRICE_SERIES = (
    ("open", "Opening price", 4),
    ("high", "Daily high price", 4),
    ("low", "Daily low price", 4),
    ("close", "Closing price", 4),
    ("adj_close", "Adjusted closing price", 4),
    ("volume", "Trading volume", 0),
    ("return_1d", "Daily adjusted-close return", 5),
    ("volatility_5d", "Five-day return volatility", 5),
    ("volume_zscore_20d", "Twenty-day volume z-score", 3),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate TimeCAP gpt_summary-style sample summaries from FNSPID 20-day price windows."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cache_root", default=str(DEFAULT_CACHE_ROOT))
    parser.add_argument("--variant", default=SUMMARY_SCHEMA_VERSION)
    parser.add_argument("--mode", choices=["online", "cached", "refresh"], default="online")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--continue_on_error", action="store_true", default=False)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--summary_sentences", type=int, default=5)
    parser.add_argument("--max_summary_chars", type=int, default=1200)
    parser.add_argument("--base_url", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=900)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--thinking_type", choices=["enabled", "disabled"], default="disabled")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def digest_payload(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=True, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


def parse_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def format_series(rows: list[dict[str, Any]], feature: str, precision: int) -> str:
    values = []
    for row in rows:
        value = parse_float(row.get(feature), default=0.0)
        if precision <= 0:
            values.append(str(int(round(value))))
        else:
            values.append(f"{value:.{precision}f}")
    return "|".join(values)


def price_payload(record: dict[str, Any]) -> dict[str, Any]:
    rows = record.get("x_price", [])
    payload = {
        "sample_id": record.get("sample_id", ""),
        "ticker": record.get("ticker", ""),
        "prediction_date": record.get("prediction_date", ""),
        "history_window_start": record.get("history_window_start", ""),
        "history_window_end": record.get("history_window_end", ""),
        "series": {},
    }
    for feature, label, precision in PRICE_SERIES:
        payload["series"][label] = format_series(rows, feature, precision)
    return payload


def build_messages(record: dict[str, Any], summary_sentences: int) -> list[dict[str, str]]:
    payload = price_payload(record)
    system = (
        "Your job is to act as a professional financial analyst. "
        "You will write a high-quality report that is informative and helps in understanding "
        "the current financial situation for a stock before the prediction date. "
        "Return exactly one JSON object."
    )
    user = "\n".join(
        [
            f"Task: analyze key financial indicators for {record.get('ticker')} over the last 20 market days.",
            "Each time series consists of daily values separated by a '|' token.",
            "Use only the provided pre-prediction price-window data.",
            "Do not use the ground-truth label, next_return, or any future information.",
            f"Write a concise report limited to {summary_sentences} sentences, highlighting key trends, volatility, volume pressure, and their potential impact on the stock's current financial situation.",
            "Match the style of TimeCAP finance gpt_summary: natural language, compact, and comprehensive.",
            "Do not write numerical values or copy the raw value sequences into the summary. Do not make an explicit next-day prediction.",
            "",
            "Return this JSON shape:",
            "{",
            f'  "schema_version": "{SUMMARY_SCHEMA_VERSION}",',
            '  "summary": "<financial situation summary>",',
            '  "quality_flags": []',
            "}",
            "",
            "Input:",
            json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True),
        ]
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_summary(raw: dict[str, Any], max_summary_chars: int) -> dict[str, Any]:
    summary = compact_text(str(raw.get("summary", "")), max_chars=max_summary_chars)
    if not summary:
        raise ValueError("missing summary")
    flags = raw.get("quality_flags", [])
    if not isinstance(flags, list):
        flags = []
    flags = [compact_text(str(flag), max_chars=64) for flag in flags if str(flag).strip()]
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "summary": summary,
        "quality_flags": flags,
    }


def cache_payload(args: argparse.Namespace, record: dict[str, Any], include_sample_id: bool) -> dict[str, Any]:
    payload = price_payload(record)
    if not include_sample_id:
        payload = dict(payload)
        payload.pop("sample_id", None)
    return {
        "price_payload": payload,
        "summary_sentences": args.summary_sentences,
        "max_summary_chars": args.max_summary_chars,
        "schema_version": SUMMARY_SCHEMA_VERSION,
    }


def cache_paths(cache_dir: Path, args: argparse.Namespace, record: dict[str, Any]) -> tuple[Path, list[Path]]:
    primary_payload = cache_payload(args, record, include_sample_id=False)
    primary = cache_dir / "summaries" / "by_price" / f"{digest_payload(primary_payload)}.json"
    legacy_payload = cache_payload(args, record, include_sample_id=True)
    legacy = cache_dir / "summaries" / f"{record['sample_id']}_{digest_payload(legacy_payload)}.json"
    return primary, [legacy]


def cache_path(cache_dir: Path, args: argparse.Namespace, record: dict[str, Any]) -> Path:
    primary, _aliases = cache_paths(cache_dir, args, record)
    return primary


def read_cached_summary(path: Path, aliases: list[Path]) -> tuple[Optional[dict[str, Any]], bool, Optional[Path]]:
    for candidate in [path, *aliases]:
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8")), True, candidate
    return None, False, None


def write_summary_aliases(path: Path, aliases: list[Path], summary: dict[str, Any]) -> None:
    write_json(path, summary)
    for alias in aliases:
        if alias != path and not alias.exists():
            write_json(alias, summary)


def legacy_cache_path(cache_dir: Path, args: argparse.Namespace, record: dict[str, Any]) -> Path:
    payload = {
        "price_payload": price_payload(record),
        "summary_sentences": args.summary_sentences,
        "max_summary_chars": args.max_summary_chars,
        "schema_version": SUMMARY_SCHEMA_VERSION,
    }
    return cache_dir / "summaries" / f"{record['sample_id']}_{digest_payload(payload)}.json"


def generate_summary(client, record: dict[str, Any], args: argparse.Namespace, cache_dir: Path, idx: int) -> tuple[dict[str, Any], bool]:
    path, aliases = cache_paths(cache_dir, args, record)
    if args.mode != "refresh":
        cached, was_reused, source_path = read_cached_summary(path, aliases)
        if cached is not None:
            if source_path != path:
                write_json(path, cached)
            return cached, was_reused
    if args.mode == "cached":
        checked = ", ".join(str(candidate) for candidate in [path, *aliases])
        raise FileNotFoundError(f"missing cached sample summary. checked: {checked}")
    if client is None:
        raise RuntimeError("LLM client is required in online/refresh mode")
    messages = build_messages(record, summary_sentences=args.summary_sentences)
    summary = json_call_with_repair(
        client=client,
        messages=messages,
        parser=lambda raw: parse_summary(raw, args.max_summary_chars),
        retries=args.retries,
        seed=args.seed + idx,
        repair_instruction="Repair the TimeCAP sample-summary JSON with a concise supported financial summary.",
    )
    write_summary_aliases(path, aliases, summary)
    return summary, False


def main() -> None:
    load_default_env_files()
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    model = args.model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    cache_dir = Path(args.cache_root) / args.variant / slugify(model)
    cache_dir.mkdir(parents=True, exist_ok=True)

    client = build_client_from_args(args) if args.mode in {"online", "refresh"} else None
    output_rows = []
    failures = []
    counters = Counter()
    records = list(read_jsonl(input_path))
    reused = 0
    generated = 0

    for idx, record in enumerate(records):
        if args.limit is not None and idx >= args.limit:
            break
        try:
            summary, was_reused = generate_summary(client, record, args, cache_dir, idx)
            row = dict(record)
            row["timecap_summary"] = summary["summary"]
            row["timecap_summary_metadata"] = {
                "schema_version": SUMMARY_SCHEMA_VERSION,
                "source": "price_window",
                "summary_sentences": args.summary_sentences,
                "quality_flags": summary.get("quality_flags", []),
            }
            output_rows.append(row)
            reused += int(was_reused)
            generated += int(not was_reused)
            counters["summary_chars_total"] += len(summary["summary"])
            for flag in summary.get("quality_flags", []):
                counters[f"quality_flag:{flag}"] += 1
        except Exception as exc:
            failures.append({"sample_id": str(record.get("sample_id", "")), "error": str(exc)})
            if not args.continue_on_error:
                raise
        finally:
            if args.sleep > 0:
                time.sleep(args.sleep)

    count = write_jsonl(output_path, output_rows)
    mean_chars = counters["summary_chars_total"] / count if count else 0.0
    manifest = {
        "dataset": "fnspid_subset",
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "variant": args.variant,
        "mode": args.mode,
        "input": str(input_path),
        "output": str(output_path),
        "cache_dir": str(cache_dir),
        "base_url": base_url,
        "model": model,
        "records_seen": min(len(records), args.limit) if args.limit is not None else len(records),
        "records_written": count,
        "generated": generated,
        "reused": reused,
        "summary_chars_mean": mean_chars,
        "failed": len(failures),
        "failures": failures[:10],
    }
    write_json(cache_dir / "manifest.json", manifest)
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
