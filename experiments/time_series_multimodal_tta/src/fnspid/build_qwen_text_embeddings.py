from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .common import OUTPUT_ROOT, REPO_ROOT, compact_text, read_jsonl, write_json
    from .event_sync import build_event_timeline, build_news_lookup
except ImportError:
    from common import OUTPUT_ROOT, REPO_ROOT, compact_text, read_jsonl, write_json
    from event_sync import build_event_timeline, build_news_lookup


DEFAULT_INPUT = OUTPUT_ROOT / "fnspid_strict_v3_react_cleanbody_deterministic_prevday_notools_compact_article_events.jsonl"
DEFAULT_MODEL_DIR = (
    REPO_ROOT
    / "experiments"
    / "time_series_multimodal_tta"
    / "models"
    / "Qwen3-Embedding-0.6B"
)
DEFAULT_OUTPUT = OUTPUT_ROOT / "fnspid_strict_v3_qwen3_event_text_embeddings.npz"
SCHEMA_VERSION = "fnspid_qwen3_event_text_embeddings_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build local Qwen3 event-text embeddings for FNSPID event timelines."
    )
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--model_dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_seq_len", type=int, default=32768)
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--limit", type=int, default=None, help="Optional first-N record limit for smoke tests.")
    parser.add_argument(
        "--events_per_day",
        choices=["dominant", "all"],
        default="dominant",
        help="Embed only the dominant aligned event or concatenate all selected events for the day.",
    )
    parser.add_argument(
        "--include_news_text",
        action="store_true",
        default=True,
        help="Append linked article/news text when available.",
    )
    parser.add_argument(
        "--no_include_news_text",
        action="store_true",
        default=False,
        help="Embed only normalized event fields and rationale.",
    )
    parser.add_argument("--max_news_chars", type=int, default=1600)
    parser.add_argument("--max_text_chars", type=int, default=2400)
    parser.add_argument("--normalize_embeddings", action="store_true", default=True)
    parser.add_argument("--no_normalize_embeddings", action="store_true", default=False)
    parser.add_argument(
        "--instruction",
        default="",
        help="Optional prefix instruction prepended to every non-empty text before embedding.",
    )
    return parser.parse_args()


def timeline_for_record(record: dict[str, Any]) -> dict[str, Any]:
    timeline = record.get("event_timeline")
    if isinstance(timeline, dict) and isinstance(timeline.get("days"), list):
        return timeline
    return build_event_timeline(record)


def aligned_days(record: dict[str, Any], seq_len: int) -> list[dict[str, Any]]:
    timeline = timeline_for_record(record)
    days = timeline.get("days", [])
    if not isinstance(days, list):
        days = []
    if len(days) < seq_len:
        dates = [str(row.get("date", "")) for row in record.get("x_price", [])]
        existing = {str(day.get("date", "")): day for day in days if isinstance(day, dict)}
        days = [existing.get(date, {"date": date, "event_count": 0, "dominant": {"event_type": "no_event"}}) for date in dates]
    days = days[-seq_len:]
    if len(days) < seq_len:
        pad = [{"date": "", "event_count": 0, "dominant": {"event_type": "no_event"}} for _ in range(seq_len - len(days))]
        days = pad + days
    return days


def first_nonempty_text(news: dict[str, Any]) -> str:
    for key in ("enriched_text", "article_text", "text", "title"):
        value = compact_text(str(news.get(key, "") or ""))
        if value:
            return value
    article_body = news.get("article_body", {})
    if isinstance(article_body, dict):
        return compact_text(str(article_body.get("text", "") or ""))
    return ""


def event_to_text(
    event: dict[str, Any],
    news_lookup: dict[str, dict[str, Any]],
    include_news_text: bool,
    max_news_chars: int,
    max_text_chars: int,
) -> str:
    if not isinstance(event, dict) or event.get("event_type") == "no_event":
        return ""

    fields = [
        ("event_type", "Event type"),
        ("affected_entity", "Entity"),
        ("ticker_specificity", "Specificity"),
        ("direction_hint", "Direction"),
        ("polarity", "Polarity"),
        ("horizon", "Horizon"),
        ("relevance", "Relevance"),
        ("confidence", "Confidence"),
        ("evidence_source", "Source"),
    ]
    parts = [f"{label}: {event.get(key, '')}" for key, label in fields if event.get(key)]
    rationale = compact_text(str(event.get("rationale", "") or ""), max_chars=500)
    if rationale:
        parts.append(f"Rationale: {rationale}")

    if include_news_text:
        news_id = str(event.get("news_id", "") or "")
        news = news_lookup.get(news_id, {})
        news_text = compact_text(first_nonempty_text(news), max_chars=max_news_chars)
        if news_text:
            parts.append(f"Linked news text: {news_text}")

    return compact_text("\n".join(parts), max_chars=max_text_chars)


def day_to_text(
    day: dict[str, Any],
    news_lookup: dict[str, dict[str, Any]],
    events_per_day: str,
    include_news_text: bool,
    max_news_chars: int,
    max_text_chars: int,
) -> str:
    if events_per_day == "all":
        raw_events = day.get("events", [])
        events = [event for event in raw_events if isinstance(event, dict)] if isinstance(raw_events, list) else []
        if not events:
            dominant = day.get("dominant", {})
            events = [dominant] if isinstance(dominant, dict) else []
        texts = [
            event_to_text(event, news_lookup, include_news_text, max_news_chars, max_text_chars)
            for event in events
        ]
        return compact_text("\n\n".join(text for text in texts if text), max_chars=max_text_chars)

    dominant = day.get("dominant", {})
    return event_to_text(
        dominant if isinstance(dominant, dict) else {},
        news_lookup,
        include_news_text,
        max_news_chars,
        max_text_chars,
    )


def load_sentence_transformer(model_dir: Path, device: str, max_seq_len: int):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(model_dir),
        device=device,
        trust_remote_code=True,
        local_files_only=True,
    )
    if max_seq_len > 0:
        model.max_seq_length = max_seq_len
    return model


def main() -> None:
    args = parse_args()
    include_news_text = args.include_news_text and not args.no_include_news_text
    normalize_embeddings = args.normalize_embeddings and not args.no_normalize_embeddings
    input_path = Path(args.input)
    model_dir = Path(args.model_dir)
    output_path = Path(args.output)
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing local model directory: {model_dir}")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    records = list(read_jsonl(input_path))
    if args.limit is not None:
        records = records[: max(0, args.limit)]
    sample_ids: list[str] = []
    all_texts: list[str] = []
    text_positions: list[tuple[int, int]] = []
    mask = np.zeros((len(records), args.seq_len), dtype=np.bool_)
    text_chars = np.zeros((len(records), args.seq_len), dtype=np.int32)

    for sample_idx, record in enumerate(records):
        sample_ids.append(str(record.get("sample_id", "")))
        news_lookup = build_news_lookup(record, selected_news=record.get("enriched_news_texts", []))
        for day_idx, day in enumerate(aligned_days(record, args.seq_len)):
            if not isinstance(day, dict):
                continue
            text = day_to_text(
                day,
                news_lookup,
                events_per_day=args.events_per_day,
                include_news_text=include_news_text,
                max_news_chars=args.max_news_chars,
                max_text_chars=args.max_text_chars,
            )
            if args.instruction and text:
                text = f"{args.instruction.strip()}\n{text}"
            if text:
                mask[sample_idx, day_idx] = True
                text_chars[sample_idx, day_idx] = len(text)
                text_positions.append((sample_idx, day_idx))
                all_texts.append(text)

    model = load_sentence_transformer(model_dir, device=args.device, max_seq_len=args.max_seq_len)
    if all_texts:
        vectors = model.encode(
            all_texts,
            batch_size=args.batch_size,
            normalize_embeddings=normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32)
        dim = int(vectors.shape[-1])
    else:
        vectors = np.zeros((0, 0), dtype=np.float32)
        dim = 0

    embeddings = np.zeros((len(records), args.seq_len, dim), dtype=np.float32)
    for idx, (sample_idx, day_idx) in enumerate(text_positions):
        embeddings[sample_idx, day_idx] = vectors[idx]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        sample_ids=np.asarray(sample_ids),
        embeddings=embeddings,
        mask=mask,
        text_chars=text_chars,
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "input": str(input_path),
        "model_dir": str(model_dir),
        "output": str(output_path),
        "records": len(records),
        "seq_len": args.seq_len,
        "embedding_dim": dim,
        "nonempty_texts": len(all_texts),
        "events_per_day": args.events_per_day,
        "include_news_text": include_news_text,
        "max_news_chars": args.max_news_chars,
        "max_text_chars": args.max_text_chars,
        "normalize_embeddings": normalize_embeddings,
        "device": args.device,
    }
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
