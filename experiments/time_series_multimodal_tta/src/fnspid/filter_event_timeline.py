from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from .common import read_jsonl, write_json, write_jsonl
    from .event_sync import EVIDENCE_SOURCES, event_score, no_event, normalize_enum
except ImportError:
    from common import read_jsonl, write_json, write_jsonl
    from event_sync import EVIDENCE_SOURCES, event_score, no_event, normalize_enum


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter materialized FNSPID event timelines by evidence source.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--allowed_sources",
        default="article",
        help="Comma-separated event evidence_source values to keep, e.g. article,summary.",
    )
    parser.add_argument("--max_events_per_day", type=int, default=3)
    return parser.parse_args()


def source_name(value: Any) -> str:
    return normalize_enum(value, EVIDENCE_SOURCES, "unknown")


def filtered_day(day: dict[str, Any], allowed: set[str], max_events_per_day: int, counters: Counter) -> dict[str, Any]:
    date = str(day.get("date", ""))
    raw_events = day.get("events", [])
    if not isinstance(raw_events, list):
        raw_events = []
    events = [event for event in raw_events if isinstance(event, dict)]
    if not events:
        dominant = day.get("dominant", {})
        if isinstance(dominant, dict) and dominant.get("event_type") != "no_event":
            events = [dominant]

    counters["original_event_days"] += int(bool(events))
    for event in events:
        source = source_name(event.get("evidence_source"))
        counters[f"source:{source}"] += 1

    kept = [event for event in events if source_name(event.get("evidence_source")) in allowed]
    kept = sorted(kept, key=event_score, reverse=True)
    counters["kept_event_days"] += int(bool(kept))
    counters["removed_events"] += max(0, len(events) - len(kept))

    return {
        **day,
        "event_count": len(kept),
        "dominant": kept[0] if kept else no_event(date),
        "events": kept[:max_events_per_day],
    }


def filter_record(record: dict[str, Any], allowed: set[str], max_events_per_day: int, counters: Counter) -> dict[str, Any]:
    timeline = record.get("event_timeline", {})
    if not isinstance(timeline, dict):
        return record
    days = timeline.get("days", [])
    if not isinstance(days, list):
        return record

    new_days = []
    for day in days:
        if isinstance(day, dict):
            new_days.append(filtered_day(day, allowed, max_events_per_day, counters))
        else:
            new_days.append(day)

    new_timeline = {
        **timeline,
        "filter_allowed_sources": sorted(allowed),
        "days": new_days,
    }
    counters["records"] += 1
    return {**record, "event_timeline": new_timeline}


def main() -> None:
    args = parse_args()
    allowed = {source_name(part.strip()) for part in args.allowed_sources.split(",") if part.strip()}
    allowed.discard("unknown")
    if not allowed:
        raise ValueError("--allowed_sources must include at least one known source.")

    counters: Counter = Counter()
    rows = [
        filter_record(record, allowed=allowed, max_events_per_day=args.max_events_per_day, counters=counters)
        for record in read_jsonl(Path(args.input))
    ]
    count = write_jsonl(Path(args.output), rows)
    manifest = {
        "input": str(Path(args.input)),
        "output": str(Path(args.output)),
        "records_written": count,
        "allowed_sources": sorted(allowed),
        "max_events_per_day": args.max_events_per_day,
        "stats": dict(sorted(counters.items())),
    }
    write_json(Path(args.output).with_suffix(".manifest.json"), manifest)
    print(manifest)


if __name__ == "__main__":
    main()
