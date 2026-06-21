import csv
import json
import math
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def raise_csv_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = int(limit / 10)


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: Path, records) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            f.write("\n")
            count += 1
    return count


def normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")


def row_get(row: dict, *candidates: str, default: str = "") -> str:
    normalized = {normalize_key(k): v for k, v in row.items()}
    for name in candidates:
        value = normalized.get(normalize_key(name))
        if value is not None:
            return str(value).strip()
    return default


def parse_float(value, default=None):
    if value is None:
        return default
    text = str(value).strip().replace(",", "")
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def parse_date(value):
    """Return (date_yyyy_mm_dd, datetime_iso_or_empty, precision)."""
    if value is None:
        return "", "", "missing"
    text = str(value).strip().strip('"')
    if not text:
        return "", "", "missing"

    cleaned = text.replace(" UTC", "+00:00").replace("Z", "+00:00")
    formats = [
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S %z",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%m/%d/%Y",
        "%B %d, %Y",
        "%b %d, %Y",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(cleaned, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            dt = dt.astimezone(timezone.utc)
            precision = "date" if fmt in {"%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y"} else "datetime"
            return dt.date().isoformat(), dt.isoformat(), precision
        except ValueError:
            pass

    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
        return dt.date().isoformat(), dt.isoformat(), "datetime"
    except ValueError:
        return "", "", "invalid"


def date_to_ordinal(date_text: str) -> int:
    return datetime.strptime(date_text, "%Y-%m-%d").date().toordinal()


def compact_text(value: str, max_chars: int = 4000) -> str:
    text = re.sub(r"\s+", " ", value or "").strip()
    return text[:max_chars]


def tokenize(text: str):
    return re.findall(r"[a-z][a-z0-9]{2,}", (text or "").lower())


def mean_std(values):
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return 0.0, 0.0
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return mean, math.sqrt(max(var, 0.0))


def counter_from_records(records, key):
    return dict(Counter(str(r.get(key, "")) for r in records))


def file_size(path: Path):
    return path.stat().st_size if path.exists() else 0


def atomic_replace(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, dst)

