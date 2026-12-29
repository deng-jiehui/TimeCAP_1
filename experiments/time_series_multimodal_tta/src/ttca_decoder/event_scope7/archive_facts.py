"""Normalize *visible excerpts* into dated intervals, reported observations or unspecified material.

The source format, not a task ID, determines which fields are available. County names
are only for descriptive diagnostics. No classifier, ranker or threshold uses them.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import re
from time_fields import facts

# County code to public bulletin spelling. Boundaries are the registry's county, not a city polygon.
NAMES = {"NYC061": ("NEW YORK NY", "NEW YORK (MANHATTAN) NY", "MANHATTAN NY"),
         "TXC201": ("HARRIS TX",), "CAC075": ("SAN FRANCISCO CA",)}
DATE = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\+00:00|Z)"
INTERVAL = re.compile(r"\b([A-Z]{2}[CZ]\d{3}) (ongoing|" + DATE + r") to (until further notice|" + DATE + r")")
OBS = re.compile(r"\b\d{1,2}\.\d+N\s+\d{1,3}\.\d+W\s+(\d\d/\d\d/\d{4})\b")
COUNTY = re.compile(r"^(?:[A-Z]?\d+(\.\d+)?\s+(?:INCH|MPH|KT|KNOTS|FOOT|FEET|FT)\s+)?"
                    r"([A-Z][A-Z.'() -]*? [A-Z]{2})(?:\s|$)")


@dataclass(frozen=True)
class Piece:
    subjects: frozenset
    left: int | None
    right: int | None


@dataclass(frozen=True)
class Evidence:
    available: int
    kind: str
    parts: tuple = ()
    counties: tuple = ()
    dated: int = 0
    newest_date: str = ""


@lru_cache(maxsize=None)
def areas(task):
    return frozenset(facts(task))


def stamp(text):
    if text in {"ongoing", "until further notice"}:
        return None
    return int(datetime.fromisoformat(text).timestamp())


def extract(document):
    available = int(document["ts"])
    text = document["text"]
    if document["stream"] == "active":
        pieces = tuple(Piece(frozenset((zone,)), stamp(a), stamp(b))
                       for zone, a, b in INTERVAL.findall(text))
        return Evidence(available, "interval" if pieces else "unknown_interval", pieces)
    hits = list(OBS.finditer(text))
    if hits and "CITY LOCATION" in text and "COUNTY LOCATION" in text:
        # The source identifies completed observations. The time each observation
        # occurred cannot be later than the publication for a historical report.
        # Do not impute a duration or a local time zone from a publication title.
        places, dates = [], []
        for match in hits:
            try:
                dates.append(datetime.strptime(match[1], "%m/%d/%Y").date().isoformat())
            except ValueError:
                return Evidence(available, "unknown_observation")
            name = COUNTY.match(text[match.end():].strip())
            value = name[2] if name else ""
            places.append(value if value.count("(") == value.count(")") else "")
        date = max(dates)
        if date > datetime.fromtimestamp(available, timezone.utc).date().isoformat():
            return Evidence(available, "unknown_observation")
        return Evidence(available, "observed", counties=tuple(places), dated=len(hits), newest_date=date)
    return Evidence(available, "unspecified")


def location(e, target):
    if e.kind == "interval":
        return "includes" if any(x.subjects & target for x in e.parts) else "outside"
    expected = {name for code in target for name in NAMES.get(code, ())}
    if not expected or not e.counties:
        return "unknown"
    if set(e.counties) & expected:
        return "includes"
    if "" in e.counties:
        return "unknown"
    return "outside"


def timing(e, start, end):
    if e.kind == "observed" and e.available <= start:
        return "past_observation"
    if e.kind != "interval":
        return "unknown"
    if any((x.left is None or x.left < end) and (x.right is None or x.right > start)
           for x in e.parts):
        return "overlap"
    return "disjoint"
