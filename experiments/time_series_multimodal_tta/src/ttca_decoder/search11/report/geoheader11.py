"""Translate public weather product headers into dated, area-specific event updates.

A UGC purge time is the shelf life of the publication. It is *not* the end
of the event. It must exceed the retrieval cutoff, not the target window.
"""

import re
from datetime import datetime, timezone, timedelta
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import lru_cache

from eventclock11 import parse, CURRENT
from geoissue11 import Claim, Publication, Period, lookup

UTC = timezone.utc
LINES = re.compile(r"(?m)^[ \t]*([A-Z]{2}[CZ](?:[0-9A-Z>\-]+[ \t]*\n)*?[0-9A-Z>\-]*?\d{6}-)[ \t]*$")
CELL = re.compile(r"([A-Z]{2}[CZ])?(\d{3})(?:>(\d{3}))?")
PURGE = re.compile(r"(\d{2})(\d{2})(\d{2})")
MAX_WINDOW = 72 * 3600


def header(segment):
    if "$$" in segment:
        raise ValueError("Parse each segment separately")
    matches = list(LINES.finditer(segment.replace("\r", "")))
    if len(matches) != 1:
        return ""
    return re.sub(r"\s", "", matches[0][1])


def fields(code):
    """Reject non-geocodable 'all'/'000' and illegal county ranges. No silent partial decode."""
    if not code.endswith("-"):
        return (), None
    p = code[:-1].split("-")
    if len(p) < 2 or not PURGE.fullmatch(p[-1]):
        return (), None
    facts = set()
    prefix = None
    for s in p[:-1]:
        m = CELL.fullmatch(s)
        if not m:
            return (), None
        prefix = m[1] or prefix
        if not prefix or (m[3] is not None and prefix.endswith("C")):
            return (), None
        a = int(m[2])
        b = int(m[3] or m[2])
        if a == 0 or a > b:
            return (), None
        facts.update(prefix + f"{n:03d}" for n in range(a, b + 1))
    return tuple(sorted(facts)), p[-1]


def death(when, value):
    """UGC omits the month. Resolve its UTC day against adjacent calendar months.
    Reject a tie or a closest nominal date that is invalid (e.g., February 30).
    """
    data = PURGE.fullmatch(value or "")
    if not data:
        return None
    day, hour, minute = (int(v) for v in data.groups())
    if not 1 <= day <= 31 or not 0 <= hour < 24 or not 0 <= minute < 60:
        return None
    base = datetime.fromtimestamp(when, UTC)
    candidates = []
    for delta in (-1, 0, 1):
        year, month = divmod(base.year * 12 + (base.month - 1) + delta, 12)
        anchor = datetime(year, month + 1, 1, hour, minute, tzinfo=UTC)
        nominal = anchor + timedelta(days=day - 1)
        point = int(nominal.timestamp())
        candidates.append((abs(when - point), point, nominal.month == anchor.month))
    a, b, _ = sorted(candidates)
    return a[1] if a[2] and a[0] < b[0] else None


def build(r, g):
    assert g["uid"] == r["uid"] and g["stamp"] <= r["seen"]
    areas, purge = fields(g["ugc"])
    info, bad = parse(r["codes"])
    claims = []
    states = {}
    for ev in info:
        c = Claim(ev.key, ev.start, ev.end, ev.action in CURRENT)
        if c.event in states and c != states[c.event]:
            bad = True
        states[c.event] = c
        claims.append(c)
    return Publication(
        r["uid"],
        int(r["seen"]),
        death(g["stamp"], purge),
        areas,
        tuple(claims),
        datetime.fromtimestamp(g["stamp"], UTC).year,
        bad,
    )


class Archive:
    def __init__(self, raw, geo):
        if set(raw) != set(geo):
            raise ValueError("segments and time codes must cover the same fragments")
        by_office = defaultdict(list)
        self.entries = {}
        for k, g in geo.items():
            r = raw[k]
            item = build(r, g)
            self.entries[k] = item
            by_office[r["pil"][3:]].append(item)
        self.time = {}
        self.ordered = {}
        for key, group in by_office.items():
            ordered = sorted(group, key=lambda x: (x.visible, x.uid))
            self.ordered[key] = ordered
            self.time[key] = [r.visible for r in ordered]
        self.available = lru_cache(350)(self._available)

    def range(self, office, cutoff):
        a = self.time[office]
        return self.ordered[office][bisect_left(a, cutoff - MAX_WINDOW) : bisect_right(a, cutoff)]

    def _available(self, office, when):
        return lookup(self.range(office, when.cutoff), when, MAX_WINDOW)

    def search(self, office, hours, cutoff, start, end):
        if not (isinstance(hours, int) and 1 <= hours <= 72):
            raise ValueError("Unsupported window")
        # Can filter after resolving the latest visible revisions. A shorter
        # window cannot include any earlier update without the newer one.
        # A collision across calendar years remains conservatively excluded.
        z = self.available(office, Period(cutoff, start, end))
        return {k: v for k, v in z.items() if cutoff - self.entries[k].visible <= hours * 3600}
