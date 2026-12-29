"""Time check for selected event notices. Pure parser, with no target series or model.

The signed protocol keeps general context even if timing cannot be extracted.
This stricter gate can be used on a segment before calling it target-window
event evidence. It never rewrites a signed record or extends the search window.
"""

from datetime import datetime, timezone
from dataclasses import dataclass
import re

UTC = timezone.utc
CODE = re.compile(
    r"/O\.(?P<act>[A-Z]{3})\.(?P<event>[A-Z0-9]{4}\.[A-Z0-9]{2}\.[A-Z]\.\d{4})\."
    r"(?P<start>\d{6}T\d{4}Z)-(?P<end>\d{6}T\d{4}Z)/"
)
VOID = "000000T0000Z"
CURRENT = {"NEW", "CON", "EXT", "EXA", "EXB", "COR", "EXP"}
INACTIVE = {"UPG", "CAN"}
STATES = ("intersects", "outside", "closed", "unknown")


def epoch(t):
    """A zero beginning includes the present. A zero end means until further notice."""
    if t == VOID:
        return None
    v = datetime.strptime(t, "%y%m%dT%H%MZ").replace(tzinfo=UTC)
    return int(v.timestamp())


@dataclass(frozen=True)
class Event:
    key: str
    action: str
    start: int | None
    end: int | None

    def overlaps(self, lo, hi):
        if lo >= hi:
            raise ValueError("Expected a nonempty half-open time window")
        return (
            self.action in CURRENT
            and (self.start is None or self.start < hi)
            and (self.end is None or self.end > lo)
        )


@dataclass(frozen=True)
class Check:
    status: str
    matched: tuple
    coded: int
    active: int
    bad: bool

    @property
    def accepted(self):
        return self.status == "intersects" and not self.bad


def parse(text):
    """One original product segment. Do not pool segments that may cover different areas."""
    if "$$" in text:
        raise ValueError("Split the announcement at the segment boundary first")
    hits = list(CODE.finditer(text))
    broken = text.count("/O.") != len(hits)
    out = {}
    for match in hits:
        action = match["act"]
        if action == "ROU":
            continue
        if action not in CURRENT | INACTIVE:
            broken = True
            continue
        try:
            a, b = epoch(match["start"]), epoch(match["end"])
        except ValueError:
            broken = True
            continue
        if a is not None and b is not None and a >= b and action in CURRENT:
            broken = True
            continue
        v = Event(match["event"], action, a, b)
        out[v] = None
    return tuple(out), broken


def check(text, *, available, cutoff, start, end):
    """Time-only gate. The caller must still enforce area, revision and visibility requirements."""
    if not (0 < available <= cutoff < start < end):
        raise ValueError("Announcement unavailable at cutoff, or window already opened")
    events, bad = parse(text)
    # A given event key cannot be simultaneously closed and active in one area/segment.
    closing = {v.key for v in events if v.action in INACTIVE}
    on = [v for v in events if v.action in CURRENT]
    bad |= any(v.key in closing for v in on)
    ends = {}
    for v in on:
        if v.key in ends and ends[v.key] != (v.start, v.end):
            bad = True
        ends[v.key] = (v.start, v.end)
    matched = tuple(v for v in on if v.overlaps(start, end))
    if bad or not events:
        status = "unknown"
    elif matched:
        status = "intersects"
    elif on:
        status = "outside"
    else:
        status = "closed"
    return Check(status, matched, len(events), len(on), bad)


def eligible_segment(text, **window):
    """Return only matching event descriptors, never all warnings from an accepted mixed segment."""
    decision = check(text, **window)
    return decision.matched if decision.accepted else ()
