"""Generic event search primitive. No task, text generator, target or time-series dependency.

An item is eligible only via a revision applying to a named subarea. The responses
carry individual claims and the source fragment id. Consumers must not promote
the rest of the fragment to verified status merely because one claim matched.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Claim:
    event: str
    start: int | None
    end: int | None
    active: bool


@dataclass(frozen=True)
class Publication:
    uid: str
    visible: int
    expires: int | None
    areas: tuple[str, ...]
    claims: tuple[Claim, ...]
    cycle: int
    conflict: bool = False


@dataclass(frozen=True)
class Period:
    cutoff: int
    start: int
    end: int

    def __post_init__(self):
        if not 0 < self.cutoff < self.start < self.end:
            raise ValueError("Forecast must precede a nonempty target window")

    def intersects(self, c: Claim):
        if not c.active:
            return False
        a = c.start if c.start is not None else self.cutoff
        b = c.end if c.end is not None else self.end
        return max(a, self.start) < min(b, self.end)


@dataclass(frozen=True)
class Result:
    uid: str
    status: str
    matched: tuple[tuple[Claim, tuple[str, ...]], ...] = ()

    def __post_init__(self):
        if bool(self.matched) != (self.status == "eligible"):
            raise ValueError("A positive answer requires the exact matched claims and areas")


def visible_at(updates, period, seconds):
    if not (0 < seconds <= 72 * 3600):
        raise ValueError("Allowed lookback is positive and at most 72 hours")
    return {r.uid: r for r in updates if 0 <= period.cutoff - r.visible <= seconds}


def lookup(updates, period, seconds, *, areas=None):
    """Inspect all visible revisions *before* suppression, keyword ranking, or taking top-k.

    A withdrawal in area A must not close B. An expired revision cannot resurrect
    an older version. Simultaneous contradictory updates and ambiguous cycles
    conservatively withhold the affected claims. Missing geography with a known
    key can invalidate an older claim, but cannot establish one on its own.
    """
    rows = visible_at(updates, period, seconds)
    selected_areas = None if areas is None else frozenset(areas)
    history = defaultdict(list)
    blocked = defaultdict(int)
    for r in rows.values():
        for c in r.claims:
            if not r.areas:
                blocked[c.event] = max(blocked[c.event], r.visible)
            for area in r.areas:
                if selected_areas is None or area in selected_areas:
                    history[c.event, area].append((r, c))
    result = defaultdict(lambda: defaultdict(set))
    cause = defaultdict(set)
    for (key, area), group in history.items():
        seen = max(r.visible for r, c in group)
        active = [(r, c) for r, c in group if r.visible == seen]
        possible = {c for r, c in active}
        reject = (
            len(possible) != 1
            or any(r.conflict or r.expires is None for r, c in active)
            or len({r.cycle for r, c in group}) != 1
            or blocked[key] >= seen
        )
        for r, c in group:
            if r.visible < seen:
                cause[r.uid].add("replaced")
            elif reject:
                cause[r.uid].add("conflict")
            elif not c.active:
                cause[r.uid].add("closed")
            elif r.expires <= period.cutoff:
                cause[r.uid].add("expired")
            elif not period.intersects(c):
                cause[r.uid].add("outside")
            else:
                result[r.uid][c].add(area)
    output = {}
    for uid, r in rows.items():
        if uid in result:
            pairs = tuple(
                (claim, tuple(sorted(z)))
                for claim, z in sorted(result[uid].items(), key=lambda v: v[0].event)
            )
            output[uid] = Result(uid, "eligible", pairs)
        else:
            denied = cause[uid]
            default = "unknown" if not r.claims or not r.areas else "area"
            why = next(
                (v for v in ("conflict", "replaced", "expired", "outside", "closed") if v in denied),
                default,
            )
            output[uid] = Result(uid, why)
    return output


def select(checked, preference: Callable, *, require_word=False, limit=3, identity=None):
    """No silent expansion of the requested time window. Equal ranks use the stable document id."""
    if not 1 <= limit <= 3:
        raise ValueError("Use one to three results")
    ranked = []
    for uid, r in checked.items():
        if not r.matched:
            continue
        score = preference(uid)
        if require_word and not score[0]:
            continue
        ranked.append((score, uid))
    seen = set()
    result = []
    for _, uid in sorted(ranked, reverse=True):
        key = identity(uid) if identity else uid
        if key in seen:
            continue
        seen.add(key)
        result.append(checked[uid])
        if len(result) == limit:
            break
    return tuple(result)
