"""Prospective single follow-up contract. No dataset name, labels, fitted constants or archive policy."""
from dataclasses import dataclass
from math import isfinite
import numpy as np
from evidence_bound import ACCEPTED, apply


@dataclass(frozen=True)
class Task:
    subject: str
    cutoff: int
    start: int
    end: int
    # In priority order fixed before the article. Canonical measurement, canonical unit.
    needs: tuple[tuple[str, str], ...]

    def __post_init__(self):
        if not self.subject or not self.cutoff <= self.start < self.end:
            raise ValueError("invalid target")
        if not self.needs or any(not a or not b for a,b in self.needs):
            raise ValueError("missing measurement or unit")


@dataclass(frozen=True)
class Claim:
    subject: str
    measurement: str
    unit: str
    value: float
    start: int
    end: int
    available: int
    event: str                      # stable incident identifier, not the article URL
    lineage: frozenset[str]         # upstream origin(s), not a syndication partner
    verified: bool = True

    def covers(self, task):
        return (self.verified and bool(self.event) and bool(self.lineage) and all(self.lineage)
                and self.available < task.cutoff and self.subject == task.subject
                and isfinite(self.value) and max(self.start, task.start) < min(self.end, task.end))


@dataclass(frozen=True)
class Catalog:
    """Publicly advertised capability. No excerpt, claim value, or future publication allowed."""
    subject: str
    measurement: str
    unit: str
    lineage: frozenset[str]
    known_at: int


@dataclass(frozen=True)
class Request:
    task: Task
    known: tuple[Claim, ...]
    source: Catalog


def plan(task, known, catalog):
    """Ask for one missing field only if a separate source advertises it before cutoff."""
    known = tuple(known)
    if any(q.available >= task.cutoff for q in known):
        raise ValueError("a later claim cannot enter the search state")
    if any(not q.lineage or not all(q.lineage) or not q.event for q in known):
        return None
    roots = frozenset().union(*(q.lineage for q in known))
    filled = {(q.measurement, q.unit) for q in known if q.covers(task)}
    for field in task.needs:
        if field in filled:
            continue
        for cap in catalog:
            if (cap.known_at < task.cutoff and cap.subject == task.subject
                    and (cap.measurement, cap.unit) == field and cap.lineage and all(cap.lineage)
                    and not roots.intersection(cap.lineage)):
                return Request(task, known, cap)
    return None


def validate(request, claim):
    if request is None:
        return "no_independent_gap"
    t, cap = request.task, request.source
    if plan(t, request.known, (cap,)) != request:
        return "invalid_request"
    if claim is None:
        return "no_result"
    if not claim.verified or not claim.event or not claim.lineage or not all(claim.lineage):
        return "unverified"
    if claim.available >= t.cutoff:
        return "unavailable"
    if t.cutoff - claim.available > 336 * 3600:
        return "outside_archive"
    if claim.subject != t.subject:
        return "wrong_subject"
    if not isfinite(claim.value):
        return "missing_value"
    if not claim.covers(t):
        return "wrong_window"
    for q in request.known:
        if q.event == claim.event:
            return "same_incident"
        if q.covers(t) and (q.measurement, q.unit) == (claim.measurement, claim.unit):
            return "known_measurement"
        if claim.lineage.intersection(q.lineage):
            return "shared_origin"
    if (claim.measurement, claim.unit) != (cap.measurement, cap.unit):
        return "wrong_field"
    if claim.lineage != cap.lineage:
        return "unconfirmed_origin"
    return "eligible"


def follow(prior, offset, slope, request, claim, logits, effect):
    """Post-read guard. Directly retain the uncalibrated probability and its historical decision.

    The frozen upstream reader must supply both a direction judgment and a proposed
    log-odds effect for the verified claim. No new threshold or likelihood is fitted.
    """
    if prior.ndim != 1 or len(prior) not in (2,3) or offset.shape != prior.shape or slope.shape != prior.shape:
        raise ValueError("invalid decision state")
    if not (np.isfinite(offset).all() and np.isfinite(slope).all() and (prior > 0).all()
            and abs(prior.sum()-1) < 1.e-10):
        raise ValueError("invalid baseline")
    def result(prob, reason):
        return prob, int((offset+slope*prob).argmax()), reason
    reason = validate(request, claim)
    if reason != "eligible":
        return result(prior.copy(), reason)
    try:
        log = np.asarray(logits, dtype=float)
        delta = np.asarray(effect, dtype=float)
    except (ValueError, TypeError, OverflowError):
        return result(prior.copy(), "invalid_signal")
    if log.shape != (4,) or delta.shape != prior.shape or not all(np.isfinite(x).all() for x in (log, delta)):
        return result(prior.copy(), "invalid_signal")
    age = (request.task.cutoff-claim.available)/3600.
    post, info = apply(prior[None], log[None,None], np.array([[age]]), delta[None,None])
    if info["reason"][0,0] != ACCEPTED:
        return result(prior.copy(), "unsupported_direction")
    if np.array_equal(post[0], prior):
        return result(prior.copy(), "zero_change")
    return result(post[0], "bounded_update")
