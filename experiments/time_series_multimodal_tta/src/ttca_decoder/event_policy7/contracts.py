"""Executable examples of the proposed training interfaces, no model or label I/O.

Times are UTC seconds on the historical timeline. The archive, not the agent,
supplies timing, lineage and content digests. A release-time audit of the
underlying archive remains necessary. None of these examples grants approval
to start a train, calibration or test run.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import isclose, isfinite
from typing import Mapping


@dataclass(frozen=True)
class Evidence:
    """One fact with the raw archived bytes held outside the model."""
    lineage: str
    product: str  # routine or event, assigned by a source audit
    digest: str
    published: int
    version_available: int
    scope: str
    variable: str
    kind: str  # observed, outlook or notice
    start: int
    end: int
    withdrawn_at: int | None = None


def admissible(item: Evidence, raw: bytes, *, cutoff: int, horizon_end: int,
               scope: str, variable: str, event_only: bool,
               seen: frozenset[str] = frozenset()) -> str:
    """Conservative direct-support check. Lagged proxies need a separate rule."""
    if horizon_end <= cutoff:
        raise ValueError("empty forecast horizon")
    if not raw or sha256(raw).hexdigest() != item.digest:
        return "snapshot"
    if not item.lineage or item.lineage in seen:
        return "unverified_or_duplicate_origin"
    if item.product not in ("routine", "event") or (event_only and item.product != "event"):
        return "source_type"
    if not 0 < item.published <= item.version_available < cutoff:
        return "late_or_unverifiable"
    if item.withdrawn_at is not None and item.withdrawn_at <= cutoff:
        return "withdrawn"
    if not scope or not variable or (item.scope, item.variable) != (scope, variable):
        return "scope_or_variable"
    if item.end <= item.start:
        return "invalid_interval"
    if item.kind == "observed":
        return "ok" if item.end <= item.published else "unavailable_observation"
    if item.kind not in ("outlook", "notice"):
        return "unrecognized_kind"
    if item.start >= horizon_end or item.end <= cutoff:
        return "outside_horizon"
    return "ok"


@dataclass(frozen=True)
class Rule:
    """A candidate can express a direction, never a probability chosen by the LLM."""
    key: str
    requires: tuple[str, ...]
    vetoes: tuple[str, ...]
    class_index: int
    direction: int
    proposed_at: int
    expires: int

    def trigger(self, facts: Mapping[str, bool | None], *, cutoff: int,
                certified_at: int | None, classes: int) -> int:
        if not self.key or not self.requires or not self.vetoes:
            raise ValueError("condition and counterexample required")
        if set(self.requires) & set(self.vetoes):
            raise ValueError("contradictory condition")
        if self.direction not in (-1, 1) or not 0 <= self.class_index < classes:
            raise ValueError("invalid target")
        if certified_at is None or not self.proposed_at < certified_at < cutoff < self.expires:
            return 0
        if any(facts.get(k) is not True for k in self.requires):
            return 0
        # Unknown is not evidence of absence, especially for a withdrawal.
        if any(facts.get(k) is not False for k in self.vetoes):
            return 0
        return self.direction


@dataclass(frozen=True)
class Branch:
    """A prediction serialized before the answer is available."""
    case: str
    cutoff: int
    target_end: int
    prefix: str  # hash of identical history, background, reader and previous actions
    action: str
    probabilities: tuple[float, ...]
    frozen_at: int
    queries: int
    def __post_init__(self):
        p = self.probabilities
        if not (0 < self.cutoff < self.target_end and self.frozen_at == self.cutoff):
            raise ValueError("bad simulated decision clock")
        if not all((self.case, self.prefix, self.action)) or self.queries not in (0, 1, 2):
            raise ValueError("invalid trajectory")
        if len(p) < 2 or not all(isfinite(v) and 0 <= v <= 1 for v in p):
            raise ValueError("bad probability")
        if not isclose(sum(p), 1.0, rel_tol=0, abs_tol=1.e-8):
            raise ValueError("not a distribution")


def brier(p: tuple[float, ...], y: int) -> float:
    if not 0 <= y < len(p):
        raise ValueError("label outside the predefined class set")
    return sum((value - int(k == y)) ** 2 for k, value in enumerate(p)) / 2


def compare(left: Branch, right: Branch, *, y: int, released_at: int,
            update_at: int, next_cutoff: int) -> tuple[float, str | None]:
    """Positive gain favors left. Ties do not manufacture training preferences."""
    def identity(x):
        return x.case, x.cutoff, x.target_end, x.prefix, len(x.probabilities)

    if identity(left) != identity(right) or left.action == right.action:
        raise ValueError("incomparable branches")
    if not left.target_end <= released_at <= update_at < next_cutoff:
        raise ValueError("not yet eligible for the next training origin")
    gain = brier(right.probabilities, y) - brier(left.probabilities, y)
    preferred = None if abs(gain) <= 1.e-12 else (left.action if gain > 0 else right.action)
    return gain, preferred


@dataclass(frozen=True)
class Confirmation:
    """Eligibility metadata from an external, time-blocked verification step."""
    rule_key: str
    block_start: int
    block_end: int
    last_release: int
    lower_gain: float   # multiplicity-adjusted bound from independent later blocks
    contradicted: bool
    enough_support: bool
    informative: bool


def approve(rule: Rule, proof: Confirmation, *, as_of: int) -> bool:
    """The model cannot self-approve. Missing or indeterminate proof fails closed."""
    return (
        proof.rule_key == rule.key
        and rule.proposed_at < proof.block_start < proof.block_end
        <= proof.last_release <= as_of < rule.expires
        and isfinite(proof.lower_gain) and proof.lower_gain > 0
        and proof.contradicted is False
        and proof.enough_support is True and proof.informative is True
    )
