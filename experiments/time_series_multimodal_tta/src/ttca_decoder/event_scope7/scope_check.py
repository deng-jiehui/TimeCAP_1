"""Only change the permission to use a previously read report. No retrieval or learned parameters."""
from dataclasses import dataclass
import numpy as np
from evidence_bound import apply, ACCEPTED

NO_DOC, UNSPECIFIED, MATCHED, WRONG_SUBJECT, NO_OVERLAP, OBSERVED, INVALID, FUTURE = range(8)
REASON = ("no_document", "no_structured_scope", "matched", "different_subject", "no_overlap",
          "past_observation", "incomplete_scope", "unavailable_at_cut")


@dataclass(frozen=True)
class Request:
    subjects: frozenset
    cutoff: int
    start: int
    end: int

    def __post_init__(self):
        if not self.cutoff <= self.start < self.end:
            raise ValueError("invalid forecast interval")


def reason(report, request):
    if report is None:
        return NO_DOC
    if report.available >= request.cutoff:
        return FUTURE
    if report.kind == "unspecified":
        # A document without explicit event coverage keeps the previous evidence checks.
        return UNSPECIFIED
    if report.kind == "observed":
        return OBSERVED
    if report.kind != "interval" or not report.parts:
        return INVALID
    # Require both fields on the very same segment. A different matching area
    # cannot lend its end time to an expired segment in the requested area.
    matching = [segment for segment in report.parts if segment.subjects & request.subjects]
    if not matching:
        return WRONG_SUBJECT
    for part in matching:
        if part.left is not None and part.right is not None and part.left >= part.right:
            continue
        if ((part.left is None or part.left < request.end) and
                (part.right is None or part.right > request.start)):
            return MATCHED
    return NO_OVERLAP


def scoped(prior, logits, age, effect, flags):
    flags = np.asarray(flags)
    assert flags.shape == age.shape
    assert np.isin(flags, np.arange(len(REASON))).all()
    allow = (flags == UNSPECIFIED) | (flags == MATCHED)
    assert np.all(~allow | np.isfinite(age))
    posterior, info = apply(prior, logits, np.where(allow, age, np.inf), effect)
    used = info["reason"] == ACCEPTED
    assert not (used & ~allow).any()
    idle = ~used.any(-1)
    np.testing.assert_array_equal(posterior[idle], prior[idle])
    return posterior, info
