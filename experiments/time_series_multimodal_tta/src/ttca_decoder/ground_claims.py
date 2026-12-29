"""Deterministic, label-blind English claim reader for the seven TimeCAP tasks.

The parser emits evidence candidates using text, task schema and window length
only. Verification never changes those assignments. A status describes an
operational atomic assertion, not the truth of the entire sentence.
"""
from dataclasses import dataclass, replace
import math
import re

import numpy as np

OPS = ("change", "level", "peak", "trough", "mean", "unknown")
MORT = "healthcare_mortality"
POS = "healthcare_positive"
NA = float("nan")


@dataclass(frozen=True)
class Claim:
    var: int                        # source column, excluding the timestamp
    start: int                      # zero-based, inclusive
    stop: int                       # exclusive
    op: str                         # OPS
    text: str                       # contiguous original substring
    begin: int
    end: int
    precision: int                  # 2 explicit, 1 coarse, 0 default/absent
    value: float = NA               # asserted quantity, raw units
    direction: int = 0              # sign only, 0 = no directional assertion
    actual: float = NA              # recomputed operand in source units
    status: int = 0                 # -1 contradicted, 0 unresolved, 1 supported
    unit: str = ""
    tol: float = 0.                 # half the last printed digit
    decidable: bool = True          # ambiguous time, unit, reference etc.
    monotone: bool = False          # an explicit every-step assertion


def _variables(*patterns):
    return re.compile(r"\b(?:" + "|".join(f"({p})" for p in patterns) + r")\b", re.I)


WX = _variables(r"(?:relative )?humidity|moisture levels?", r"(?:(?:air|atmospheric|barometric) )?pressure",
                r"(?:air )?temperatures?", r"wind speeds?|winds?(?! direction)", r"wind directions?")
FIN = _variables(r"s\s*&\s*p\s*500", r"vix|volatility index", r"nikkei(?:\s*225)?",
                 r"ftse(?:\s*100)?", r"gold(?: futures)?", r"(?:crude )?oil(?: futures)?",
                 r"eur\s*[/\-]\s*usd", r"usd\s*[/\-]\s*j(?:py|yp)", r"usd\s*[/\-]\s*cny")
DEATHS = _variables(r"(?:flu|influenza)(?:[ -]related)?(?: deaths?)?", r"pneumonia(?:[ -]related)?(?: deaths?)?",
                    r"(?:total|all|overall)(?: number of)? deaths?(?! rates?)|all[ -]cause deaths?",
                    r"(?:combined |overall )?(?:mortality (?:rate|percentage|percent|ratio)|death rates?)")
FLU = _variables(r"(?:total |number of )(?:respiratory )?specimens (?:tested|collected)",
                 r"(?:influenza|flu|type|strain) a", r"(?:influenza|flu|type|strain) b",
                 r"positivity(?: (?:rate|ratio))?|(?:percentage|rate|ratio) of (?:respiratory )?"
                 r"(?:specimens testing positive|positive(?: influenza)? (?:specimens|cases|samples))|"
                 r"positive (?:cases|specimens|samples)(?: (?:ratio|rate))?")
UP = re.compile(r"\b(?:increas\w*|ris(?:e|es|en|ing)|rose|gain\w*|climb\w*|jump\w*|"
                r"growth|grew|growing|upward\w*|uptrend|surge\w*|surgin\w*|rallied|warming|"
                r"higher|recover(?:ed|y|ing)|appreciat\w*)\b", re.I)
DOWN = re.compile(r"\b(?:decreas\w*|declin\w*|drop\w*|fall\w*|fell|dipp?\w*|reduct\w*|"
                  r"downward\w*|downtrend|cooling|lower|loss\w*|depreciat\w*|slid)\b", re.I)
FUZZY = re.compile(r"\b(?:morning|afternoon|night(?:time)?|evening|overnight|midday|noon|"
                   r"midnight|dawn|dusk|sunrise|sunset|mid[- ]period)\b", re.I)
FUTURE = re.compile(r"\b(?:will|might|may|could|should|predict\w*|forecast\w*|likely|expected|"
                    r"tomorrow|upcoming|next|future|potential(?:ly)?)\b", re.I)
BOUNDARY = re.compile(r"\b(?:suggesting|indicating|reflecting|potentially|implying|which|implies|"
                      r"indicates|suggests|possibly|signaling|consistent with)\b", re.I)
SENT = re.compile(r"[.!?;](?=\s|$)|\n+")
SPAN = re.compile(r"\b(?:last|past|first|final|initial|recent)\s+(\d+|one|two|three|four|five|six|"
                  r"seven|eight|nine|ten|twelve)[ -]+(?:(?:market|trading) )?(hour|day|week)s?\b", re.I)
POINT = re.compile(r"\b(?:hour|day|week)\s+(\d{1,4})\b", re.I)
WORDS = dict(zip("one two three four five six seven eight nine ten twelve".split(), [*range(1, 11), 12]))
YEAR = re.compile(r"(?<![.\d])(?:19|20)\d{2}(?![.\d])")


def schema(ds):
    if ds.startswith("weather_"):
        return WX, 5, "hour"
    if ds.startswith("finance_"):
        return FIN, 9, "day"
    if ds == POS:
        return FLU, 6, "week"
    if ds == MORT:
        return DEATHS, 4, "week"
    raise ValueError(f"Unknown dataset {ds}")


def unit_for(ds, var):
    if ds.startswith("weather_"):
        return ("%", "hpa", "k", "m/s", "deg")[var]
    if ds.startswith("finance_"):
        return "price"
    return "%" if var >= 3 else "count"


def verify(ds, claim, raw):
    """Re-execute a claim on its assigned (possibly perturbed) interval/column."""
    c = replace(claim, actual=NA, status=0)
    x = np.asarray(raw)
    if (x.ndim != 2 or c.op not in OPS or not 0 <= c.var < x.shape[1]
            or not 0 <= c.start < c.stop <= len(x)):
        raise ValueError("Claim outside schema or window")
    vals = np.asarray(x[c.start:c.stop, c.var], dtype=np.float64)
    if not np.isfinite(vals).all() or c.op == "unknown":
        return c
    if c.op == "change":
        if len(vals) < 2 or (ds.startswith("weather_") and c.var == 4):
            return c
        actual = vals[-1] - vals[0]
    elif c.op == "level":
        actual = vals[-1]
    elif c.op == "peak":
        actual = vals.max()
    elif c.op == "trough":
        actual = vals.min()
    else:
        actual = vals.mean()
    c = replace(c, actual=float(actual))
    if not c.decidable or (c.unit and unit_for(ds, c.var) != c.unit):
        return c
    if c.op == "change" and c.direction:
        good = (np.all(np.diff(vals) * c.direction > 0) if c.monotone
                else actual * c.direction > 0)
        if math.isfinite(c.value):
            good = good and abs(actual - c.value) <= c.tol + 1e-5
    elif math.isfinite(c.value):
        # The archived DeepSeek inputs use two decimals for rates and exact counts.
        printed = float(format(actual, ".2f"))
        good = abs(printed - c.value) <= c.tol + 1e-10
    else:
        return c
    return replace(c, status=1 if good else -1)


def _interval(s, n, kind):
    explicit = list(SPAN.finditer(s))
    if explicit:
        span = explicit[-1]
        num, u = span.groups()
        k = int(num) if num.isdigit() else WORDS[num.lower()]
        if not 0 < k <= n or u.lower() != kind:
            return 0, n, 0, False
        if len(explicit) > 1 and len([e for e in explicit if e[1] != str(n)]) > 1:
            return 0, n, 1, False
        if k != n:
            return (0, k, 2, True) if span[0].lower().startswith(("first", "initial")) else (n-k, n, 2, True)
    points = list(POINT.finditer(s))
    if points:
        ids = [int(p[1]) for p in points]
        if len(ids) == 2 and 1 <= ids[0] < ids[1] <= n and all(
                p[0].lower().startswith(kind) for p in points):
            return ids[0]-1, ids[1], 2, True
        return 0, n, 0, False
    if FUZZY.search(s):
        return 0, n, 1, False
    early = re.search(r"\b(?:initially|first half|early|earlier|at the beginning)\b", s, re.I)
    late = re.search(r"\b(?:later|latter|recently|(?:final|recent|last) (?:hours|days|weeks)|"
                     r"(?:toward[s]?|near) the end|second half)\b", s, re.I)
    if early and late:
        return 0, n, 1, False
    if late or early:
        exact = bool(re.search(r"\b(?:first|latter|second) half\b", s, re.I))
        return (n//2, n, 2 if exact else 1, exact) if late else (0, n//2, 2 if exact else 1, exact)
    return 0, n, 2 if explicit else 0, True


# Only bind a number if syntax also supplies an endpoint, date, or operator.
NUMBER = (r"(?<![.\w])(?:\$\s*)?[+-]?(?:\d+(?:,\d{3})*)(?:\.\d+)?(?:e[+-]?\d+)?"
          r"(?:\s*(?:%|percent(?:age points)?\b|hpa\b|mb\b|m/s\b|mph\b|kts?\b|"
          r"deg(?:rees)?\b|°?[cfk]\b|celsius\b|fahrenheit\b|kelvin\b|million\b))?"
          r"(?!\w|\.\d|,\d|[ -]+(?:hours?|days?|weeks?)\b)")
PAIR = re.compile(r"\bfrom\s+(" + NUMBER + r")(?: at the (?:start|beginning))?\s+to\s+(" + NUMBER + ")", re.I)
POINT_VALUE = re.compile(r"(" + NUMBER + r")(?: positive specimens| positivity rate)?\s+"
                         r"(?:in|at|during|by|on|for) (?:the )?"
                         r"(week|hour|day) (\d{1,4})\b", re.I)
VALUE_POINT = re.compile(r"\b(week|hour|day) (\d{1,4})\b(?:\s*[,=:]\s*|\s+(?:was|at|of|reached)\s+)("
                         + NUMBER + ")", re.I)
LEVEL = re.compile(r"\b(peak(?:ed|ing)?|highest(?: point| level)?|trough|low(?:est)?(?: point| level)?|"
                   r"averag(?:e|ed|ing)|mean|end(?:ed|ing)?|closing|closed|latest|recent week|"
                   r"start(?:ed|ing)?|initial(?:ly)?)\b"
                   r"(?:\s+(?:point|higher|lower|ratio|rate|percentage|value|level|of|was|at|is|to|around|"
                   r"about|approximately|reached|near|slightly|weekly|the|a)){0,6}\s+(" + NUMBER + ")", re.I)


def _quantity(token, expected):
    """Return canonical value, rounding tolerance and unit consistency."""
    m = re.fullmatch(r"(\$)?\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(.*)", token.lower().replace(",", ""))
    if not m:
        return NA, 0., False
    money, numeral, suffix = m.groups()
    value = float(numeral)
    base, _, scale = numeral.partition("e")
    if not math.isfinite(value) or abs(int(scale or 0)) > 20:
        return NA, 0., False
    tolerance = .5 * 10.**(int(scale or 0) - len(base.partition(".")[2]))
    if money and expected != "price":
        return value, tolerance, False
    if not suffix:
        return value, tolerance, True
    if expected == "k":
        if suffix in ("c", "°c", "celsius"):
            return value + 273.15, tolerance, True
        if suffix in ("f", "°f", "fahrenheit"):
            return (value - 32) * (5 / 9) + 273.15, tolerance * (5 / 9), True
    if expected == "count" and suffix == "million":
        return value * 1e6, tolerance * 1e6, True
    allowed = {"%": ("%", "percent"), "k": ("kelvin", "k", "°k"), "hpa": ("hpa", "mb"),
               "m/s": ("m/s",), "deg": ("deg", "degrees")}
    return value, tolerance, suffix in allowed.get(expected, ())


def _atoms(ds, local, var, begin, n, kind):
    base = Claim(var, 0, n, "unknown", local, begin, begin + len(local), 0, unit=unit_for(ds, var))
    if (FUTURE.search(local) or (ds == MORT and YEAR.search(local)) or
            re.search(r"\b(?:ranging|ranged|range) from\b", local, re.I) or
            re.search(r"\b(?:not|never|neither|no|without|unlikely)\b", local, re.I)):
        yield replace(base, decidable=False)
        return
    def numeric(token, start, stop, op="level", valid=True):
        value, tol, ok = _quantity(token, base.unit)
        return replace(base, value=value, tol=tol, op=op, start=start, stop=stop,
                       decidable=ok and valid, precision=2)
    indexed = False
    for pattern in [POINT_VALUE, VALUE_POINT]:
        for m in pattern.finditer(local):
            token, u, pos = m.groups() if pattern is POINT_VALUE else (m[3], m[1], m[2])
            k = int(pos)
            if 1 <= k <= n and u.lower() == kind:
                yield numeric(token, k-1, k)
            else:
                yield replace(base, decidable=False)
            indexed = True
    if indexed:
        return
    pair = PAIR.search(local)
    start, stop, precision, valid = _interval(local, n, kind)
    if pair:
        # The prompt's historical anchor mean is not a first-week measurement.
        if re.search(r"\b(?:mean|average|baseline)\b", local[:pair.start()], re.I):
            yield replace(base, decidable=False)
            return
        if ("%" in pair[1]) != ("%" in pair[2]):
            valid = False
        yield numeric(pair[1], start, start+1, valid=valid)
        yield numeric(pair[2], stop-1, stop, valid=valid)
        return
    m = LEVEL.search(local)
    if m:
        name = m[1].lower()
        if name.startswith(("initial", "start")):
            yield numeric(m[2], start, start+1, valid=valid)
        elif name.startswith(("end", "clos", "latest", "recent")):
            yield numeric(m[2], stop-1, stop, valid=valid)
        else:
            op = ("peak" if name.startswith(("peak", "high")) else
                  "trough" if name.startswith(("low", "trough")) else "mean")
            if op == "mean" and ((ds == POS and "6.26%" in m[2]) or
                                 (ds == MORT and "7.84%" in m[2])):
                valid = False
            yield numeric(m[2], start, stop, op, valid)
        return
    up, down = bool(UP.search(local)), bool(DOWN.search(local))
    if up != down and not (ds.startswith("weather_") and var == 4):
        monotone = bool(re.search(r"\b(?:every (?:hour|day|week)|monotonic\w*|continuously)\b", local, re.I))
        amount = re.search(r"\bby\s+(" + NUMBER + ")", local, re.I)
        if amount:
            delta, tol, ok = _quantity(amount[1], base.unit)
            # Percentage changes differ from percentage-point changes.
            valid = valid and ok and not re.search(r"%|percent|°?[cf]\b", amount[1], re.I)
            base = replace(base, value=delta if up else -delta, tol=tol)
        if ds.startswith("finance_") and var >= 6 and re.search(
                r"\b(?:appreciat\w*|depreciat\w*)\b", local, re.I):
            valid = False  # appreciations can refer to the base or the quote currency
        yield replace(base, start=start, stop=stop, precision=precision,
                      op="change", direction=1 if up else -1, decidable=valid, monotone=monotone)
    else:
        yield replace(base, start=start, stop=stop, precision=precision, decidable=False)


def _mentions(ds, sent, pattern):
    matches = list(pattern.finditer(sent))
    if ds == POS:
        # Bind "Influenza A ... positivity rate" to its subtype, and avoid
        # treating the aggregate noun in "positive specimens for A" separately.
        matches = [m for m in matches if m.lastindex != 4 or not any(
            k.lastindex in (2, 3) and (
                k.end() <= m.start() and not re.search(r"\b(?:overall|total|combined)\b",
                                                       sent[k.end():m.start()], re.I)
                or 0 <= k.start() - m.end() <= 12 and
                re.fullmatch(r"[\s,]*(?:for|of|in)?[\s,]*", sent[m.end():k.start()], re.I))
            for k in matches)]
        # A comparative object ("more than Influenza B") does not replace the subject.
        matches = [m for m in matches if m.lastindex not in (2, 3) or
                   not re.search(r"\b(?:than|compared to|relative to|compared with) $",
                                 sent[:m.start()], re.I)]
    return matches


def _segments(ds, text, pattern):
    left = 0
    for right in [*SENT.finditer(text), None]:
        stop = right.start() if right else len(text)
        sent = text[left:stop]
        matches = _mentions(ds, sent, pattern)
        # Attach a preceding predicate such as "a drop in humidity" even
        # when the sentence also described an earlier temperature change.
        starts = []
        for j, m in enumerate(matches):
            if not j:
                starts.append(0)
                continue
            before = sent[matches[j-1].end():m.start()]
            modifier = re.search(r"\b(?:drop|rise|increase|decrease|decline|reduction|change)"
                                 r" in (?:the )?(?:relative )?$", before, re.I)
            starts.append(matches[j-1].end()+modifier.start() if modifier else m.start())
        for j, mention in enumerate(matches):
            # Include modifiers before the first mention ("a drop in humidity").
            a = starts[j]
            b = starts[j+1] if j+1 < len(matches) else len(sent)
            end = BOUNDARY.search(sent, mention.end(), b)
            if end:
                b = end.start()
            while a < b and sent[a].isspace():
                a += 1
            while b > a and sent[b-1] in " ,:\t":
                b -= 1
            if a >= b:
                continue
            var = mention.lastindex - 1
            local = sent[a:b]
            if ds == POS and var in (1, 2):
                # Only explicit specimen counts use columns 1 and 2.
                if re.search(r"%|\b(?:percent|ratio|rate|positivity|proportion)\w*\b", local, re.I):
                    var += 3
                elif not re.search(r"\b(?:tested|counts?|number|cases|specimens)\b", local, re.I):
                    continue
            yield local, var, left+a
        if right:
            left = right.end()


def extract(ds, text, raw):
    """Parse English text against a historical L x C matrix in original units.

    Unknown or unmentioned variables do not get a slot. Unsupported temporal
    wording keeps a coarse candidate with unknown status. No labels required.
    """
    pattern, columns, kind = schema(ds)
    x = np.asarray(raw)
    if x.ndim != 2 or x.shape[1] != columns or len(x) < 2:
        raise ValueError(f"Expected [L,{columns}] for {ds}")
    claims = []
    for local, var, offset in _segments(ds, text, pattern):
        for c in _atoms(ds, local, var, offset, len(x), kind):
            claims.append(verify(ds, c, x))
    return claims
