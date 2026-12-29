"""Time and area audit. Parse full archived issuer bulletins, without changing the scoring inputs.

Study-neutral primitives from the pre-existing NWS reader are used here. No
other forecast dataset is opened. Late corrections are never available earlier.
"""

from argparse import ArgumentParser
from bisect import bisect_left
from collections import defaultdict, Counter
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from dataclasses import asdict
from zipfile import ZipFile
import re
from catalog import tidy
from common import read, sha, publish, digest, receipt
from collect_public import HAZARDS, OFFICES
from index_public import files, visible
from notices import Bank, DAY
from geoheader11 import header, build
from geoissue11 import Claim, Publication

# Aliases of the external district zones in origin7_zones, not learned routes.
# Scope is the reference county/forecast zone, not every part of a metro area.
COUNTY = {"NYZ072": "NYC061", "CAZ006": "CAC075", "TXZ213": "TXC201"}
REJECT_TEST = re.compile(r"(?im)\bTEST (MESSAGE|WARNING)\b|/T\.[A-Z]{3}\.")
WINDOW = 30 * DAY


def decode(suffix, member, raw):
    # Source metadata uses the exact original issue-time policy for all products.
    name, date = member.split("_")[:2]
    kind, office = name[:3], name[3:]
    published = datetime.strptime(date[:12], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    time = visible(published, raw)
    if time is None or REJECT_TEST.search(raw[:3000]):
        return ()
    lines = [tidy(v) for v in raw.splitlines() if v.strip()]
    if len(lines) < 5:
        return ()
    if kind in HAZARDS:
        title = "NWS " + OFFICES[office] + " regional office " + HAZARDS[kind] + " " + lines[3]
        uid = digest([time, "NWS", office + " " + kind, tidy(title)[:280], tidy(raw)[:2000]])[:24]
    else:
        assert kind in ("SVS", "FFS")
        uid = "followup_" + digest([member, raw])[:24]
    segments = []
    for i, fragment in enumerate(raw.split("$$")):
        if not fragment.strip():
            continue
        sid = uid + "_" + str(i)
        r = dict(uid=sid, seen=time, codes=fragment)
        g = dict(uid=sid, stamp=int(published.timestamp()), ugc=header(fragment))
        p = build(r, g)
        if p.claims or p.areas or p.conflict:
            segments.append(p)
    return (uid, suffix, segments)


def extract(root):
    tick = monotonic()
    raw = root / "public" / "alerts"
    revised = root / "timing" / "revisions"
    bank = Bank(root)
    wanted = {r.uid for r in bank.docs if r.issuer == "NWS"}
    segments = {}
    source = {}
    for tag, folder in [("primary", raw), ("audit", revised)]:
        metadata = read(folder / "index.json")["files"]
        source[tag] = sha(folder / "index.json")
        for z, h, _ in files(folder, metadata):
            with ZipFile(z) as arc:
                for item in arc.infolist():
                    body = arc.read(item).decode("ascii", "replace").replace("\r", "")
                    pack = decode(tag, item.filename, body)
                    if not pack:
                        continue
                    uid, _, units = pack
                    if tag == "primary":
                        doc = bank.index[uid]
                        if not doc.url.endswith("#" + item.filename) or doc.sha256 != h:
                            continue
                        assert doc.ts == units[0].visible if units else doc.uid == uid
                    value = [asdict(p) for p in units]
                    if uid in segments:
                        if segments[uid] != value:
                            raise RuntimeError("A deduplicated title has inconsistent metadata")
                    segments[uid] = value
    assert {uid for uid in segments if not uid.startswith("followup_")} == wanted
    count = dict(
        public=len(wanted),
        followup=len(segments) - len(wanted),
        fragments=sum(len(v) for v in segments.values()),
        claims=sum(len(t["claims"]) for v in segments.values() for t in v),
    )
    print(count)
    dest = root / "timing" / "metadata.json"
    publish(dest, segments)
    publish(
        root / "timing" / "source.json",
        dict(
            raw=source,
            archive=sha(root / "notices.jsonl"),
            digest=sha(dest),
            inventory=count,
            code=sha(__file__),
            **receipt(tick),
        ),
    )


def revive(v):
    return Publication(
        v["uid"],
        v["visible"],
        v["expires"],
        tuple(v["areas"]),
        tuple(Claim(**c) for c in v["claims"]),
        v["cycle"],
        v["conflict"],
    )


def current(rows, cut, end, areas=None):
    """Resolve each event and geography at its last *strictly* available report within the log.

    The window contains all possible original searches. A cancellation, expired
    latest item or an ambiguous latest revision may not revive an earlier item.
    """
    relevant = set(areas) if areas is not None else None
    seen = defaultdict(list)
    blocked = defaultdict(int)
    for rec in rows:
        assert cut - WINDOW <= rec.visible < cut
        for c in rec.claims:
            if not rec.areas:
                blocked[c.event] = max(blocked[c.event], rec.visible)
            for zone in rec.areas:
                if relevant is None or zone in relevant:
                    seen[c.event, zone].append((rec, c))
    allowed = defaultdict(set)
    causes = defaultdict(set)
    for (event, zone), versions in seen.items():
        at = max(x.visible for x, _ in versions)
        final = [(x, c) for x, c in versions if x.visible == at]
        bad = (
            len({x.cycle for x, _ in versions}) > 1
            or blocked[event] >= at
            or len({c for _, c in final}) != 1
            or any(x.conflict or not x.expires for x, _ in final)
        )
        for row, c in versions:
            if row.visible < at:
                status = "superseded"
            elif bad:
                status = "ambiguous"
            elif not c.active:
                status = "withdrawn"
            elif row.expires <= cut:
                status = "expired"
            elif not overlaps(c, cut, end):
                status = "outside"
            else:
                status = "eligible"
                allowed[row.uid].add((c.event, zone, c.start, c.end))
            causes[row.uid].add(status)
    return allowed, causes


def overlaps(c, cut, end):
    return c.active and (c.end is None or cut < c.end) and (c.start is None or c.start < end)


class Dated:
    def __init__(self, root):
        note = root / "timing" / "metadata.json"
        log = read(note.with_name("source.json"))
        assert sha(note) == log["digest"] and sha(root / "notices.jsonl") == log["archive"]
        self.docs = {uid: [revive(q) for q in value] for uid, value in read(note).items()}
        self.releases = sorted((x for parts in self.docs.values() for x in parts), key=lambda v: v.visible)
        self.times = [x.visible for x in self.releases]
        self.keys = {p.uid: k for k, parts in self.docs.items() for p in parts}

    def at(self, cut, end, areas):
        rows = self.releases[bisect_left(self.times, cut - WINDOW) : bisect_left(self.times, cut)]
        ok, why = current(rows, cut, end)
        all_good = {self.keys[s] for s in ok}
        target = {self.keys[s] for s, val in ok.items() if any(x[1] in areas for x in val)}
        return Condition(self, cut, end, ok, why, all_good, target, areas)


class Condition:
    def __init__(self, log, cut, end, ok, why, all_good, target, areas):
        self.log, self.cut, self.end = log, cut, end
        self.live = all_good
        self.local = target
        self.ok, self.why = ok, why
        self.areas = set(areas)

    def describe(self, uid):
        if uid not in self.log.docs:
            return "release_only", None, None
        parts = self.log.docs[uid]
        assert all(q.visible < self.cut for q in parts)
        active = [c for p in parts for c in p.claims if c.active]
        ended = bool(active and all(c.end and c.end <= self.cut for c in active))
        last = max(c.end for c in active) if ended else None
        if uid in self.local:
            reason = "local"
        elif uid in self.live:
            reason = "other_area"
        elif ended:
            reason = "ended"
        elif not active:
            reason = "no_active_code" if any(p.claims for p in parts) else "uncoded"
        else:
            choices = Counter(v for p in parts for v in self.why.get(p.uid, ()))
            reason = choices.most_common(1)[0][0] if choices else "unverified"
        return reason, any(overlaps(c, self.cut, self.end) for c in active), last


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    extract(**vars(p.parse_args()))
