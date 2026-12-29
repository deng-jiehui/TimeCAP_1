"""Build time-stamped eligibility facts. Only this adapter knows the geography of a raw data feed."""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
from collections import Counter
from common import read, publish, receipt, sha
from cohort import TASKS, qualified
from notices import Bank, DAY
from notice_period import Dated, COUNTY
from registry import prepare
from origin7_zones import PILS


# Forecast geography comes from the original zone forecast metadata. Other
# tools have no authority to certify region-bound records without a zone.
def facts(t):
    zone = PILS.get(t, ("", ""))[1]
    return tuple(filter(None, (zone, COUNTY.get(zone))))


def compile_times(root, docket, stream, task, stage):
    d, ref = prepare(task, stage, root)
    start = 3 * d.m // 5
    times = sorted(set(int(c) for c in d.cutoff[start : d.m]) | set(int(c) for c in d.cutoff[ref.query]))
    record = {}
    target = set(facts(task))
    for cut in times:
        assert cut > 0
        allowed = {}
        if target:
            # The registered local warnings contract is [forecast issue, issue + 24h).
            available = docket.at(cut, cut + DAY, target)
            for part, valid in sorted(available.ok.items()):
                key = docket.keys[part]
                # A follow-up can invalidate a title, never supply another document.
                if key not in stream.index:
                    continue
                stream.require(key, cut)
                for event, area, left, right in sorted(valid, key=lambda z: z[:2]):
                    if area in target:
                        assert left is None or left < cut + DAY
                        assert right is None or right > cut
                        allowed.setdefault(key, []).append([event, area, left, right])
        record[str(cut)] = allowed
    return dict(
        areas=sorted(target),
        slots=record,
        n=len(ref.query),
        support=len(times),
        facts=sum(map(len, record.values())),
    )


def compile_all(root):
    folder = root / "current" / "attributes"
    assert not (root / "paper" / "results").exists()
    assert not (root / "current" / "protocol.json").exists()
    folder.mkdir(exist_ok=True)
    assert not (folder / "done.json").exists()
    tick = monotonic()
    live = Dated(root)
    stream = Bank(root)
    counts = Counter()
    origins = read(root / "timing" / "source.json")
    assert sha(root / "timing" / "metadata.json") == origins["digest"]
    releases = set(stream.index) - set(live.docs)
    indexed = sorted(set(stream.index) - releases)
    # No authority from the two extra audit feeds is treated as an input feature.
    assert len(indexed) == origins["inventory"]["public"]
    stamps = {}
    if not (folder / "interval_keys.json").exists():
        publish(folder / "interval_keys.json", indexed)
    assert indexed == read(folder / "interval_keys.json")
    stamps["interval_keys.json"] = sha(folder / "interval_keys.json")
    for stage, tasks in (("cal", qualified(root)), ("paper", TASKS)):
        for t in tasks:
            dst = folder / (stage + "_" + t + ".json")
            if not dst.exists():
                dat = compile_times(root, live, stream, t, stage)
                publish(dst, dat)
            else:
                dat = read(dst)
                assert dat == compile_times(root, live, stream, t, stage)
            stamps[dst.name] = sha(dst)
            counts[stage] += dat["n"]
            print(stage, t, dat["n"], dat["support"], dat["facts"], flush=True)
    assert dict(counts) == {"cal": 319, "paper": 1782}
    publish(
        folder / "done.json",
        dict(
            files=stamps,
            ref=sha(root / "timing" / "source.json"),
            scope="Strict visibility, status, expiry, issue-area metadata only. No labels.",
            interval=len(indexed),
            releases=len(releases),
            implementation=sha(__file__),
            **receipt(tick),
        ),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    compile_all(**vars(parser.parse_args()))
