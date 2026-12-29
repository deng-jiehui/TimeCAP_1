"""Count historical search opportunities without forecasting or opening any labels."""
import os
from collections import Counter
from pathlib import Path
import sys
import csv
from zipfile import ZipFile

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "event_only7"))

import numpy as np
from events import Archive
from inputs import QUESTIONS, ROOT, SOURCE, WINDOWS, PINS, read, sha


def prefix(path, name, n):
    """Read only the fit prefix of a non-object NPY in either storage order."""
    with ZipFile(path) as archive, archive.open(name + ".npy") as f:
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError(name)
        shape, columnwise, dtype = np.lib.format.read_array_header_1_0(f)
        assert 0 < n <= shape[0] and not dtype.hasobject
        k = int(np.prod(shape[1:]))
        if columnwise:
            columns = []
            for i in range(k):
                if i:
                    f.seek((shape[0] - n) * dtype.itemsize, 1)
                columns.append(np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype, count=n))
            return np.stack(columns, axis=-1)
        return np.frombuffer(f.read(n*k*dtype.itemsize), dtype=dtype, count=n*k).reshape(n, k)


def numeric_rows(task, first, n):
    """Diagnostic of raw field presence, not a claim about usability or timeliness."""
    src = ROOT / "timecap_paper_active7_d64_lr-1e4_bs16_k5_h64_b2_s2022-26/development" / (task+".npz")
    note = read(src.with_suffix(".json"))
    assert note["endpoint_labels"] is False and sha(src) == note["sha256"]
    np.testing.assert_array_equal(prefix(src, "ids", n), prefix(WINDOWS/"encoder"/src.name, "ids", n))
    with np.load(src, allow_pickle=False) as a:
        values = [prefix(src, "tool"+str(j), n)[first:] for j in range(len(a["names"]))]
    counts = np.stack([np.isfinite(v).any(axis=1) for v in values]).sum(axis=0)
    return int((counts >= 2).sum())


def alternatives(pool):
    # The second result must differ in all three fields used by events.find.
    # This is an upper bound on opportunities, not a hit rate for any policy.
    return any(x.uid != y.uid and x.token != y.token and x.text != y.text
               for i, x in enumerate(pool) for y in pool[:i])


def inspect(archive, slots, spec):
    task = spec["file"]
    root = SOURCE / "value"
    record = root / (task + ".json")
    assert sha(record) == read(root / "complete.json")["files"][task]
    info = read(record)
    assert sha(record.with_suffix(".npz")) == info["output"]
    with np.load(record.with_suffix(".npz"), allow_pickle=False) as z:
        trained = set(z["names"].tolist())
    assert trained == set(info["reader_sources"])
    keys = slots["fit/" + task]
    first = info["policy_start"]
    assert first == info["fit_reader"] + 1 and first + info["n"] == len(keys)
    cuts = [archive.views[key]["cut"] for key in keys]
    assert all(a < b for a, b in zip(cuts, cuts[1:])) and cuts[-1] == info["last"]
    available = two_docs = two_sources = matched = all_older_24h = 0
    single_stream = Counter()
    for key, cut in zip(keys[first:], cuts[first:]):
        pool = archive.open(spec["question"], key, cut)
        codes = {p.source for p in pool}
        assert all(p.ts < cut for p in pool)
        available += bool(pool)
        two_docs += alternatives(pool)
        two_sources += len(codes) >= 2
        matched += bool(codes & trained)
        all_older_24h += bool(pool) and min(p.age for p in pool) > 86400
        streams = {p.stream for p in pool}
        if len(streams) == 1:
            single_stream.update(streams)
    row = [task, len(keys), len(keys)-first, available, two_docs, two_sources, matched,
           all_older_24h, numeric_rows(task, first, len(keys))]
    return row, single_stream


def main():
    for path, pin in PINS.items():
        if path == QUESTIONS or SOURCE in path.parents:
            assert sha(path) == pin
    pages = SOURCE / "public/pages"
    for name, pin in read(pages / "index.json")["files"].items():
        assert sha(pages / name) == pin
    for name in ("vectors", "anchors"):
        path = SOURCE / "public" / (name + (".npy" if name == "vectors" else ".npz"))
        assert sha(path) == read(SOURCE / "public/vectors.json")[name]
    archive = Archive()
    slots = read(pages / "slots.json")
    records = [inspect(archive, slots, q) for q in read(QUESTIONS)]
    streams = sorted({s for _, counter in records for s in counter})
    rows = [row + [counter[s] for s in streams] for row, counter in records]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["task", "fit", "policy", "nonempty", "two_distinct", "two_issuers",
                     "old_reader_match", "all_older_24h", "regular_two_fields_present",
                     *["only_"+s for s in streams]])
    writer.writerows(rows)
    writer.writerow(["total", *np.sum([row[1:] for row in rows], axis=0)])


if __name__ == "__main__":
    main()
