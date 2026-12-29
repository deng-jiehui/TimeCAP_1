"""Immutable TimeCAP inputs. Predictions never receive labels, file names or task IDs."""

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "runs_timecap_ttca"
WINDOWS = ROOT / "timecap_origin7_zfp_emb06_d64_lr-1e4_bs16_s2022-26/validation_881"
SOURCE = ROOT / "timecap_event_search7_qwen35_9b_h64_b2_tok48_s2022-26"
QUESTIONS = HERE.parent / "search7/questions.json"
OUT = ROOT / "timecap_event_only7_qwen35_9b_direct_b2_tok48_s2026"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
MODEL = Path("/disk/dengjiehui/.cache/timecap-research/Qwen3.5-9B") / REVISION
SEED = 2026
LIMIT = 48
WORDS = 148
MAX_HOURS = 336
# Column names and units from the released windows. No policy or weights per task.
SCHEMAS = {
    (24, 5): (
        "hour",
        ("humidity %", "pressure hPa", "temperature K", "wind m/s", "wind direction degrees"),
    ),
    (20, 9): (
        "market day",
        (
            "S&P 500",
            "VIX",
            "Nikkei 225",
            "FTSE 100",
            "gold futures",
            "crude oil futures",
            "EUR/USD",
            "USD/JPY",
            "USD/CNY",
        ),
    ),
    (20, 4): ("week", ("influenza deaths", "pneumonia deaths", "all deaths", "combined mortality %")),
    (20, 6): (
        "week",
        ("tested", "type A positives", "type B positives", "positive %", "type A %", "type B %"),
    ),
}
# Only immutable input artifacts are reused. No prior decisions, scores or model fits.
PINS = {
    QUESTIONS: "74a63ef0309e14b7aead17e5dc24a4b7736664e7aba644ea046b1a3523b11fd3",
    WINDOWS / "preflight.json": "049ebd04a50b30b8dbea9ff36f379bec5978a062e65b16fb920ba24381aa3e65",
    SOURCE / "public/pages/index.json": "f444d03f3a08f999405db70c4ab29d8b3379280db537605a630f0938bf0e4e19",
    SOURCE / "public/vectors.json": "9448342f5a2675005750baec8a641fe8b7af9ba5b0f74a7d375f7ca310468042",
    SOURCE / "subjects/complete.json": "058837738660d361050b49a45fc2501bc616a3e40347561b8326fe16e71f4590",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def publish(path, value):
    """Create atomically, allow only an exact replay after interruption."""
    raw = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(f.name, path)
    except FileExistsError:
        if path.read_text(encoding="utf8") != raw:
            raise RuntimeError(f"Refusing to change frozen file {path}")
    finally:
        os.unlink(f.name)
    return sha(path)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean(value):
    return " ".join(value.replace("<", "＜").replace(">", "＞").split())


@dataclass(frozen=True)
class History:
    question: str
    labels: tuple
    sequence: str
    summary: str


@dataclass(frozen=True)
class Row:
    uid: str
    date: str
    key: str
    cutoff: int
    info: History


def series(x):
    step, columns = SCHEMAS[x.shape]
    assert np.isfinite(x).all()
    # Every original step is supplied, with no hand-designed indicators.
    lines = [f"Observed history, oldest to newest, one value per {step}."]
    for name, values in zip(columns, x.T, strict=True):
        lines.append(name + " = " + " ".join(format(float(v), ".7g") for v in values))
    return "\n".join(lines)


def bounds(m, n, stage):
    if stage == "cal":
        return 3 * m // 5, 4 * m // 5
    if stage == "history":
        return m, n
    raise ValueError(stage)


def check_sources():
    for path, expected in PINS.items():
        if sha(path) != expected:
            raise RuntimeError(f"Modified source {path}")
    meta = read(WINDOWS / "preflight.json")["tasks"]
    for spec in read(QUESTIONS):
        t = spec["file"]
        assert sha(WINDOWS / "encoder" / f"{t}.npz") == meta[t]["sha256"]
    folder = SOURCE / "public/pages"
    for name, expected in read(folder / "index.json")["files"].items():
        assert sha(folder / name) == expected
    m = read(SOURCE / "public/vectors.json")
    assert m["model"] == "Qwen3-Embedding-0.6B" and m["pages"] == PINS[folder / "index.json"]
    for name in ("vectors.npy", "anchors.npz"):
        assert sha(folder.parent / name) == m[name.split(".")[0]]


def windows(stage):
    """Use only the 60/20/20 calibration slice or the old validation prefix."""
    slots = read(SOURCE / "public/pages/slots.json")
    views = read(SOURCE / "public/pages/views.json")
    meta = read(WINDOWS / "preflight.json")["tasks"]
    groups = {}
    for spec in read(QUESTIONS):
        t = spec["file"]
        node = meta[t]
        with np.load(WINDOWS / "encoder" / f"{t}.npz", allow_pickle=False) as z:
            ids, dates = z["ids"], z["dates"]
            m, n = len(z["tr"]), len(ids)
            assert np.array_equal(z["tr"], np.arange(m))
            assert m == node["n_train"] and n - m == node["n_validation"]
            assert dates[m] == node["first"] and dates[-1] < node["excluded_from"]
            a, b = bounds(m, n, stage)
            ids, dates, x, summaries = ids[a:b], dates[a:b], z["x"][a:b], z["texts"][a:b]
        keys = slots[stage + "/" + t]
        cuts = [views[k]["cut"] for k in keys]
        end = dates.astype("datetime64[D]").astype(np.int64) * 86400
        assert (np.diff(end) > 0).all() and (np.diff(cuts) >= 0).all()
        assert (end >= cuts).all() and (end - cuts <= 7 * 86400).all()
        fields = zip(ids, dates, x, summaries, keys, cuts, strict=True)
        groups[t] = [
            Row(
                str(uid),
                str(day),
                key,
                cut,
                History(spec["question"], tuple(spec["classes"]), series(seq), clean(text)),
            )
            for uid, day, seq, text, key, cut in fields
        ]
    ids = [r.uid for g in groups.values() for r in g]
    assert len(groups) == 7 and len(ids) == len(set(ids)) == {"cal": 1067, "history": 881}[stage]
    return groups
