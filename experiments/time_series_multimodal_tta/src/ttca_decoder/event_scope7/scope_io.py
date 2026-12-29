"""Read only signed material from the original training prefix. No endpoint runner."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "event_gate7"))
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
from gate_io import (TASKS, SEEDS, SEED, HISTORY, PRIOR, SPEC, OUT as EARLIER, FREEZE as PAST,
                     SCORE as PAST_SCORE, csvrows, sha, utc, read, publish, table,
                     prediction as earlier_prediction, verify_score, vote, pinned, digest)

OUT = EARLIER.parent / "timecap_event_scope7_qwen35_9b_h64_b2_s2022-26"
DOCS = HISTORY / "index/docs.json"
AUDIT = OUT / "diagnosis/complete.json"
PRE = OUT / "preflight.json"
LOCK = OUT / "protocol.json"
MATERIAL = OUT / "materials/frozen.json"
FREEZE = OUT / "predictions/frozen.json"
SCORE = OUT / "assessment/complete.json"


def docs():
    ref = read(HISTORY / "index/complete.json")
    assert sha(DOCS) == ref["files"][DOCS.name]
    return read(DOCS)


def verify_files(mark):
    note = read(mark)
    for name, value in note["files"].items():
        assert sha(mark.parent / name) == value, name
    return note


def parents():
    pinned()
    old = read(EARLIER / "protocol.json")
    for name, value in old["code"].items():
        assert sha(HERE.parent / "event_gate7" / name) == value
    assert read(PAST)["lock"] == sha(EARLIER / "protocol.json")
    assert verify_score()["matched"] == 643
    assert sha(PAST_SCORE) == read(EARLIER / "review/complete.json")["inputs"]["score"]
    assert sha(DOCS) == read(EARLIER / "review/complete.json")["inputs"]["index"]
    return {"docs": sha(DOCS), "previous": sha(PAST), "score": sha(PAST_SCORE),
            "parent": sha(PRIOR / "lock.json")}
