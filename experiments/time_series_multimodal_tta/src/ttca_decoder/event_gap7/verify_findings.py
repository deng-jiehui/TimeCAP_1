"""Independent standard-library check of the report using only archived audit tables."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import json
from math import isclose
from statistics import mean
from ast import literal_eval

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / "runs_timecap_ttca/timecap_event_gap7_qwen35_9b_h64_b2_s2022-26"
ROOT = RUN / "diagnosis"


def check_report():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    for folder in (ROOT, RUN/"checks"):
        meta = json.loads((folder/"complete.json").read_text())
        for name, digest in meta["files"].items():
            assert sha256((folder/name).read_bytes()).hexdigest() == digest
    def data(name):
        with (ROOT/(name+".csv")).open(encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))
    def indexed(name):
        rows = data(name)
        index = {(x["id"],x["seed"]):x for x in rows}
        assert len(rows) == len(index)
        return index
    first, supply, follow, decisions = map(indexed, ("first","supply","follow","decisions"))
    assert set(first) == set(decisions) == set(supply) and len(first) == 768
    assert len(follow) == 406 and len({r["id"] for r in follow.values()}) == 167
    assert len({r["second"] for r in follow.values()}) == 65
    assert sum(int(r["words"]) for r in follow.values())==22980
    assert all(r["available_feeds"]=="2" for r in data("origins"))
    assert sum(r["other_incident"]!="0" for r in supply.values()) == 9
    moved = {k for k,r in decisions.items() if r["changed_second"]=="1"}
    assert moved == {k for k,r in follow.items() if r["accepted"]=="1"}
    assert len(moved)==8 and len({k[0] for k in moved})==3
    for k in moved:
        assert all(follow[k][field]=="1" for field in ("additional_id","second_in_equal","second_is_mask","second_is_auto"))
        assert supply[k]["action_options"] == "1"
    assert sum(float(decisions[k]["second_gain"])>0 for k in moved)==1
    assert sum(float(decisions[k]["second_gain"])<0 for k in moved)==7
    assert sum(int(r["repeated_title"]) for r in follow.values()) == 190
    assert sum(r["scoped_equal_class_diff"]!="0" for r in decisions.values()) == 0
    assert sum(r["scoped_equal_p_diff"]!="0" for r in decisions.values()) == 6
    for count, expected in enumerate(((203,44,8),(187,158,0),(16,13,0)),1):
        idx = [k for k in follow if int(supply[k]["action_options"])==count]
        row = (len(idx),sum(follow[k]["second_is_auto"]=="0" for k in idx),sum(k in moved for k in idx))
        assert row == expected
        print("choices, follow-ups, differ from automatic, changed probability:",count,*row)
    by_id = {r["id"]:r for r in data("regular")}
    for name in sorted({k[0] for k in moved}):
        idx = sorted(k for k in moved if k[0] == name)
        posts = [round(100*mean(literal_eval(decisions[k][field])[-1] for k in idx),3)
                 for field in ("raw","adjusted","first","active")]
        values = [literal_eval(by_id[name][f]) for f in ("feed_1","feed_2")]
        assert all(len(v)==48 for v in values)
        print(name,"frozen probabilities (%)", posts, "peak P06 (%)", [round(v[16]*100,2) for v in values])
    drift = data("margin_changes")
    assert len(drift)==42 and Counter(int(r["gain"]) for r in drift)=={-1:31,1:10,0:1}
    assert sum(int(r["same_top"]) for r in drift)==40
    assert sum(float(r["current"])>float(r["history"]) for r in drift)==40
    for r in drift:
        assert isclose(float(r["current"])+float(r["history"]),
                       float(r["new_margin"])-float(r["old_margin"]),abs_tol=1e-14)
    assert sum(int(r["train"]) for r in data("partitions"))==5339
    print("Verified. No model calls or scoring.")


if __name__=="__main__":
    check_report()
