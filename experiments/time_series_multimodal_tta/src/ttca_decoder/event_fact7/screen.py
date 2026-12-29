"""Inherit the identical prediction baseline and publish its seven pre-experiment skill tests."""
from inventory import *
import csv
from stream_config import previous
from requests9 import requests,request_file

SKILL=FACTS/"screen/complete.json"
SOURCE=OUT/"base/calibration.csv"
SCOPE=("weather_ny","weather_hs")


def skills():
    base=read(SOURCE.parent/"complete.json")
    assert base["metrics"]==sha(SOURCE)
    assert tuple(qualified())==SCOPE
    with SOURCE.open() as f:rows=list(csv.DictReader(f))
    assert [r["task"] for r in rows]==list(TASKS)
    query={}
    for entry in rows:
        t=entry["task"]
        assert int(entry["n"])==len(points(t,"cal"))
        assert int(entry["permutations"])==10000
        assert (t in SCOPE)==(entry["role"]=="informative")
        assert len(view(t)["ids"])==parts(t)[1].stop
        query[t]={}
        for phase in STAGES:
            rows_now=requests(t,phase)
            assert list(rows_now)==points(t,phase)
            assert all(r["id"]==view(t)["ids"][i] for i,r in rows_now.items())
            query[t][phase]=sha(request_file(t,phase))
    return rows,query


def validate():
    h=read(SKILL)
    assert h["archive"]==sha(MANUAL) and h["screen"]==sha(SOURCE)
    assert h["code"]==sha(Path(__file__)) and h["versions"]==sealed_versions()
    assert h["early_requests"]==skills()[1] and h["preserved"]==previous()
    assert h["metrics"]==sha(SKILL.parent/"baseline.csv")
    return h


def register():
    if SKILL.exists():return validate()
    assert not MANIFEST.exists()
    rows,query=skills()
    for r in rows:print(r["task"],r["kappa"],r["balanced_accuracy"],r["permutation_p"],r["role"])
    counts={stage:sum(len(points(t,stage)) for t in TASKS) for stage in STAGES}
    assert counts==SIZES
    publish(SKILL,dict(archive=sha(MANUAL),versions=sealed_versions(),code=sha(Path(__file__)),
           preserved=previous(),metrics=table(SKILL.parent/"baseline.csv",rows),screen=sha(SOURCE),
           early_requests=query,phases=counts,training_seeds=SEEDS,seed=SEED,utc=utc(),
           select=SCOPE,calibration_only=True,held_labels=False,old_assessment_labels=False))
    return validate()


if __name__=="__main__":print(register()["phases"])
