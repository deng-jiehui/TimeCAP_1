"""Outcome-free mechanism checks and immutable prospective measurement plan."""
from argparse import ArgumentParser
import os
from collections import Counter
import numpy as np
from free_config import ROOT,HERE,TASKS,OUT,PREFLIGHT,INDEX,LOCK,SEEDS,SEED,HOURS,BUDGET,read,sha,publish,utc
from opening import checked_first,OPEN,parse
from archive_search import ARMS,PRIMARY,PAIRS,Catalog,passage,PASSAGE,routes
from make_index import verify as verify_pool,PERIODIC
from admission import DECAY,GRID,strength,step,revise
from vector_full import DONE,verify as vectors
from inputs import REVISION,LIMIT

SEAL="160ca04fc2af9dc9f48ad25b7fc991f88eb2b497279885f11b0aa9e57cea054f"
PRIOR=ROOT/"timecap_event_delta7_qwen35_9b_h64_b2_tok48_s2022-26"
BLOCKS=(8,4,16)
REPS=20000
CODE=("archive_search.py","admission.py","check_free.py","execute_free.py","free_config.py","baseline.py",
      "opening.py","study.py","vector_full.py","run.sh","forecast_free.py","evaluate_free.py")


def untouched():
    path=PRIOR/"paper/frozen.json"
    assert sha(path)==SEAL
    f=read(path)
    assert f["n"]==1782 and len(set(f["methods"]))==79 and not f["target_labels_loaded"]
    assert f["lock"]==sha(PRIOR/"lock.json") and len(f["files"])==7
    for name,sig in f["files"].items():
        ref=path.parent/name
        assert sha(ref)==sig and sha(ref.with_suffix(".npz"))==read(ref)["data"]
    return SEAL


def exercise():
    # Arbitrary new words beyond any prompt catalogue, with the only hit after the first body window.
    x="ordinary "*(PASSAGE+80)
    docs=[dict(title="A",body=x+" unlistedword",content="a",ts=99,stream="news"),
          dict(title="B",body=x+" otherterm",content="b",ts=99,stream="discussion"),
          dict(title="C",body="unlistedword "*40,content="c",ts=101,stream="news")]
    for d in docs:
        d["periodic"]=d["stream"] in PERIODIC
    cat=Catalog(docs,{"u":dict(cutoff=100,eligible=[0,1])},{"s":np.array([.4,.4,1.])})
    assert cat.search("s","u","unlistedword")==0 and cat.search("s","u","otherterm")==1
    assert cat.search("s","u","otherterm",events=True)==0
    assert cat.search("s","u","unlistedword",0)==1 and cat.search("s","u","")==-1
    text,pos,total=passage(docs[0]["body"],"unlistedword")
    assert "unlistedword" in text and pos>0 and total>PASSAGE
    assert parse("Query: unlistedword")==("search","unlistedword") and parse("STOP",True)==("stop","")
    assert parse("https://invalid.example/")[0]=="invalid" and parse("")[0]=="invalid"
    regular=np.array([[[.63,.37]],[[.69,.31]],[[.58,.42]]])
    apply=lambda d:revise(regular,np.zeros_like(regular),np.ones_like(regular),d[None],1.)
    neutral=strength(np.array([1,1,7,0]),2,4.,False)
    old=strength(np.array([1,7,1,0]),2,1.,True)
    plus=strength(np.array([1,7,1,0]),2,4.,False)
    oppose=strength(np.array([7,1,1,0]),2,4.,False)
    assert neutral[0]=="no_evidence" and old[0]=="past_only"
    for pair in ([None,None],[neutral,None],[old,neutral],[plus,oppose]):
        np.testing.assert_array_equal(apply(step(2,pair)[0])[0],regular)
    d,reasons=step(2,[plus,plus])
    np.testing.assert_array_equal(d,step(2,[plus,neutral])[0])
    assert reasons[1]=="weaker_repeat" and np.all(apply(d)[0][:,:,1]>regular[:,:,1])
    assert strength(np.array([1,1,5,0]),3,4.,False)[1]==2
    return ["arbitrary_query","beyond_prefix","cutoff","strict_periodic_exclusion","distinct_hits",
            "stop","invalid","unchanged_abstention","past_only","contradiction","duplicate","bound"]


def plan():
    assert checked_first()
    return dict(code={f:sha(HERE/f) for f in CODE},preflight=sha(PREFLIGHT),open=sha(OPEN),index=sha(INDEX),
        anchors=sha(DONE),prior_unchanged=untouched(),checks=exercise(),tasks=list(TASKS),seed=SEED,
        train_seeds=list(SEEDS),revision=REVISION,temperature=0,top_p=1,max_new_tokens=LIMIT,
        support=1135,cal=375,review=382,gaps=14,endpoint_access=False,prior_use="training support only",
        hours=HOURS,documents=BUDGET,passage_words=PASSAGE,periodic=list(PERIODIC),decay_hours=DECAY,
        ranking="original semantic anchor + .20 BM25 over complete text - .04 log1p(age_days)",
        automatic="question and history, same ranking, full two and separately equal realized cost",
        blind="hide body only from second query generator; downstream reader sees both bodies",
        headlines="same full-agent route; hide all article bodies only from downstream reader",
        event_first="fresh first free query on non-periodic pool, matched to event_auto",
        no_periodic="drop periodic evidence from the two selected reports without requery",
        arms=list(ARMS),primary=[list(p) for p in PRIMARY],pairs=[list(p) for p in PAIRS],
        main="Fixed inherited unit margin bound, all 7 tasks, paired by ID, equal task average.",
        secondary="One common scale (incl. exact no-op), selected only on informative calibration tasks. "
                  "Maximize mean of Macro-F1 and AUROC averaged across auto and agent, tie smaller scale.",
        grid=list(GRID),blocks=list(BLOCKS),reps=REPS,
        inference="Two-sided paired circular calendar blocks, main b=8. Exact McNemar on majority decisions. "
                  "Bonferroni intervals across three primary contrasts. No endpoint labels.")


def verify_lock():
    assert read(LOCK)==plan()


def freeze():
    verify_pool()
    vectors()
    cfg=plan()
    publish(LOCK,cfg)
    verify_lock()
    print(utc(),"locked",sha(LOCK),cfg["checks"],flush=True)


if __name__=="__main__":
    args=ArgumentParser()
    args.add_argument("stage",choices=("test","lock","check"))
    cmd=args.parse_args().stage
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    if cmd=="test":
        print(utc(),exercise(),untouched(),checked_first())
    elif cmd=="lock":
        freeze()
    else:
        verify_lock()
