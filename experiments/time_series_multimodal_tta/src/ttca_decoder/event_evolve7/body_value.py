"""Explain the full-vs-title changes from signed logs only. Never score or select an arm here."""
from search_attribution import OUT,FROZEN,FINAL,TASKS,SEEDS,sha,read,publish,table,Path,utc,checks
from collections import defaultdict
from argparse import ArgumentParser
import csv

FILES=OUT/"text_audit"
CLOSED=FILES/"complete.json"


def loaded(name):
    with (OUT/(name+".csv")).open()as handle:return list(csv.DictReader(handle))


def manifest_():
    note=read(FROZEN)
    assert note["signed"]==sha(FINAL)
    for name,v in note["files"].items():assert sha(OUT/(name+".csv"))==v
    return dict(source=sha(FROZEN),score=sha(FINAL),code=sha(Path(__file__)),
        analysis="Descriptive, from the scored record. Heading keeps published time, applicability if provided, "
                 "source, location, kind and title. Whole article withdrawal is distinct from removing the body.")


def movements():
    index=defaultdict(list)
    for a in loaded("leads"):
        index[a["phase"],a["id"]].append(a)
    cohort=[]
    for o in loaded("votes"):
        if o["reference"]!="impact_title":continue
        group=index[o["phase"],o["id"]]
        assert sorted(int(r["seed"])for r in group)==sorted(SEEDS)
        assert all(r["task"]==o["task"]for r in group)
        flips=[r for r in group if int(r["title_class_changed"])]
        support=sum(r["both"]=="True"for r in flips)
        assert not int(o["changed"])or flips
        assert not (int(o["fixed"]) + int(o["harmed"]))>int(o["changed"])
        if not flips:mode="unchanged"
        elif support==0:mode="none"
        elif support==len(flips):mode="all"
        else:mode="some"
        cohort.append(dict(phase=o["phase"],id=o["id"],task=o["task"],date=o["date"],class_changes=len(flips),
           supported_changes=support,stratum=mode,changed=int(o["changed"]),beneficial=int(o["fixed"]),
           harmful=int(o["harmed"]),both_wrong=int(o["changed"])-int(o["fixed"])-int(o["harmed"]),
           same_vote=int(not int(o["changed"])),sources=" / ".join(sorted({r["source"]for r in flips}))))
    assert {k:sum(r["phase"]==k for r in cohort) for k in ("practice","later")}==read(FINAL)["counts"]
    assert len({(r["phase"],r["id"])for r in cohort})==len(cohort)
    return cohort


def describe(rows):
    result=[]
    for phase in ("practice","later"):
        group=[r for r in rows if r["phase"]==phase]
        for column,bins in (("task",("all_tasks",*TASKS)),("stratum",("none","some","all","unchanged"))):
            for item in bins:
                cells=[r for r in group if item=="all_tasks" or r[column]==item]
                summary={k:sum(r[k]for r in cells)for k in ("class_changes","supported_changes",
                    "changed","beneficial","harmful","both_wrong","same_vote")}
                assert summary["same_vote"]+summary["changed"]==len(cells)
                result.append(dict(phase=phase,group=column,category=item,n=len(cells),**summary))
        with (FINAL.parent/phase/"paired.csv").open()as src:
            signed=next(v for v in csv.DictReader(src)if v["task"]=="equal7"and v["block"]=="8"
                        and v["left"]=="impact" and v["right"]=="impact_title")
        assert sum(a["beneficial"]for a in group)==int(signed["fixes"])
        assert sum(a["harmful"]for a in group)==int(signed["harms"])
    return result


def outcome_sources():
    out=[]
    for arm in ("auto","historical","cold"):
        for phase in ("practice","later"):
            with (FINAL.parent/phase/"paired.csv").open()as src:
                pairs={r["task"]:r for r in csv.DictReader(src)if r["block"]=="8" and r["left"]=="impact"
                       and r["right"]==arm}
            contribution=0.
            for t in TASKS:
                z=pairs[t]
                part=float(z["f1"])/len(TASKS)
                contribution+=part
                out.append(dict(phase=phase,reference=arm,task=t,change=float(z["f1"]),
                    contribution=part,fixes=z["fixes"],harms=z["harms"],p=z["mcnemar_p"]))
            assert abs(contribution-float(pairs["equal7"]["f1"]))<1.e-12
    return out


def run(verify=False):
    checks()
    provenance=manifest_()
    if verify:assert CLOSED.exists()
    if not CLOSED.exists():
        FILES.mkdir(exist_ok=True)
        group=movements()
        files={name:table(FILES/(name+".csv"),rows)for name,rows in [
              ("origins",group),("summary",describe(group)),("contributions",outcome_sources())]}
        publish(CLOSED,dict(spec=provenance,files=files,utc=utc(),
             labels_loaded=False,rule="Within each origin classify changed seed predictions by whether "
               "all, some, or none separately obtained direct answer and exact citation. Include unchanged votes. "
               "No new hypothesis tests and no conditioning of the main score on this subgroup."))
    z=read(CLOSED)
    assert z["spec"]==provenance
    for name,h in z["files"].items():assert sha(FILES/(name+".csv"))==h
    return z["utc"]


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--verify",action="store_true")
    print(run(p.parse_args().verify))
