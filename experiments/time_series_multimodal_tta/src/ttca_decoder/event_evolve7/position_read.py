"""Read the same-time article chosen after a permutation, without reissuing completed prompts."""
from choice_position import *
import fresh_queries as fq
import stable_reader as sr
import choice_report as opening
import csv

RESP=ROT/"reading"
REGULATIONS=RESP/"plan.json"
PROPOSALS=RESP/"rotated.json"
WORK=RESP/"reading.json"
ORIENTATIONS=("original","rotated","both")
CHOOSERS=(COLD_CHOICE,TRAINED_CHOICE)


def exclusive_(job):
    RESP.mkdir(exist_ok=True,parents=True)
    fp=(RESP/(job+".lock")).open("a+")
    flock(fp,LOCK_EX|LOCK_NB)
    return fp


@lru_cache(maxsize=2)
def design_(create=False):
    report_shift(True)
    opening.report(True)
    terms=dict(program=sha(Path(__file__)),reference=sha(COMPLETED),prior=sha(opening.CLOSED),
       current=sha(opening.BOUND),study=sha(fq.ACCESS_LOG),base=sha(MARK),reader=sha(HERE/"stable_reader.py"),
       chooser=sha(HERE/"choice_reader.py"),assigned=sha(QUERIES),model=REVISION,seed=SEED,seeds=list(SEEDS),
       temperature=0,top_p=1,limit=LIMIT,methods=list(CHOOSERS),presentation=list(ORIENTATIONS),
       diagnostic="Second training block. The order sensitivity and initial readouts are known. Compare the "
        "outcomes of identical queries and available reports under two presentation orders. Swap only the "
        "returned heading selected by the existing trained or untrained opener. The deterministic agreement "
        "control takes the same decision when both agree (including skip) and otherwise defaults to the original "
        "retrieval rank one. It needs two metadata calls but still reads at most one report. No replacement "
        "when the initial query was missing. Applies to all four authors. Not invariant to arbitrary permutations.",
       scope=registered()["use_labels"],metrics="All training origins. Report supported answers, paired time "
        "differences, changed probabilities and classes, and return on previously authorized training series only. "
        "Uncorrected 8/4/16 blocks, 20000 draws. No model or threshold selection. No benchmark labels.")
    if not REGULATIONS.exists():
        assert create and not PROPOSALS.exists()
        publish(REGULATIONS,dict(spec=terms,utc=utc()))
    assert read(REGULATIONS)["spec"]==terms
    return terms


def paired_menu():
    prev=top_rows(B)
    before={(r["id"],r["route"],r["chooser_seed"]):r for s in (B,DYNAMIC)for r in prepare_(s)["rows"]}
    counts=Counter()
    results=[]
    with expanded():
        for b in VARIANTS:
            for a in run_shift(b):
                origin=prev[a["id"],a["route"]]
                old=before[a["id"],a["route"],b]
                other=replace_row(origin,a,b)
                assert other["query"]==old["query"]and other["cut"]==old["cut"]
                identical=old["uid"]==other["uid"]
                if identical:assert old["checksum"]==other["checksum"]
                if not origin["uid"]:assert not old["uid"]and not other["uid"]
                counts["same"if identical else"changed"]+=1
                results.append(dict(other,unchanged=identical))
    assert len(results)==len(before)
    return results,dict(counts)


def proposals():
    design_()
    if not PROPOSALS.exists():
        start=monotonic()
        new,counts=paired_menu()
        # Deduplication is over complete prompt keys, including headers. Keys reserved by the fresh-query
        # diagnostic are counted as previous work even while that independent process is still running.
        known=set(sr.completed_stable())
        known.update(k for a in read(fq.ACCESS_LOG)["records"]for k in a["keys"].values())
        with patch.object(sr,"complete",lambda _:known):rows,jobs=sr.reader_stable(new)
        publish(PROPOSALS,dict(spec=sha(REGULATIONS),records=rows,agreement=counts,
             counts={m:len(q)for m,q in jobs.items()},keys={m:digest(sorted(q))for m,q in jobs.items()},
             utc=utc(),seconds=monotonic()-start))
    v=read(PROPOSALS)
    assert v["spec"]==sha(REGULATIONS)
    return v


def rotated_file(job):
    assert job in JOBS
    return RESP/(job+".json")


@contextmanager
def with_cache():
    old=fq.final_bank()
    with patch.object(sr,"complete",lambda _:old):
        yield


@lru_cache(maxsize=1)
def prepare_rotated():
    assert PROPOSALS.exists()
    spec=dict(plan=sha(PROPOSALS),old=[sha(fq.output_(j))for j in JOBS],model=REVISION,system=digest(SYSTEM))
    if not WORK.exists():
        t0=monotonic()
        earlier=proposals()
        with with_cache():records,jobs=sr.reader_stable(earlier["records"])
        assert records==earlier["records"] and earlier["keys"]=={m:digest(sorted(q))for m,q in jobs.items()}
        publish(WORK,dict(spec=spec,records=records,counts=earlier["counts"],utc=utc(),seconds=monotonic()-t0))
    v=read(WORK)
    assert v["spec"]==spec
    return v


def read_rotated(jobs,device=None):
    assert WORK.exists()
    prepare_rotated()
    # Same checked reader on ustc, physical RTX 3090 0/1 mapped to logical 2/3.
    with with_cache(),patch.multiple(sr,plan_stable=prepare_rotated,response_=rotated_file,ASKED=WORK,RETAIN=RESP):
        return sr.read_new(jobs,device)


@lru_cache(maxsize=1)
def final_shifted():
    assert all(rotated_file(j).exists()for j in JOBS)
    return read_rotated(JOBS)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("job",choices=("design","prepare",*JOBS,"verify"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    args=cli.parse_args()
    with exclusive_(args.job if args.job in JOBS else "proposal"):
        if args.job=="design":
            design_(True)
            v=proposals()
            print(v["agreement"],v["counts"])
        elif args.job=="prepare":print(prepare_rotated()["counts"])
        elif args.job=="verify":print(len(final_shifted()))
        else:print(len(read_rotated([args.job],args.physical)))
