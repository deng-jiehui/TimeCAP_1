"""Learn from the news that an automatic request would have found. Earlier training records only."""
from shared_reader import *
import shared_judge as judge_
from shared_report import CONTRACT_
import edition_report as calendar_eval

MEM=NEUTRAL/"initiative"
FORM=MEM/"protocol.json"
INITIAL=MEM/"first"
COHORT=MEM/"feedback.json"
CACHE_0=INITIAL/"need.json"
EXPERIENCES=("auto",*COLD)
POSITIVE="learned"
REVERSE="permuted"
ACTION_MODES=(POSITIVE,REVERSE)


@lru_cache(maxsize=2)
def announce(create=False):
    design_shared()
    spec=dict(source=sha(Path(__file__)),first=sha(requests(A)),blind=sha(STUDY),training=sha(NEW_SIDES),
        setup=sha(CONTRACT_),model=REVISION,system=digest(SYSTEM),seed=SEED,seeds=list(SEEDS),temperature=0,
        top_p=1,max_tokens=LIMIT,visibility=sha(CHRON),sources=list(EXPERIENCES),actions=list(ACTION_MODES),
        authors=list(AUTHORS),blocks=list(calendar_eval.LENGTHS),bootstrap=calendar_eval.DRAWS,
        unit="One automatic request and three free-form proposals per first-block training origin. Same "
          "archive, one-hit retrieval, common objective and literal quote. Reuse prior answers. For each "
          "free-form proposal record +1 when it uniquely verifies vs automation, -1 when only the automatic "
          "query verifies, zero on agreement. No task outcomes. Do not treat three alternatives as three times.",
        method="At request time use only the proposed text, baseline request and the above experiences that "
          "ended strictly before this origin in absolute time. No current candidate, title rankings or reader "
          "results. Nearest resolved experience by the mean cosine of the two query vectors. Each candidate "
          "has one paired search state, one proposed text and one sign. Choose the agent query only for a "
          "positive sign. On zero or negative take the automatic query. Keep explicit stop, recover invalid "
          "format with automatic search. One retrieval, not two. Do not fit a threshold. Same rule for all tasks.",
        placebo="Shuffle full triples of signs across available training origins within task. One seeded "
          "permutation shared by writers, preserve all ties, tasks and within-origin dependence. No late "
          "training examples when matching. Keep all origins and failed proposals in analysis. Compare to "
          "ordinary automation, same author with syntax-only fallback and the permuted-memory control.",
        end="Assign all decisions before loading second-block verification. Evaluate the 107 old training "
          "origins only. Shared-document verification, source disagreement and net probability return for "
          "previously eligible training stream from cached utilities. Do not use this for model selection.")
    if not FORM.exists():
        assert create and not ASSIGNMENT.exists()and not CACHE_0.exists()
        MEM.mkdir(exist_ok=True,parents=True)
        publish(FORM,dict(spec=spec,utc=utc()))
    assert read(FORM)["spec"]==spec
    return spec


def business(j):
    assert j in JOBS
    return INITIAL/(j+".json")


@lru_cache(maxsize=2)
def history_book(make=False):
    announce(make)
    bank=run_common(TRAIN_SET,first_book(),JOBS)
    base=top_rows(A)
    stamped=[]
    for t,i in queries(A):
        uid=str(data(t,A)["ids"][i])
        for action in EXPERIENCES:
            r=base[uid,action]
            assert r["stage"]==A and r["query"] and r["status"]=="search"and r["uid"]
            assert r["end"]==data(t,A)["end"][i]
            stamped.append(r)
    assert len(stamped)==len(base)==107*len(EXPERIENCES)
    extra=dict(plan=sha(FORM),proof=[sha(shared_file(TRAIN_SET,j))for j in JOBS])
    return assign_rows(INITIAL,stamped,bank,extra,make)


def read_first(jobs,physical=None):
    note=history_book()
    # Reuse the checked reader, ustc physical RTX 3090 0/1 -> CUDA 2/3. No scoring of forecast labels.
    with patch.object(judge_,"shared_file",lambda root,j:business(j)):
        return run_common(INITIAL,note,jobs,physical)


def signed_rewards(answers):
    return [(int(answers[q])-int(answers["auto"]))for q in COLD]


def feedback():
    assert all(business(k).exists()for k in JOBS)
    binding=dict(plan=sha(FORM),allocation=sha(CACHE_0),readers=[sha(business(j))for j in JOBS])
    if not COHORT.exists():
        start=monotonic()
        rows=history_book()[0]["records"]
        answers=read_first(JOBS)
        public={}
        verified={}
        with expanded():
            for x in rows:
                k=x["id"];t=x["task"]
                assert x["published"]<=x["cut"]<x["end"]
                item=public.setdefault(k,dict(id=k,task=t,i=x["i"],cut=x["cut"],end=x["end"],
                                       questions={},support={}))
                status=info(x,answers)["accepted"]
                assert verified.setdefault(identity(x),status)==status
                item["questions"][x["route"]]=x["query"]
                item["support"][x["route"]]=status
        audit=[]
        for v in public.values():
            assert set(v["support"])==set(EXPERIENCES)
            credit=signed_rewards(v["support"])
            v["credit"]=credit
            audit.append(dict(id=v["id"],task=v["task"],resolved=v["end"],automatic=v["support"]["auto"],
                  positive=credit.count(1),negative=credit.count(-1),tied=credit.count(0),
                  **{c:v["support"][c]for c in COLD}))
        report=table(MEM/"feedback.csv",audit)
        assert len(public)==107
        publish(COHORT,dict(spec=binding,table=report,observations=list(public.values()),seconds=monotonic()-start,utc=utc()))
    book=read(COHORT)
    assert book["spec"]==binding and sha(MEM/"feedback.csv")==book["table"]
    return book["observations"]


def simulate_feedback():
    assert signed_rewards(dict(zip(EXPERIENCES,(True,False,True,False))))==[-1,0,-1]
    assert signed_rewards(dict(zip(EXPERIENCES,(False,False,True,False))))==[0,1,0]
    return len(EXPERIENCES)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("phase",choices=("test","plan",*JOBS,"feedback","verify"))
    p.add_argument("--physical",type=int,choices=(0,1))
    a=p.parse_args()
    with locked_task("experience_"+(a.phase if a.phase in JOBS else "setup")):
        if a.phase=="test":print(simulate_feedback())
        elif a.phase=="plan":print(history_book(True)[0]["counts"])
        elif a.phase in JOBS:print(len(read_first([a.phase],a.physical)))
        else:
            if a.phase=="verify":assert COHORT.exists()
            print(Counter(z for r in feedback()for z in r["credit"]))
