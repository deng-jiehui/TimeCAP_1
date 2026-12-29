"""A causal question control. Retrieve from today's archive with today's or an earlier query."""
import stable_reader as sr
from stable_reader import *

DRIFT=RUN/"fresh_requests"
CURRENT="current"
PREVIOUS="previous"
FIRST="first_valid"
TIMINGS=(CURRENT,PREVIOUS,FIRST)
REGISTRY=DRIFT/"design.json"
IDENTITY_PATCH=DRIFT/"document_identity.json"
TEXT_ONLY_VERSION="ac59a4fda75ad50529c4b3601eb46d89283de735e3c05ebc319759fd1c369154"
ACCESS_LOG=DRIFT/"reads.json"
SLATE=(ADD,SUPPORT,SHUFFLE,PRIZE,BASIC,"auto")


def protect(job):
    DRIFT.mkdir(exist_ok=True,parents=True)
    f=(DRIFT/(job+".lock")).open("a+")
    flock(f,LOCK_EX|LOCK_NB)
    return f


@lru_cache(maxsize=2)
def law(create=False):
    anchors=dict(code=sha(Path(__file__)),training=sha(CONFIGURE),prior=sha(ef.CONTRACT),selected=sha(FITTED),
        selected_program=sha(HERE/"question_stability.py"),ranker=sha(HERE/"news_rank.py"),
        reading=sha(HERE/"stable_reader.py"),reader=sha(HERE/"news_reader.py"),seed=SEED,seeds=list(SEEDS),
        supported=registered()["use_labels"],halves=list(TIMINGS),writers=list(SLATE),model=REVISION,limit=LIMIT,
        temperature=0,top_p=1,source=sha(REG),first_opening=sha(PAIR_LOG),
        assignment="Second training block only. Compare every query author to itself. The current decision to "
         "attempt retrieval never changes. For an eligible query replace only its text with the most recent "
         "valid query or the first valid query from the same task, author and seed, using current text to "
         "initialize both histories. Do not execute an old query when the current agent declined or failed. "
         "Do not copy yesterday's document, posterior, candidate list, score or answer. Keep the original "
         "cutoff, archive, ranking, one-hit budget, forecaster and current information request for verification.",
        comparisons="Current vs both lags by author, current refit vs current automatic as a reconstruction "
         "check. Equal-task and pooled supported answers and paired prior-relative half Brier changes only "
         "on preflight-eligible training series. 20000 calendar draws with 8,4,16 blocks. Descriptive only. "
         "No selection. No assessment or paper test outcomes. This checks search text only, not stopping.")
    if not REGISTRY.exists():
        assert create and not ACCESS_LOG.exists()
        publish(REGISTRY,dict(spec=anchors,utc=utc()))
    original=read(REGISTRY)["spec"]
    if original!=anchors:
        # One historical plan stopped before assignment. Retain that receipt and bind this correction
        # before model calls. No change to search, interventions, reader, or analysis parameters.
        assert original==dict(anchors,code=TEXT_ONLY_VERSION)
        identity=dict(prior=sha(REGISTRY),current=anchors["code"],change="Include document identity when "
                  "deciding that a reader prompt can be reused. Equal body text can have different headers.")
        if not IDENTITY_PATCH.exists():
            assert create and not ACCESS_LOG.exists()
            assert not any((DRIFT/(j+".json")).exists()for j in JOBS)
            publish(IDENTITY_PATCH,dict(spec=identity,utc=utc()))
        assert read(IDENTITY_PATCH)["spec"]==identity
    return anchors


def different_input(x,y):
    return (x["uid"],x["checksum"])!=(y["uid"],y["checksum"])


def remember(rows):
    first=previous=None
    result=[]
    for r in rows:
        assert r["stage"]==B and r["i"]==len(result)
        assert bool(r["query"])==(r["status"]=="search")
        if r["query"]:
            if first is None:first=r
            if previous is None:previous=r
            alt,old=previous,first
            previous=r
        else:alt=old=r
        for a in (old,alt):
            assert a["task"]==r["task"]and a["route"]==r["route"]
            assert (a["cut"]<r["cut"]and a["i"]<r["i"])or a==r
            assert bool(a["query"])==bool(r["query"])
        result.append((r,alt,old))
    return result


def artificial():
    fixed=dict(uid="a",checksum="identical body")
    assert not different_input(fixed,dict(fixed))
    assert different_input(fixed,dict(fixed,uid="b"))
    assert different_input(fixed,dict(fixed,checksum="another body"))
    cases=[]
    for i,k in enumerate(("","news one","","news two","news three")):
        cases.append(dict(task="example",i=i,route="actor",query=k,cut=i*5,status="search"if k else "invalid",stage=B))
    x=remember(cases)
    assert [[j["i"]for j in t]for t in x]==[[0,0,0],[1,1,1],[2,2,2],[3,1,1],[4,3,1]]
    return len(cases)


def writers():
    for g in SLATE:
        if g in ("auto",BASIC):yield g
        else:yield from (new_tag(g,b)for b in SEEDS)


@lru_cache(maxsize=1)
def originals_():
    indexed=top_rows(B).copy()
    for r in plan_stable()["records"]:
        key=r["id"],r["route"]
        assert key not in indexed
        indexed[key]=r
    assert len(indexed)==len(list(writers()))*107
    return indexed


def temporal():
    original=originals_()
    samples=[]
    for t in TASKS:
        ids=data(t,B)["ids"]
        for tag in writers():
            rows=[original[str(i),tag]for i in ids]
            for alternatives in remember(rows):
                x=alternatives[0]
                for i,a in enumerate(alternatives):
                    samples.append(dict(task=t,route=tag,i=x["i"],id=x["id"],condition=TIMINGS[i],amended=x["amended"],
                              from_id=a["id"],index=a["i"],origin=a["cut"],text=a["query"],query=x["query"]))
    assert len(samples)==107*len(TIMINGS)*len(list(writers()))
    return samples


def delayed_cases():
    samples=temporal()
    results=[];checks=0
    with inventory():
        for rev in (False,True):
            with (expanded()if rev else nullcontext()):
                for item in samples:
                    if bool(item["amended"])!=rev:continue
                    first=originals_()[item["id"],item["route"]]
                    t,i=first["task"],first["i"]
                    # The ranking sees the actual search text, the independent reader is blind to it.
                    rec=rowmeta(t,B,i,item["route"],item["text"],first["topic"],first["status"])
                    assert rec["id"]==item["id"]and rec["cut"]==first["cut"]and item["origin"]<=rec["cut"]
                    assert bool(rec["uid"])==bool(first["uid"])
                    if item["text"]==first["query"]:
                        assert (rec["uid"],rec["checksum"])==(first["uid"],first["checksum"])
                        checks+=1
                    if rec["uid"]:
                        assert rec["published"]<=rec["cut"] and valid(detail(rec["uid"]),PLACES[t],rec["cut"],rec["end"])
                    # A single target question is used to compare the contents returned by all three searches.
                    results.append(dict(rec,query=first["query"],search=item["text"],asked=item["index"],
                                  from_id=item["from_id"],origin=item["origin"],condition=item["condition"],
                                  amended=rev,new_doc=bool(rec["uid"]and rec["uid"]==calendar(t,B,i)["doc"]),
                                  other_query=item["text"]!=first["query"],other_article=rec["uid"]!=first["uid"],
                                  other_body=rec["checksum"]!=first["checksum"],other_passage=different_input(rec,first)))
    assert len(results)==len(samples) and checks>=len(samples)//len(TIMINGS)
    return sorted(results,key=lambda a:(a["task"],a["i"],a["route"],a["condition"])),checks


@contextmanager
def include_earlier():
    existing=completed_stable()
    def previous_cache(s):
        assert s==DYNAMIC
        return existing
    with patch.object(sr,"complete",previous_cache):yield


def specs_():
    law()
    return dict(terms=sha(REGISTRY),code=sha(Path(__file__)),amendment=sha(IDENTITY_PATCH)if IDENTITY_PATCH.exists()else "",
            cache=sha(ASKED),earlier=sha(ef.PRODUCTION),known=[sha(response_(k))for k in JOBS],
            authors=sha(WRITTEN),retriever=sha(V_MARK),evidence=sha(ISSUES),system=digest(SYSTEM))


@lru_cache(maxsize=1)
def delayed_plan():
    spec=specs_()
    if not ACCESS_LOG.exists():
        start=monotonic()
        rows,confirmed_=delayed_cases()
        with include_earlier():records,work=reader_stable(rows)
        for x in records:
            if not x["other_passage"]:
                default=originals_()[x["id"],x["route"]]
                assert default["keys"]==x["keys"]
        counts={m:len(v)for m,v in work.items()}
        publish(ACCESS_LOG,dict(spec=spec,records=records,counts=counts,checked=confirmed_,
             header_only=sum(x["other_article"]and not x["other_body"]for x in records),
             changes=dict(Counter(x["condition"]for x in records if x["other_passage"])),
             utc=utc(),seconds=monotonic()-start))
    v=read(ACCESS_LOG)
    assert v["spec"]==spec
    return v


def output_(k):
    assert k in JOBS
    return DRIFT/(k+".json")


def query_reader(jobs,physical=None):
    assert ACCESS_LOG.exists()
    delayed_plan()
    # Same forecast and citation code, isolated output files. The reader on ustc verifies physical RTX 3090
    # 0/1 mapped by the common launcher to logical CUDA 2/3 before any model load.
    with include_earlier(),patch.multiple(sr,plan_stable=delayed_plan,response_=output_,ASKED=ACCESS_LOG,RETAIN=DRIFT):
        return read_new(jobs,physical)


@lru_cache(maxsize=1)
def final_bank():
    assert all(output_(k).exists()for k in JOBS)
    return query_reader(JOBS)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("dry","design","prepare",*JOBS,"verify"))
    p.add_argument("--physical",type=int,choices=(0,1))
    args=p.parse_args()
    with protect(args.mode if args.mode in JOBS else "controller"):
        if args.mode=="dry":print(artificial())
        elif args.mode=="design":print(law(True)["writers"])
        elif args.mode=="prepare":
            v=delayed_plan()
            print(v["counts"],v["changes"],v["checked"])
        elif args.mode=="verify":print(len(final_bank()))
        else:print(len(query_reader([args.mode],args.physical)))
