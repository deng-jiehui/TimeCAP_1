"""Paired, query-blind and query-specific reading. Existing prediction prompts are reused."""
from shared_fit import *
import dated_reader as earlier

LOCAL_INDEX=CAL_CACHE/"target_control"
LOCAL_DB=LOCAL_INDEX/"vectors.sqlite"
LOCAL_HEADER=LOCAL_INDEX/"source.json"
STAGE_TAG="shared_queries"
LOCAL_STAMP=LOCAL_INDEX/(STAGE_TAG+"_dev.json")
ASSIGNMENT=AUDIT_SET/"matched.json"
CONTROLS=(RAW,"auto",BASIC)
AUTHORS=ARMS_NEW+CONTROLS


@contextmanager
def common_index():
    assert earlier.VECTOR_MARK.exists()and SENT.exists()
    # Start with all existing embeddings. The dated index is immutable and never receives writes.
    with patch.multiple(earlier,DIR_DB=LOCAL_INDEX,FILE_DB=LOCAL_DB,SOURCE_DB=LOCAL_HEADER,
           VECTOR_MARK=LOCAL_STAMP,SUFFIX=STAGE_TAG,MADE=SENT,calendar_questions=written_,ALGOS=ARMS_NEW):
        with patch.multiple(shared,DB_STABLE=ORIGINAL_INDEX[0],V_MARK=ORIGINAL_INDEX[1]):
            yield


ORIGINAL_INDEX=(earlier.FILE_DB,earlier.VECTOR_MARK)


def embed_shared(physical=None):
    # Use the established embedding path on ustc physical 0/1 -> CUDA 2/3, RTX 3090 verified before load.
    with common_index():
        return earlier.vectors(physical)


def reference_rows():
    seen=[r for r in earlier.selected()["records"]if r["route"]in [new_tag(RAW,b)for b in SEEDS]]
    seen.extend(r for r in top_rows(B).values()if r["route"]in ("auto",BASIC))
    assert len(seen)==107*(2+len(SEEDS))
    return seen


def joined():
    embed_shared()
    with common_index():fresh,reused=earlier.assign_timed()
    known=reference_rows()
    answers_={}
    for r in known+fresh:
        k=r["id"],r["query"]
        assert answers_.setdefault(k,identity(r))==identity(r)
        assert r["stage"]==B
    return fresh+known,reused


def prepare_messages(rows,cache):
    # Existing reader jobs use the original query for answer/quote and omit it for prediction.
    # A second verification always uses the shared task. A shared article gets identical keys.
    jobs={k:{}for k in JOBS}
    ready={};combined=[]
    with expanded():
        for x in rows:
            t=x["task"]
            primary={};common={}
            for dst,seq in ((primary,unit_jobs(x)),(common,shared_prompts(x))):
                for field,(msg,n)in seq:
                    if field not in ("answer","quote")and t not in registered()["use_labels"]:continue
                    k=Model.key(msg,n)
                    dst[field]=k
                    if k not in cache:jobs["score"if n else "quote"][k]=msg,n
            if x["route"]in ("auto",BASIC)or x["route"]in [new_tag(RAW,b)for b in SEEDS]:
                assert all(x["keys"][k]==u and u in cache for k,u in primary.items())
            assert bool(common)==bool(x["uid"])
            assert ready.setdefault(identity(x),common)==common
            combined.append(dict(x,keys=primary,objective_keys=common))
    return combined,jobs


def keys_shared():
    return dict(archive=sha(ISSUES),analysis=sha(STUDY),labels="no outcomes",queries=sha(SENT),
         reader=sha(Path(__file__)),stamp=sha(LOCAL_STAMP),base=sha(LOCAL_HEADER),prior=sha(earlier.READSET),
         ledger=[sha(earlier.replies_(j))for j in JOBS],model=REVISION,max_tokens=LIMIT,
         temperature=0,top_p=1,seeds=list(SEEDS),seed=SEED,system=digest(SYSTEM),methods=list(AUTHORS))


@lru_cache(maxsize=2)
def plan_shared(build=False):
    spec=keys_shared()
    if not ASSIGNMENT.exists():
        assert build
        t0=monotonic()
        old=earlier.checked_reader()
        articles,shared_n=joined()
        items,work=prepare_messages(articles,old)
        assert len(items)==len({(r["id"],r["route"])for r in items})==107*(3*len(SEEDS)+2)
        assert not set(work["score"])&set(work["quote"])
        same=len({identity(x)for x in items if x["uid"]})
        counts={k:len(v)for k,v in work.items()}
        AUDIT_SET.mkdir(exist_ok=True,parents=True)
        publish(ASSIGNMENT,dict(spec=spec,records=items,counts=counts,matched=shared_n,unique=same,
                                utc=utc(),seconds=monotonic()-t0))
    v=read(ASSIGNMENT)
    assert v["spec"]==spec
    return v


def shared_reader_(selection,physical=None):
    note=plan_shared()
    bank=earlier.checked_reader()
    # The same model sees both prompt variants. Nothing about the author is exposed for common verification.
    with patch.multiple(shared,reader_stable=lambda rows:prepare_messages(rows,bank),complete=lambda _:bank,
         plan_stable=lambda:note,response_=lambda k:shared_file(AUDIT_SET,k),RETAIN=AUDIT_SET,ASKED=ASSIGNMENT):
        return shared.read_new(selection,physical)


@lru_cache(maxsize=1)
def finished_shared():
    assert all(shared_file(AUDIT_SET,j).exists()for j in JOBS)
    return shared_reader_(JOBS)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("mode",choices=("embed","prepare",*JOBS,"verify"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    a=cli.parse_args()
    with locked_task("matched_"+a.mode):
        if a.mode=="embed":print(embed_shared(a.physical))
        elif a.mode=="prepare":
            q=plan_shared(True)
            print(q["counts"],q["unique"],q["matched"])
        elif a.mode=="verify":print(len(finished_shared()))
        else:print(len(shared_reader_([a.mode],a.physical)))
