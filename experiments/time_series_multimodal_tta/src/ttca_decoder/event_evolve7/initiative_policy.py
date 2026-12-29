"""One decision before search from resolved training requests. No second-period answers or ranks."""
from initiative import *
import news_writer
from collections import defaultdict
import csv

LEARNER=MEM/"method.json"
INDEX_SCOPE=MEM/"index_scope.json"
BEFORE_SCOPE_FIX="8fe87b01659e43228c162dfa44abba324ef25a4c3f8dfbf6b73280584ada8b3b"
DECISIONS=MEM/"actions.json"
USERS=tuple(x for x in AUTHORS if x!="auto")


@lru_cache(maxsize=2)
def register_(new=False):
    announce()
    spec=dict(protocol=sha(FORM),algorithm=sha(Path(__file__)),source=sha(CACHE_0),seed=SEED,seeds=list(SEEDS),
         origins=A,assignment=B,agents=list(USERS),embedding=EMB.name,no_paper=True,task_filter=False,
         representation="Use the exact normalized Qwen retrieval vectors for the proposed text and state "
           "(automatic query). Average the two dot products. Tie-break by the earliest resolved example, then "
           "stable task and ID and original lead order. Retain the nearest question out of the full available "
           "history including ties in credit. Use no scores from the current documents or later histories.",
         placebo="Permutation within origin's task across mature whole credit triples. Reset the seed per distinct "
           "eligible pool. Same retrieval result for matching actions and same cost, but not necessarily the same "
           "proportion of autonomous requests. Explicit stop wins over the controller and invalid format uses auto.")
    if not LEARNER.exists():
        assert new and not COHORT.exists()and not DECISIONS.exists()
        publish(LEARNER,dict(spec=spec,utc=utc()))
    initial=read(LEARNER)["spec"]
    if initial!=spec:
        # Keep the registered design and original source fingerprint. The shared index temporarily
        # overrides a reader alias. Fetch original proposals directly from the generating module.
        assert initial==dict(spec,algorithm=BEFORE_SCOPE_FIX)
        correction=dict(previous=sha(LEARNER),current=spec["algorithm"],reason="Bind the original writer to "
           "its declared generation module inside the shared vector context. No decision rule change.")
        if not INDEX_SCOPE.exists():
            assert new and not COHORT.exists()and not DECISIONS.exists()and not ASSIGNMENT.exists()
            publish(INDEX_SCOPE,dict(spec=correction,utc=utc()))
        assert read(INDEX_SCOPE)["spec"]==correction
    return spec


def visible(history,cut):
    return sorted((x for x in history if x["end"]<cut),key=lambda x:(x["end"],x["task"],x["id"]))


def shuffle_triples(records):
    rng=np.random.default_rng(SEED)
    index=defaultdict(list)
    for j,x in enumerate(records):index[x["task"]].append(j)
    order=list(range(len(records)))
    for t,ix in sorted(index.items()):
        for i,z in zip(ix,rng.permutation(ix),strict=True):order[i]=int(z)
    assert sorted(order)==list(range(len(order)))
    assert all(records[i]["task"]==records[j]["task"]for i,j in enumerate(order))
    return order


def normalize_(u):
    v=np.array(u,dtype=np.float64,copy=True)
    d=np.linalg.norm(v)
    assert v.ndim==1 and d>0 and np.isfinite(d)
    return v/d


def demo_memory(rows,encode):
    assert rows
    actions=[];search=[];states=[];credit=[]
    perm=shuffle_triples(rows)
    for j,r in enumerate(rows):
        for i,c in enumerate(COLD):
            actions.append((r["id"],r["task"],c,r["end"]))
            states.append(encode(r["questions"]["auto"]))
            search.append(encode(r["questions"][c]))
            credit.append([r["credit"][i],rows[perm[j]]["credit"][i]])
    m=np.array(credit,dtype=int)
    assert np.isin(m,[-1,0,1]).all()and Counter(m[:,0])==Counter(m[:,1])
    return np.array(states),np.array(search),actions,m


def recall(memory,context_,request_,status):
    if status=="invalid":return None,0.,[0,0],["auto","auto"]
    if status=="stop":return None,0.,[0,0],["stop","stop"]
    assert status=="search"
    history,proposals,keys,rewards=memory
    sim=(history@context_+proposals@request_)*.5
    j=int(np.argmax(sim))
    values=rewards[j].tolist()
    routes=["author"if value>0 else "auto"for value in values]
    return keys[j],float(sim[j]),values,routes


def current_messages():
    authors=written_()+[a for a in clocked.calendar_questions()if a["tag"]in [new_tag(RAW,b)for b in SEEDS]]
    authors+=news_writer.cold(B,BASIC)
    by={(a["id"],a["tag"]):a for a in authors}
    assert len(by)==len(authors)==107*(3*len(SEEDS)+1)
    for t,i in queries(B):
        z=data(t,B)
        uid=str(z["ids"][i])
        query=auto(t,z,i)
        for g in USERS:
            for b in SEEDS:
                a=by[uid,BASIC if g==BASIC else new_tag(g,b)]
                assert a["task"]==t and a["stage"]==B and a["i"]==i and a["cut"]==z["times"][i]
                yield g,b,a,query


def assign_decisions(history,encode):
    memories={}
    out=[]
    for g,b,r,auto_ in current_messages():
        cutoff=r["cut"]
        pool=visible(history,cutoff)
        sig=digest([x["id"]for x in pool])
        if sig not in memories:memories[sig]=demo_memory(pool,encode)
        memory=memories[sig]
        q=text_of(r)
        item,distance,credit,picks=recall(memory,encode(auto_),encode(q)if q else None,r["status"])
        if item is None:item=("","","",None)
        else:assert item[3]<cutoff
        for k,reward,action in zip(ACTION_MODES,credit,picks,strict=True):
            out.append(dict(id=r["id"],task=r["task"],i=r["i"],seed=b,arm=g,policy=k,action=action,
                  status=r["status"],request=digest(q),automatic=digest(auto_),cut=cutoff,history=sig,
                  visible=len(pool),latest=pool[-1]["end"],neighbor=item[0],source_task=item[1],
                  proposal=item[2],resolved=item[3],similarity=distance,credit=reward))
    return out

def digest_assignment():
    register_()
    assert SENT.exists()and COHORT.exists()
    return dict(method=sha(LEARNER),code=sha(Path(__file__)),scope=sha(INDEX_SCOPE)if INDEX_SCOPE.exists()else None,
          experience=sha(COHORT),written=sha(SENT),cold=sha(LEADS/B/(BASIC+".json")),
          original=sha(MADE),vectors=sha(LOCAL_STAMP),source=sha(LOCAL_HEADER),database=sha(LOCAL_DB))


def assignments_(verify=False):
    sign=digest_assignment()
    if verify:assert DECISIONS.exists()
    if not DECISIONS.exists():
        # Lock before reading the downstream verification, including the alternative not chosen.
        assert not ASSIGNMENT.exists()and not any(shared_file(AUDIT_SET,m).exists()for m in JOBS)
        t0=monotonic()
        history=feedback()
        embed_shared()
        @lru_cache(maxsize=None)
        def encode(q):return normalize_(vec(formatted(q)))
        with common_index(),earlier.clone():
            choices=assign_decisions(history,encode)
        assert len(choices)==107*len(SEEDS)*len(USERS)*len(ACTION_MODES)
        assert all(r["latest"]<r["cut"]for r in choices)
        assert not ASSIGNMENT.exists()
        out=table(MEM/"decisions.csv",choices)
        publish(DECISIONS,dict(spec=sign,actions=choices,table=out,utc=utc(),seconds=monotonic()-t0))
    doc=read(DECISIONS)
    assert doc["spec"]==sign and sha(MEM/"decisions.csv")==doc["table"]
    return doc["actions"]


def toy_controller():
    with patch.object(earlier,"calendar_questions",lambda:[]):
        assert clocked.calendar_questions is not earlier.calendar_questions
    axes=np.eye(3)
    def e(x):return axes[x]
    samples=[dict(task=str(j//2),id=str(j),end=j+1,questions=dict(zip(EXPERIENCES,(0,1,2,1))),
                 credit=[1,-1,0]if j%2==0 else [-1,1,0])for j in range(8)]
    kept=visible(samples,3)
    assert len(kept)==2 and kept[-1]["end"]==2
    original=demo_memory(kept,e)
    one=recall(original,e(0),e(1),"search")
    assert one[-1][0]=="author"and one[0][0]=="0"
    assert recall(original,e(0),e(2),"search")[-1][0]=="auto"
    assert recall(original,e(0),None,"stop")[-1]==["stop","stop"]
    assert recall(original,e(0),None,"invalid")[-1]==["auto","auto"]
    for x in samples[2:]:
        x["credit"]=[1,1,1]
        x["questions"]={}
    assert recall(demo_memory(visible(samples,3),e),e(0),e(1),"search")==one
    return len(kept)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("op",choices=("test","register","assign","verify"))
    cmd=p.parse_args().op
    with locked_task("early_assignment"):
        if cmd=="test":print(toy_controller())
        elif cmd=="register":print(register_(True)["agents"])
        else:print(Counter((x["policy"],x["action"])for x in assignments_(cmd=="verify")))
