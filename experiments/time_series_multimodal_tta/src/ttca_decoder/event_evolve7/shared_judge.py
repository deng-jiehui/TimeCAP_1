"""Use the forecast objective as a common verification question. Training episodes only."""
import dated_fit as clocked
from dated_plan import *
import stable_reader as shared

NEUTRAL=RUN/"shared_question"
STUDY=NEUTRAL/"study.json"
NEW_SIDES=NEUTRAL/"credit.json"
COMMON="target"
SHAM="sham"
ARMS_NEW=(COMMON,SHAM)
TRAIN_SET=NEUTRAL/"first"
AUDIT_SET=NEUTRAL/"second"
IDENTIFIERS=("id","uid","checksum")


def locked_task(k):
    NEUTRAL.mkdir(parents=True,exist_ok=True)
    f=(NEUTRAL/(k+".lock")).open("a+")
    flock(f,LOCK_EX|LOCK_NB)
    return f


def request_(t):
    return "Find a new, dated fact that affects this forecast beyond the existing evidence. "+SPEC[t]["question"]


@lru_cache(maxsize=2)
def design_shared(create=False):
    material_()
    plan=dict(relevance=sha(ef.REWARD),clock=sha(CHRON),preflight=sha(PRE),control=sha(CALENDAR),
        master=sha(MARK),archive=sha(REG),catalog=sha(ISSUES),preferences=sha(ASSIGNED),
        first_read=sha(path_(A)),questions={t:request_(t)for t in TASKS},roles=[COMMON,SHAM,RAW,"auto",BASIC],
        system=digest(SYSTEM),model=REVISION,limit=LIMIT,seed=SEED,seeds=list(SEEDS),temperature=0,top_p=1,
        settings=HYPER,source={p.name:sha(p)for p in (Path(__file__),HERE/"news_reader.py",HERE/"news_rank.py",
         HERE/"stable_reader.py",HERE/"dated_plan.py",HERE/"dated_fit.py")},
        hypothesis="Some news questions are easy to answer while irrelevant for the forecast. Compare "
          "documents at the same origin using a shared verification request about the stated target, without "
          "showing the agent query, its author, or rank. Same quote extractor and answerer as before.",
        credit="Only original first-period non-outcome pairs, same alternatives and timestamps. Score each "
          "alternative by P(direct) times verbatim match. Flip the ORIGINAL preference iff its competitor "
          "strictly exceeds it under the identical target question. Preserve original direction on ties. "
          "Per UTC prefix separately, flip exactly as many pairs at random within each task as a control. "
          "No future observations in matching. One fixed draw shared by the three train seeds. Skip identical "
          "gradient sequences and reuse signed earlier outputs. All other parameters fixed.",
        controls="Use all 107 second training positions. Keep the one-hit budget, edited news, ranker and "
          "forecasting interface. All-clocked original directions, untrained, and ordinary automation. Fixed "
          "routine for probability effects. Check original-query and shared-question verification separately. "
          "Paired 20000 calendar block replicates 8/4/16 and exact majority McNemar. No learning from realized "
          "outcomes. Descriptive returns for previously allowed training series only. No assessed history "
          "or paper feedback and no arm selection. Same 9B supplies reinforcement and verification.")
    if not STUDY.exists():
        assert create and not NEW_SIDES.exists()
        publish(STUDY,dict(spec=plan,utc=utc()))
    assert read(STUDY)["spec"]==plan
    return plan


def identity(row):
    return tuple(row[k]for k in IDENTIFIERS)


def shared_prompts(x):
    t,s,i=x["task"],x["stage"],x["i"]
    assert s in EPOCHS and x["id"]==data(t,s)["ids"][i]
    k,j=x["uid"],x["slot"]
    if not k:return
    assert valid(detail(k),PLACES[t],x["cut"],x["end"])and x["published"]<=x["cut"]
    assert x["cut"]==data(t,s)["times"][i]and x["end"]==data(t,s)["end"][i]
    assert digest(passage(t,k,j)[0])==x["checksum"]
    q=request_(t)
    yield "answer",question(t,s,i,k,j,q)
    yield "quote",quote(t,s,i,k,j,q)


def compile_prompts(entries,cache):
    jobs={k:{}for k in JOBS}
    fixed={};rows=[]
    with expanded():
        for x in entries:
            keys={}
            for role,(msg,n)in shared_prompts(x):
                h=Model.key(msg,n)
                keys[role]=h
                if h not in cache:jobs["score"if n else "quote"][h]=msg,n
            assert bool(keys)==bool(x["uid"])
            assert fixed.setdefault(identity(x),keys)==keys
            rows.append(dict(x,keys=keys))
    return rows,jobs


def originals_():
    base=top_rows(A)
    examples=ef.decide()["pairs"]
    mapped={}
    for j,x in enumerate(examples):
        if x["objective"]!="relevance":continue
        left,right=[base[x["id"],x[v]]for v in ("positive","negative")]
        assert left["uid"]==x["first"]and right["uid"]==x["second"]
        assert left["checksum"]!=right["checksum"]
        mapped[j]=left,right
    return mapped

def shared_file(root,j):
    assert root in (TRAIN_SET,AUDIT_SET)and j in JOBS
    return root/(j+".json")


def assign_rows(root,inputs,cache,extra,build=False):
    spec=dict(policy=sha(STUDY),references=extra,raw=digest(inputs))
    file=root/"need.json"
    if not file.exists():assert build
    t0=monotonic()
    rows,jobs=compile_prompts(inputs,cache)
    data_=dict(spec=spec,records=rows,counts={k:len(x)for k,x in jobs.items()},
               requested={k:digest(list(x))for k,x in jobs.items()})
    if not file.exists():
        root.mkdir(exist_ok=True,parents=True)
        publish(file,dict(data_,utc=utc(),seconds=monotonic()-t0))
    item=read(file)
    assert all(item[k]==v for k,v in data_.items())
    return item,cache


def run_common(root,book,which,physical=None):
    note,old=book
    def make_(rows):return compile_prompts(rows,old)
    def previous(_):return old
    # Reuse the checked reader. ustc physical RTX 3090 0/1 map to CUDA 2/3. Rechecked before load.
    with patch.multiple(shared,reader_stable=make_,complete=previous,plan_stable=lambda:note,
           response_=lambda j:shared_file(root,j),ASKED=root/"need.json",RETAIN=root):
        return shared.read_new(which,physical)


@lru_cache(maxsize=2)
def first_book(build=False):
    design_shared(build)
    old=complete(A)
    rows=[dict(r,position=j,winner=i==0)for j,pair in originals_().items()for i,r in enumerate(pair)]
    assert len(rows)==2*len(material_()["sets"][max(material_()["sets"],
        key=lambda h:len(material_()["sets"][h][RAW]))][RAW])
    return assign_rows(TRAIN_SET,rows,old,[sha(cache_path(A,j))for j in JOBS],build)


def match_directions(ids,rows):
    # Consider only eligible entries. Fixed seed resets at each cutoff to avoid future dependencies.
    grouped=defaultdict(list)
    for j in ids:grouped[rows[j]["task"]].append(j)
    flips={j for j in ids if rows[j]["reversed"]}
    rng=np.random.default_rng(SEED)
    control=set()
    for _,batch_ in sorted(grouped.items()):
        count=len(flips.intersection(batch_))
        control.update(int(v)for v in rng.choice(batch_,size=count,replace=False))
    assert Counter(rows[j]["task"]for j in flips)==Counter(rows[j]["task"]for j in control)
    return {COMMON:sorted(flips),SHAM:sorted(control)}


def check_shared():
    mock={j:dict(task=str(j%2),reversed=bool(j%4 in (0,3)))for j in range(22)}
    current=tuple(range(16))
    a=match_directions(current,mock)
    for j in range(16,22):mock[j]["reversed"]=not mock[j]["reversed"]
    assert match_directions(current,mock)==a and not set(a[SHAM])-set(current)
    examples=originals_()
    x=next(iter(examples.values()))[0]
    with expanded():
        q=list(shared_prompts(x))
        assert q==list(shared_prompts(dict(x,route="unknown",query="other text",topic="unseen")))
        assert not list(shared_prompts(dict(x,uid="",checksum="")))
    return len(examples),len(a[COMMON])

@lru_cache(maxsize=1)
def rewards():
    items=material_()["sets"]
    assert all(shared_file(TRAIN_SET,j).exists()for j in JOBS)
    spec=dict(plan=sha(STUDY),first=sha(TRAIN_SET/"need.json"),bank=[sha(shared_file(TRAIN_SET,j))for j in JOBS])
    if not NEW_SIDES.exists():
        start=monotonic()
        book=first_book()
        values=run_common(TRAIN_SET,book,JOBS)
        paired={}
        with expanded():
            for x in book[0]["records"]:
                d=info(x,values)
                key=x["position"]
                v=paired.setdefault(key,dict(position=key,task=x["task"],id=x["id"],end=x["end"]))
                v["left"if x["winner"]else "right"]=d["relevance"]
        rows={j:dict(v,reversed=v["right"]>v["left"],tie=v["right"]==v["left"])for j,v in paired.items()}
        assert set(rows)==set(originals_())
        changes={h:match_directions(x[RAW],rows)for h,x in items.items()}
        for h,g in changes.items():
            assert all(set(z)<=set(items[h][RAW])for z in g.values())
        positions=table(NEUTRAL/"directions.csv",list(rows.values()))
        publish(NEW_SIDES,dict(spec=spec,details=positions,exchange=changes,utc=utc(),seconds=monotonic()-start))
    out=read(NEW_SIDES)
    assert out["spec"]==spec and sha(NEUTRAL/"directions.csv")==out["details"]
    return out


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("step",choices=("test","design",*JOBS,"credit","verify"))
    cli.add_argument("--physical",type=int,choices=(0,1))
    args=cli.parse_args()
    with locked_task("common_"+(args.step if args.step in JOBS else "first")):
        if args.step=="test":print(check_shared())
        elif args.step=="design":print(first_book(True)[0]["counts"])
        elif args.step in JOBS:print(len(run_common(TRAIN_SET,first_book(),[args.step],args.physical)))
        else:
            if args.step=="verify":assert NEW_SIDES.exists()
            print({h:[len(d[COMMON]),len(d[SHAM]),len(set(d[COMMON])&set(d[SHAM]))]
                   for h,d in rewards()["exchange"].items()})
