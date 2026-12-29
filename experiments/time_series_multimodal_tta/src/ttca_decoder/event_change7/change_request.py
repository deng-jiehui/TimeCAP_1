"""A pair of free search policies, distinguished only by a short lesson distilled from earlier payoffs."""
from change_library import *
from opening import Model,parse,hardware,LIMIT,REVISION,SYSTEM
import sqlite3

PROMPTS=DEST/"queries"
BRIEF=PROMPTS/"lesson.json"
CALLS=PROMPTS/"complete.json"
VIEWS=("unaided","informed")


def learn_prompt():
    counts=feedback()[1]
    rows=[]
    for name in TYPE:
        values=counts.get(name,[])
        if not values:continue
        label=name.replace("future release","already issued prediction")
        rows.append(f"{label}: {len(values)} cases, helped {sum(x>0 for x in values)}, "
                    f"hurt {sum(x<0 for x in values)}, mean Brier loss reduction {np.mean(values):+.5f}.")
    return ("Derive a single reusable retrieval guideline from resolved cases. They concern earlier forecasts. "
            "New evidence was read in addition to a competent routine forecast. Positive reduction means better. "
            "Small mean gains can be spurious and a few large mistakes outweigh many small improvements. "
            "Evidence classes can overlap. This is observational feedback, not a causal test.\n"+"\n".join(rows)+
            "\nWrite ONE brief domain-independent instruction for choosing a missing fact before opening a report. "
            "No names, numbers, probabilities, lists, explanations or predicted outcomes. At most 24 words.")


def message(t,i,guide):
    assert i in index(t,"forward")
    z=clock(t)
    first=context(t,z,i)
    msg=first+f"\nForecast end: {stamp(z['end'][i])}. The latest public records here cover:\n"+headings(t,i)
    if guide:msg+="\nSuggestion learned from earlier resolved cases: "+guide
    return (msg+"\nYou may investigate any missing driver of this forecast with one search. What concrete fact would "
        "help you discriminate between the plausible outcomes, beyond routine evidence? Form your own query. "
        "If useful specify what changed against which reference, entity or place, and the period. "
        "Only already published measurements, announcements or outlooks are known. "
        "A forecast may refer to the future. An actual observation must already have happened. "
        "Avoid guessing the sign. No commands, question marks, past case names, explanation or dates. "
        "Return only one English search string of 6-18 words, or STOP if no new fact is worth checking.")


def signature():
    return dict(model=REVISION,system=digest(SYSTEM),max_new_tokens=LIMIT,seed=SEED,temperature=0,top_p=1,
            source=sha(CREDIT),scope=sha(PREFLIGHT),catalog=sha(INDEX_NOTE),code=sha(Path(__file__)),
            library=sha(DIR/"change_library.py"),prompt=Model.key(learn_prompt(),0))


def jobs(t,version):
    assert version in VIEWS
    memo=read(BRIEF)
    assert memo["settings"]==signature()
    guide=memo["instruction"] if version=="informed" else ""
    return [(i,message(t,i,guide)) for i in index(t,"forward")]


@lru_cache(maxsize=None)
def queries_for(t,version):
    path=PROMPTS/version/(t+".json")
    value=read(path)
    assert value["lesson"]==sha(BRIEF)
    b={}
    for item,(i,msg) in zip(value["requests"],jobs(t,version),strict=True):
        assert item["key"]==Model.key(msg,0) and item["id"]==clock(t)["ids"][i]
        assert tuple((item["status"],item["q"]))==parse(item["text"],allow_stop=True)
        b[i]=item
    return b


def validate():
    meta=read(CALLS)
    assert meta["input"]==signature() and meta["lesson"]==sha(BRIEF)
    counted=Counter()
    for t in TASKS:
        for a in VIEWS:
            assert meta["tasks"][t+"_"+a]==sha(PROMPTS/a/(t+".json"))
            counted.update(o["status"] for o in queries_for(t,a).values())
    assert sum(counted.values())==len(VIEWS)*screen()["totals"]["forward"]
    return counted


def generate(physical):
    if CALLS.exists():return validate()
    assert not PACKAGE.exists() and not PREDICTION.exists()
    inventory()
    sig=signature()
    start=monotonic()
    path=PROMPTS/"proposals.sqlite"
    # ustc physical 0/1 -> logical 2/3, checked again by the original model loader.
    hardware(physical)
    llm=Model(path,physical)
    files={}
    try:
        if not BRIEF.exists():
            key,raw=llm.run("one common lesson",[(learn_prompt(),0)])[0]
            assert key==sig["prompt"]
            guide=clean(raw)
            assert guide and "://" not in guide
            publish(BRIEF,dict(settings=sig,instruction=guide,utc=utc(),source=sha(CREDIT),prompt=learn_prompt()))
        print("learned",read(BRIEF)["instruction"],flush=True)
        for t in TASKS:
            for v in VIEWS:
                f=PROMPTS/v/(t+".json")
                if not f.exists():
                    before=monotonic()
                    rows=jobs(t,v)
                    calls=llm.run(t+" "+v,[(s,0) for i,s in rows])
                    outputs=[]
                    for (i,msg),(k,raw) in zip(rows,calls,strict=True):
                        assert Model.key(msg,0)==k
                        status,text=parse(raw,allow_stop=True)
                        outputs.append(dict(i=i,id=str(clock(t)["ids"][i]),key=k,text=raw,status=status,q=text))
                    publish(f,dict(requests=outputs,lesson=sha(BRIEF),utc=utc(),elapsed=monotonic()-before))
                queries_for(t,v)
                files[t+"_"+v]=sha(f)
    finally:llm.close()
    with sqlite3.connect(path.as_uri()+"?mode=ro",uri=True) as db:
        work=db.execute("SELECT count(*),sum(tokens),sum(generated),sum(generated>=48) from replies").fetchone()
    publish(CALLS,dict(input=sig,tasks=files,device=llm.device,lesson=sha(BRIEF),utc=utc(),work=work,
               elapsed=monotonic()-start))
    return validate()


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--physical",type=int,choices=(0,1))
    a=p.parse_args()
    PROMPTS.mkdir(exist_ok=True,parents=True)
    with (PROMPTS/"write.lock").open("a+") as handle:
        flock(handle,LOCK_EX|LOCK_NB)
        if a.physical is None:print(learn_prompt())
        else:print(generate(a.physical))
