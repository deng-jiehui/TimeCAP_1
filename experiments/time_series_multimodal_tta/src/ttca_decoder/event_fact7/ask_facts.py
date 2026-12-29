"""The second request is open text, grounded by the first hit's catalogue fields only."""
from catalog_search import *
from screen import SKILL,validate as validation
from act import Model,REVISION,LIMIT,SYSTEM,hardware
from opening import parse
from fcntl import flock,LOCK_EX,LOCK_NB

REQUEST=FACTS/"queries"
SUMMARY_QUERY=REQUEST/"complete.json"


def prompt(t,i,phase):
    z=view(t)
    old=first(t,i,phase)
    head=search(t,i,old)
    if not head:return ""
    observed=label(doc(head[0]))
    return (context(t,z,i)+f'\nForecast window ends {stamp(z["end"][i])}.\n'
        f"Your earlier search: {old}\nFirst match (catalog metadata only): {observed}\n"
        f"Searchable topics currently on file: {keywords(t,i)}\n"
        "Before opening a record, ask what observable fact would resolve your uncertainty. "
        "Could the first match actually answer the request? A past observation, a revision for the "
        "forecast interval, and a new announcement are different facts. You may rewrite the question "
        "or pursue a more discriminating fact, including one not named in the catalog. Specify the "
        "relevant entity or area, the measurable feature and the time relation in your own words. "
        "Express a single falsifiable need without assuming the direction of the answer. Do not request "
        "the future outcome. No dates, URLs, source lists, explanations, or invented events. "
        "Output only a 6-16 word English query, or STOP if no independent fact is worth checking.")


def path(t,phase):return REQUEST/phase/(t+".json")


def messages(t,phase):
    return [(i,prompt(t,i,phase)) for i in points(t,phase)]


def binding():
    return dict(seed=SEED,max_new_tokens=LIMIT,temperature=0,top_p=1,model=REVISION,
        system=digest(SYSTEM),screen=sha(SKILL),inventory=sha(MANUAL),first=read(SKILL)["early_requests"],
        code=code_hash("catalog_search","ask_facts","index_facts"),vector=sha(INDEX/"catalogue_dev.json"))


@lru_cache(maxsize=16)
def plans(t,phase):
    f=path(t,phase)
    out=read(f)
    assert out["binding"]==binding() and list(points(t,phase))==[v["i"] for v in out["rows"]]
    for r in out["rows"]:
        assert r["id"]==view(t)["ids"][r["i"]]
    return {r["i"]:r for r in out["rows"]}


def generate(physical):
    validation()
    use()
    validate("catalogue")
    status=binding()
    assert not MANIFEST.exists()
    start=monotonic()
    files={}
    model=None
    try:
        for phase in STAGES:
            for t in TASKS:
                f=path(t,phase)
                jobs=messages(t,phase)
                batch=[(s,0) for i,s in jobs if s]
                if not f.exists():
                    if batch and model is None:
                        hardware(physical)
                        model=Model(REQUEST/("cache_p%d.sqlite"%physical),physical)
                    began=monotonic()
                    result=iter(model.run(t+" "+phase,batch) if batch else [])
                    data=[]
                    for i,text in jobs:
                        if text:
                            code,raw=next(result)
                            kind,q=parse(raw,allow_stop=True)
                        else:code,raw,kind,q="","","no_candidate",""
                        data.append(dict(i=i,id=str(view(t)["ids"][i]),cache=code,raw=raw,status=kind,query=q))
                    assert next(result,None) is None
                    publish(f,dict(binding=status,rows=data,utc=utc(),seconds=monotonic()-began,
                                   device=model.device if model else None))
                rows=plans(t,phase)
                for i,s in jobs:assert rows[i]["cache"]==(Model.key(s,0) if s else "")
                counts=Counter(x["status"] for x in rows.values())
                files[f.relative_to(REQUEST).as_posix()]=sha(f)
                print(utc(),phase,t,"first",len(jobs),"refine",dict(counts),flush=True)
    finally:
        if model is not None:model.close()
    if not SUMMARY_QUERY.exists():
        publish(SUMMARY_QUERY,dict(binding=status,files=files,utc=utc(),seconds=monotonic()-start))
    assert read(SUMMARY_QUERY)["files"]==files


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    args=p.parse_args()
    REQUEST.mkdir(exist_ok=True,parents=True)
    with (REQUEST/"write.lock").open("a+") as f:
        flock(f,LOCK_EX|LOCK_NB)
        generate(args.physical)
