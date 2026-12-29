"""One blinded scoring pass per unique record. The two policies share the same immutable result."""
from claim_text import *
from ask_facts import Model,hardware,REVISION,LIMIT,SYSTEM,SUMMARY_QUERY,LOCK_EX,LOCK_NB,flock
from index_facts import validate as verify_index
from screen import validate as verify_screen,SKILL
import sqlite3

DEST=FACTS/"judgments"
CACHE_DB=DEST/"beliefs.sqlite"
TAGS=("early","updated")


def path(t,p,tag):return DEST/tag/p/(t+".json")


def manifest(tag):return DEST/tag/"complete.json"


def provenance(tag):
    return dict(code=code_hash("claim_text","source_choices","check_claims","catalog_search","ask_facts"),
         models=REVISION,system=digest(SYSTEM),seed=SEED,temperature=0,top_p=1,max_new_tokens=LIMIT,
         scoring="one conditional A/B/C token, no text sampling",screen=sha(SKILL),archive=sha(MANUAL),
         revised=sha(SUMMARY_QUERY) if tag=="updated" else None,
         dependencies=sha(manifest("early")) if tag=="updated" else None)


def execute(physical,tag):
    assert not MANIFEST.exists() and tag in TAGS
    verify_screen()
    use()
    verify_index("catalogue")
    if tag=="updated":
        verify_index("grounded")
        verify_output("early")
    started=monotonic()
    plan=provenance(tag)
    files={}
    model=None
    try:
        for phase in STAGES:
            for t in TASKS:
                f=path(t,phase,tag)
                batch=list(tasks_for(t,phase,tag))
                requests=[s for _,_,_,s in batch]
                if not f.exists():
                    if model is None:
                        hardware(physical)
                        model=Model(CACHE_DB,physical)
                    tic=monotonic()
                    calls=model.run(t+" "+phase+" "+tag,requests)
                    rows=[]
                    for (i,which,uid,(msg,k)),(token,posterior) in zip(batch,calls,strict=True):
                        assert token==Model.key(msg,k) and len(posterior)==k
                        assert np.isfinite(posterior).all() and min(posterior)>0 and abs(sum(posterior)-1)<1.e-6
                        rows.append(dict(i=i,mode=which,key=uid,cache=token,belief=posterior))
                    publish(f,dict(provenance=plan,rows=rows,utc=utc(),seconds=monotonic()-tic,device=model.device))
                result=read(f)
                assert result["provenance"]==plan
                for r,(i,mode,uid,(s,k)) in zip(result["rows"],batch,strict=True):
                    assert (i,mode,uid)==(r["i"],r["mode"],r["key"]) and r["cache"]==Model.key(s,k)
                files[str(f.relative_to(DEST))]=sha(f)
                print(utc(),"output",tag,phase,t,len(batch),flush=True)
    finally:
        if model is not None:model.close()
    mark=manifest(tag)
    if not mark.exists():
        with sqlite3.connect(CACHE_DB.as_uri()+"?mode=ro",uri=True) as db:
            sums=db.execute("select count(*),sum(tokens),sum(generated) from replies").fetchone()
        publish(mark,dict(files=files,provenance=plan,utc=utc(),seconds=monotonic()-started,cache_size=sums))
    verify_output(tag)


def verify_output(tag):
    m=read(manifest(tag))
    assert m["provenance"]==provenance(tag)
    for p,v in m["files"].items():assert sha(DEST/p)==v
    return m


@lru_cache(maxsize=30)
def judgments(t,phase,tag="updated"):
    f=path(t,phase,tag)
    assert sha(f)==read(manifest(tag))["files"][str(f.relative_to(DEST))]
    rows=read(f)["rows"]
    x={(r["i"],r["mode"],r["key"]):np.array(r["belief"]) for r in rows}
    assert len(x)==len(rows)
    if tag=="updated":
        early=judgments(t,phase,"early")
        for k in early.keys()&x.keys():np.testing.assert_array_equal(early[k],x[k])
        x.update(early)
    return x


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("tag",choices=TAGS)
    cli.add_argument("--physical",type=int,choices=(0,1),required=True)
    a=cli.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    with (DEST/"active.lock").open("a+") as f:
        flock(f,LOCK_EX|LOCK_NB)
        execute(a.physical,a.tag)
