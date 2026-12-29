"""Free text search conditioned on the current forecast. No query menu or labels."""
from datetime import datetime, timezone
from time import monotonic
from pathlib import Path
import re
from free_config import OUT,PREFLIGHT,SEED,SPEC,TASKS,SEEDS,sha,read,publish,utc,digest
from inputs import LIMIT,REVISION,clean
from inference import Model,hardware
from events import SYSTEM
from baseline import load

DIR=OUT/"queries"
OPEN=DIR/"first.json"
SPECFILE=DIR/"protocol.json"


def stamp(ts):
    return datetime.fromtimestamp(int(ts),timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def context(t,z,i):
    spec=SPEC[t]
    p=z["p"][:,i].mean(0)
    prior=", ".join(f"{name} {v:.1%}" for name,v in zip(spec["classes"],p,strict=True))
    return (f'{spec["question"]}\nCutoff: {stamp(z["times"][i])}. All times are historical.'
            f'\nObserved history: {clean(str(z["summary"][i]))}'
            f'\nRoutine evidence already included: {", ".join(z["fields"])}.'
            f'\nForecast before any events: {prior}.')


def first_prompt(state):
    return (state+"\nYou can search the public archive as it stood at this cutoff. "
        "What specific new fact is missing from this forecast? Consider the most plausible way the forecast "
        "could be wrong given this particular history. Write your own concise search query using terms likely "
        "to occur in a source document about that fact. Include the relevant entity or location, a concrete "
        "driver or event, and vary the focus with the history. Do not invent a named event or use hindsight. "
        "Return ONLY one line of search terms in English. No date, explanation, quotes or command syntax.")


def parse(value, allow_stop=False):
    # Search terms remain plain text, never a shell, SQL, or URL.
    raw=value.strip()
    if allow_stop and raw.strip(" \".'\x60*").upper()=="STOP":
        return "stop",""
    line=raw.splitlines()[0] if raw else ""
    text=re.sub(r"^(?:(?:search )?query|search terms|search|keywords)\s*:\s*","",line,flags=re.I)
    text=clean(text.strip(" \"'\x60*"))
    if (not re.search(r"[a-zA-Z]",text) or text.upper().strip(".")=="STOP"
            or "://" in text or text.casefold().startswith(("i cannot","i can't","sorry,"))):
        return "invalid",""
    return "search",text


def opening_config():
    cfg=read(PREFLIGHT)
    assert cfg["review"]==382 and cfg["cal"]==375 and not cfg["review_labels"]
    return dict(baseline=sha(PREFLIGHT),code=sha(Path(__file__)),seed=SEED,training_seeds=list(SEEDS),
        temperature=0,top_p=1,max_new_tokens=LIMIT,revision=REVISION,system=digest(SYSTEM),
        scope="One state per origin, pooled regular probabilities. No outcomes or candidate bodies.")


def checked_first():
    if not OPEN.exists():
        return False
    assert read(SPECFILE)==opening_config()
    data=read(OPEN)
    assert data["config"]==sha(SPECFILE) and data["n"]==757
    for t in TASKS:
        assert data["files"][t]==sha(DIR/(t+".json"))
    return True


def start(physical):
    if checked_first():
        print("verified existing questions",flush=True)
        return
    publish(SPECFILE,opening_config())
    device=hardware(physical)
    t0=monotonic()
    model=Model(DIR/"first.sqlite",physical)
    try:
        files={}
        n=0
        for t in TASKS:
            dest=DIR/(t+".json")
            z=load(t)
            prompts=[first_prompt(context(t,z,i)) for i in range(len(z["ids"]))]
            if not dest.exists():
                started=monotonic()
                response=model.run(t+" open",[(p,0) for p in prompts])
                rows=[]
                for uid,(key,raw) in zip(z["ids"],response,strict=True):
                    status,query=parse(raw)
                    rows.append(dict(id=str(uid),cache=key,raw=raw,status=status,query=query))
                publish(dest,dict(rows=rows,device=device,cfg=sha(SPECFILE),utc=utc(),
                    seconds=monotonic()-started,distinct=len(set(row["query"] for row in rows)),
                    invalid=sum(x["status"]=="invalid" for x in rows)))
            note=read(dest)
            assert note["cfg"]==sha(SPECFILE)
            assert [r["id"] for r in note["rows"]]==z["ids"].tolist()
            assert [r["cache"] for r in note["rows"]]==[model.key(p,0) for p in prompts]
            n+=len(prompts)
            files[t]=sha(dest)
            print(utc(),t,n,"unique",note["distinct"],"parse failures",note["invalid"],flush=True)
        assert n==757
        publish(OPEN,dict(n=n,files=files,config=sha(SPECFILE),seconds=monotonic()-t0,utc=utc()))
    finally:
        model.close()
