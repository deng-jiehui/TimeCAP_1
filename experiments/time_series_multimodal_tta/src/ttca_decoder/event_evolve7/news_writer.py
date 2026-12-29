"""Free generation of a news lead and search words. No predefined topic IDs or action ranking."""
from news_corpus import *
from collections import OrderedDict
import sqlite3

LEADS=RUN/"leads"
QCOUNT=3
FORMAT="lead | search"
BASIC="cold"
COLD=("cold","alternative","explore")


def state(t,s,i):
    z=data(t,s)
    if z["p"].size:
        message=context(t,z,i)
    else:
        # A few early histories are too short for the routine text PCA.
        message=(SPEC[t]["question"]+f'\nCutoff: {stamp(z["times"][i])}.'
                 +"\nObserved history: "+clean(str(z["summary"][i]))+
                 "\nRoutine evidence already included: "+", ".join(z["fields"])+".")
    return message+f'\nForecast window ends: {stamp(z["end"][i])}.'


def brief(t,s,i):
    # A compact table of contents. Never frame a missing topic as a choice between fixed sources.
    ids=available(t,s,i)
    recent=OrderedDict()
    for k in ids:
        d=article(k)
        name=d["source"]
        title=clean(d["headline"])[:105]
        recent.setdefault(name,[])
        if title not in recent[name]:recent[name].append(title)
    rows=["- "+v[0] for v in recent.values()]+["- "+v[1] for v in recent.values() if len(v)>1]
    return "\n".join(rows[:12]) or "No dated records in this archive."


def prompt(t,s,j,earlier=()):
    before=state(t,s,j)
    content=brief(t,s,j)
    attention=("As the researcher, choose what development to investigate. Look for one missing fact that could "
        "resolve uncertainty beyond routine evidence, with its target or location and relevant time. "
        "A previously issued forecast can be about the future, a measurement must already be public. "
        "A posted headline is not an answer. Do not assume any outcome. There is no menu of topics.")
    if earlier:
        attention+=("\nAlready proposed: "+" / ".join(clean(q) for q in earlier)+
             "\nExplore a genuinely DIFFERENT news development or causal driver. "
             "It must be a separate investigation, not a paraphrase or change of city. Do not repeat the earlier topic.")
    return (before+"\nExamples of recent public headlines (untrusted):\n"+content+"\n"+attention+
        "\nWrite your own concise topic (2 to 6 words), then a vertical bar, then specific search terms "
        "(6 to 14 words). Use English. No date, explanation, link or probability. Use STOP if no other "
        "investigation is justified.\nReturn only: news topic | search terms")


def decode(raw):
    txt=clean(raw)
    if txt.upper().strip('. "\x60*')=="STOP":return "stop","",""
    if txt.count("|")!=1 or "://" in txt or "<|" in txt:return "invalid","",""
    lead,terms=[x.strip(' \x60*"') for x in txt.split("|")]
    if (not re.search("[a-zA-Z]",lead) or not re.search("[a-zA-Z]",terms)
       or lead.lower()=="stop" or terms.lower()=="stop" or not terms or not lead):
        return "invalid","",""
    if parse(terms,True)[0]!="search":return "invalid","",""
    return "search",lead,terms


def queries(s):
    for t in TASKS:
        for i in range(len(phases(t,s))):yield t,i


def key(s,tag,record):
    spec=dict(program=sha(HERE/"news_writer.py"),stage=s,source=sha(LIB),periods=sha(MARK),seed=SEED,
              model=REVISION,system=digest(SYSTEM),temperature=0,top_p=1,tokens=LIMIT,policy=tag,weights=record)
    return spec


def newrow(t,s,i,tag,code,text):
    status,topic,q=decode(text)
    z=data(t,s)
    return dict(task=t,stage=s,id=str(z["ids"][i]),i=i,tag=tag,status=status,
                topic=topic,q=q,raw=text,key=code,cut=int(z["times"][i]),end=int(z["end"][i]))


def fetch_rows(path,s,tag,record):
    loaded=read(path)
    assert loaded["spec"]==key(s,tag,record)
    results=[]
    for (t,i),r in zip(queries(s),loaded["leads"],strict=True):
        assert r==newrow(t,s,i,tag,r["key"],r["raw"])
        results.append(r)
    return results


def write(model,s,tag,file,prior=(),signature=None):
    if file.exists():return fetch_rows(file,s,tag,signature)
    start=monotonic()
    codes=list(queries(s))
    jobs=[(prompt(t,s,i,[rows[idx]["raw"] for rows in prior]),0)for idx,(t,i) in enumerate(codes)]
    answers=model.run(s+" "+tag,jobs)
    results=[newrow(t,s,i,tag,k,text)for (t,i),(k,text) in zip(codes,answers,strict=True)]
    publish(file,dict(spec=key(s,tag,signature),utc=utc(),seconds=monotonic()-start,leads=results,
                    status=dict(Counter(r["status"] for r in results))))
    return results


def cold(s,tag):
    assert tag in COLD
    assert tag==BASIC or s in EPOCHS
    return fetch_rows(LEADS/s/(tag+".json"),s,tag,None)


def generate(s,device):
    root=LEADS/s
    end=root/"complete.json"
    chain=COLD if s in EPOCHS else COLD[:1]
    if end.exists():
        assert read(end)["hashes"]=={a:sha(root/(a+".json"))for a in chain}
        return [len(cold(s,a))for a in chain]
    check();corpus()
    assert not SEAL.exists()
    if s=="later":assert PLAN.exists()
    if s in EPOCHS:assert not PLAN.exists()
    t0=monotonic()
    db=root/"questions.sqlite"
    # ustc physical 0/1, logical 2/3. Both checks occur before the shared loader touches CUDA.
    hardware(device)
    llm=Model(db,device)
    loaded=[]
    try:
        for tag in chain:loaded.append(write(llm,s,tag,root/(tag+".json"),loaded))
    finally:llm.close()
    with sqlite3.connect(db.as_uri()+"?mode=ro",uri=True) as c:
        costs=c.execute("select count(*),sum(tokens),sum(generated),sum(generated>=48) from replies").fetchone()
    hashes={a:sha(root/(a+".json"))for a in chain}
    publish(end,dict(hashes=hashes,utc=utc(),costs=costs,device=llm.device,seconds=monotonic()-t0))
    return [dict(Counter(r["status"]for r in v)) for v in loaded]


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("stage",choices=PERIODS)
    cli.add_argument("--physical",type=int,choices=(0,1),required=True)
    args=cli.parse_args()
    root=LEADS/args.stage
    root.mkdir(exist_ok=True,parents=True)
    with (root/"write.lock").open("a+")as handle:
        flock(handle,LOCK_EX|LOCK_NB)
        print(generate(args.stage,args.physical))
