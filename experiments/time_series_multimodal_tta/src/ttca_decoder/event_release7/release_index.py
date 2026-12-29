"""Per-forecast archive with uniform budgets. Immutable additions, no changes to the prior study."""
from public_streams import *
from release_vec import formatted,semantic,activate
from later_radar import radar,RECORDS
from later_editions import DATED_FILE
from published import ISSUES
from expanded import retrieved as original
from passages import sections,readable
from embed import EMB
from records import check
from argparse import ArgumentParser
from collect_bodies import save
import json,gzip

LEDGER=RUN/"inventory"
BLOB=EXTRA_HOME/"bank"
CATALOGUE=LEDGER/"complete.json"
SECTIONS=LEDGER/"prose.json"
GROUPS=("added","wire","public","maps")
FILES=("release_config","announcements","public_streams","releases","supplement","published",
       "later_radar","later_editions","release_index","frame","windows_release")


def signature():
    return dict(issues=sha(ISSUES),tables=sha(RECEIPTS),clock=sha(DATES),base=sha(SCREEN_RELEASE),
         previous=sha(LOCK),source={n:sha(CODE/(n+".py")) for n in FILES},
         feeds={n:sha(NOTES/(n+".json")) for n in ("press","weekly","air","editions")})


def build(group):
    if group=="added":
        for t in TASKS:
            z=state(t)
            providers=airports(t,z) if t in AIR else clinical(z) if t.startswith("health") else ()
            for j,d in providers:
                if z["valid"][j]:yield t,j,d
    elif group=="wire":
        for t in TASKS:
            for j,d in conditions(t):yield t,j,d
    elif group=="public":
        yield from later_news()
    elif group=="maps":
        for t,j,d in radar():yield t,int(late(t)[j]),d
    else:raise KeyError(group)


def export(group):
    f=LEDGER/(group+".json")
    if f.exists():return
    started=monotonic()
    packets=list(build(group))
    by_kind=Counter()
    for t,i,d in packets:
        assert state(t)["valid"][i] and d["ts"]<=int(state(t)["times"][i])
        if group!="added":assert i in late(t)
        by_kind[d["kind"]]+=1
    payload=json.dumps(packets,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
    BLOB.mkdir(exist_ok=True,parents=True)
    dest=BLOB/(group+".json.gz")
    save(dest,gzip.compress(payload,mtime=0))
    publish(f,dict(signature=signature(),file=sha(dest),kind=dict(by_kind),
                   radar=sha(RECORDS) if group=="maps" else None,utc=utc(),seconds=monotonic()-started))
    print(utc(),group,dict(by_kind),flush=True)


@lru_cache(maxsize=None)
def emitted(group):
    f=LEDGER/(group+".json")
    note=read(f)
    dest=BLOB/(group+".json.gz")
    assert note["file"]==sha(dest) and note["signature"]==signature()
    if group=="maps":assert note["radar"]==sha(RECORDS)
    return json.loads(gzip.decompress(dest.read_bytes()))


@lru_cache(maxsize=1)
def pool():
    corpus={}
    groups={t:[[] for _ in state(t)["ids"]] for t in TASKS}
    for t in TASKS:
        for i in range(parts(t)[1].stop):
            g=[d for d in original(t,i,"fresh") if d["source"]!="Reported change"]
            groups[t][i].extend(g)
    for src in GROUPS:
        for t,i,d in emitted(src):
            g=groups[t][i]
            if all(e["content"]!=d["content"] for e in g):g.append(d)
    for t,orders in groups.items():
        check(orders,t,state(t))
        for recordset in orders:
            recordset.sort(key=lambda x:(x["ts"],x["uid"]),reverse=True)
            for d in recordset:
                if d["uid"] in corpus:assert corpus[d["uid"]]==d
                corpus[d["uid"]]=d
    return groups,corpus


def options(t,i,expanded=True):
    available=pool()[0][t][i]
    if not expanded:return [d for d in available if d["source"] not in EXTENSIONS]
    return available


def page(uid):
    return pool()[1][uid]


def material(new):
    groups=("wire","maps","public","added") if new else ("added",)
    docs={}
    for group in groups:
        for t,i,d in emitted(group):
            if (i in late(t))==new:docs[d["uid"]]=d
    return docs


def item_texts(name):
    new=name=="later_events"
    for key,d in sorted(material(new).items()):
        yield clean(d["headline"])
        yield semantic(d)
        if readable(d):
            assert new
            for a,b in pieces()[key]:yield d["body"][a:b]


@lru_cache(maxsize=1)
def pieces():
    return read(SECTIONS)["intervals"]


def seal():
    if CATALOGUE.exists():return
    started=monotonic()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(EMB,local_files_only=True)
    reports={}
    for uid,d in sorted(material(True).items()):
        if readable(d):reports[uid]=[(a,b) for a,b,_ in sections(tok,d["body"])]
    publish(SECTIONS,dict(intervals=reports))
    availability=[]
    for t in TASKS:
        for phase in PHASES:
            ix=locations(t,phase)
            for extended in (False,True):
                bags=[options(t,i,extended) for i in ix]
                availability.append(dict(task=t,phase=phase,extended=int(extended),n=len(ix),
                     any=sum(bool(v) for v in bags),multiple=sum(len(v)>=2 for v in bags),
                     prose=sum(any(readable(a) for a in g)for g in bags),
                     added=sum(any(d["source"] in EXTENSIONS for d in g) for g in bags),
                     records=sum(len(g) for g in bags)))
    sig=table(LEDGER/"coverage.csv",availability)
    publish(CATALOGUE,dict(groups={g:sha(LEDGER/(g+".json")) for g in GROUPS},
          coverage=sig,sections=sha(SECTIONS),signature=signature(),utc=utc(),seconds=monotonic()-started,
          bodies=len(reports),n=len(pool()[1]),kinds=dict(Counter(d["kind"] for d in pool()[1].values()))))
    print(utc(),len(pool()[1]),"total",len(reports),"later prose",flush=True)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("jobs",nargs="+",choices=(*GROUPS,"seal"))
    for g in p.parse_args().jobs:
        if g=="seal":seal()
        else:export(g)
