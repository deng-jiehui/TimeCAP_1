"""Same catalogue for all routes. No outcome-dependent entity or keyword selection."""
from change_cases import *
from collect_more import ATTACH,material
from earlier_news import COMPANY
from inventory import seal
from passages import readable,sections
from embed import EMB

INDEX_NOTE=DEST/"eligible/complete.json"
SAVED=STORE/"reference.json.gz"
BOJ="Monetary policy remarks"


def supplement():
    for k,dt,name,token in (("walmart","2019-05-16","Walmart Q1 results","May 16, 2019"),
            ("cisco","2019-05-15","Cisco Q3 results","May 15, 2019"),
            ("diet","2019-05-09","Bank of Japan statement to the Diet","May 9, 2019"),
            ("opinion","2019-05-10","Bank of Japan summary of monetary policy opinions","May 10, 2019")):
        data,meta=material(k)
        corporate=not isinstance(data,str)
        body=surface(data.select_one("article,main").get_text(" ",strip=True)) if corporate else data
        assert token in body[:520] and len(body)>3200 and not re.search(r"\b202[3-9]\b",body)
        assert not any(d["url"]==meta["url"] for d in bank()[1].values())
        title=("US corporate earnings release " if corporate else "")+name
        yield card(COMPANY if corporate else BOJ,"news",dated(dt)+36*CLOCK,meta["url"],title,body,body[:1200],
                   evidence=(dt,meta["sha256"]))


def references():
    return dict(code=sha(Path(__file__)),audit=sha(WORKSHOP),extra=sha(ATTACH),preflight=sha(PREFLIGHT))


def save_catalog():
    if not INDEX_NOTE.exists():
        start=monotonic()
        inventory()
        other=list(supplement())
        groups={}
        docs={}
        urls=[]
        counts=Counter()
        for t in TASKS:
            z=clock(t)
            groups[t]={}
            for p in PERIODS:
                for i in index(t,p):
                    cut=int(z["times"][i])
                    batch=list(collection(t,i))
                    # Exchange and agency coverage tags are independent of the score or analyst's query.
                    batch+=[d for d in other if t.startswith("finance") and 0<=cut-d["ts"]<14*DAY]
                    assert len({d["content"] for d in batch})==len(batch)
                    batch.sort(key=lambda d:(d["ts"],d["uid"]),reverse=True)
                    groups[t][str(i)]=[d["uid"] for d in batch]
                    for d in batch:
                        assert valid(d,PLACES[t],cut,z["end"][i])
                        if d["source"] in (*EXT,BOJ):
                            counts[p+"_"+d["source"]]+=1
                            docs[d["uid"]]=d
                            urls.append(dict(task=t,id=z["ids"][i],phase=p,source=d["source"],
                                           uid=d["uid"],url=d["url"],when=d["ts"],cut=cut))
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(EMB,local_files_only=True)
        ranges={k:[(a,b) for a,b,_ in sections(tok,d["body"])] for k,d in docs.items() if readable(d)}
        data=seal(dict(groups=groups,docs=docs,intervals=ranges),SAVED)
        publish(INDEX_NOTE,dict(inputs=references(),data=data,uses=table(DEST/"eligible/uses.csv",urls),
            n=len(docs),texts=len(ranges),sections=sum(map(len,ranges.values())),by_group=dict(counts),
            seconds=monotonic()-start,utc=utc()))
    return read(INDEX_NOTE)


@lru_cache(maxsize=1)
def catalogue():
    note=read(INDEX_NOTE)
    assert note["inputs"]==references() and note["data"]==sha(SAVED)
    assert note["uses"]==sha(DEST/"eligible/uses.csv")
    return json.loads(gzip.decompress(SAVED.read_bytes()))


def finding(key):
    store=catalogue()["docs"]
    return store[key] if key in store else all_doc(key)


def choices(t,i):return catalogue()["groups"][t][str(i)]


def headings(t,i):
    # Public metadata only. No hidden station values, outcomes, body extracts or action templates.
    z=clock(t)
    metadata=set()
    for k in choices(t,i):
        d=finding(k)
        assert valid(d,PLACES[t],z["times"][i],z["end"][i])
        label=kind(d).replace("future release","issued forecast")
        desc=d["source"]+" ("+label+")"
        if d["source"] in (COMPANY,BOJ,NOTICE):desc+=" "+d["headline"]
        metadata.add(desc)
    return " | ".join(sorted(metadata))


if __name__=="__main__":
    note=save_catalog()
    print(note["by_group"],note["n"],note["texts"],note["sections"])
    print(sum(bool(headings(t,i)) for t in TASKS for i in index(t,"forward")))
