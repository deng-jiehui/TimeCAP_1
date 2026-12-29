"""Full-text archives and as-of exclusions. Metadata-only items are never substituted."""
from records import *
from raw_bodies import RAW,LOCAL
from download import registry,DOWNLOADS
from editions import weekly
from publishers import unpack,Unavailable
from source_scope import scope,allowed,locations
from notice_period import Dated
from time_fields import facts
from stream_base import load
from archive_search import passage
from bisect import bisect_left
from collections import Counter
import logging

REGULAR=("NOW","HWO","discussion")
HEALTH=re.compile(r"\b(?:flu|influenza|seasonal|pneumonia|respiratory|outpatient|mortality|CDC|hospitalizations?)\b",re.I)
MACRO=re.compile(r"\b(?:Fed|Federal Reserve|inflation|interest rates?|central bank|Bank of Japan|ECB|tariffs?|"
    r"trade war|economic|payrolls?|currency|dollar|yen|equities|Wall Street|stock[s]?|shares|market[s]?|"
    r"Nasdaq|earnings|bond[s]?|Nikkei|S&P|exchange|tariffs?|crude|energy prices|monetary|fiscal)\b",re.I)


def institutions(audit):
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    docs=registry()
    fetched=read(DOWNLOADS/"press.json")
    assert set(docs)==set(fetched["status"])
    for key,doc in docs.items():
        if fetched["status"][key]!="ok":continue
        assert sha((CACHE/key).with_suffix(".json"))==fetched["files"][key]
        try:
            page=unpack(doc,doc,doc)
        except Unavailable as e:
            audit[str(e)]+=1
            continue
        except (AssertionError,FileNotFoundError):
            raise
        except Exception as e:
            audit["parse_"+type(e).__name__]+=1
            continue
        audit["verified_"+page["issuer"]]+=1
        yield page


def corpus():
    audit=Counter()
    assert sha(RAW)==read(LOCAL)["sha256"]
    windows=[]
    for t in TASKS:
        times=load(t)["times"]
        windows.append((min(times[times>0])-14*DAY,max(times)))
    rows=[]
    with RAW.open() as f:
        for line in f:
            doc=json.loads(line)
            if any(a<=doc["ts"]<b for a,b in windows):rows.append(doc)
    rows.extend(institutions(audit))
    for q in rows:
        assert sha256(q["body"].encode()).hexdigest()==q["content"]
    rows.sort(key=lambda x:(x["ts"],x["uid"]))
    return rows,dict(audit)


@lru_cache(maxsize=16000)
def preview(text,question):
    return surface(passage(text,question)[0])[:1600]


def relevance(t,doc):
    stream=doc["stream"]
    if PLACES[t]:
        return stream in (*REGULAR,"active","LSR") and allowed(locations(t),scope(doc))
    if stream in (*REGULAR,"active","LSR"):return False
    if doc["issuer"]=="PRESS":
        return bool((HEALTH if t.startswith("health") else MACRO).search(doc["title"]+" "+doc["body"][:1200]))
    return doc["issuer"] in (("CDC","WHO") if t.startswith("health") else ("FED","FOMC","ECB","BOJ"))


def reports(t,z,pool,clock):
    public=[x for x in pool if relevance(t,x)]
    stamps=[x["ts"] for x in public]
    subjects=frozenset(facts(t))
    for i,(cut,end) in enumerate(zip(z["times"],z["end"],strict=True)):
        cut,end=int(cut),int(end)
        if cut<=0:continue
        local=clock.at(cut,end,subjects).local if subjects else set()
        periodic,seen,urls=set(),set(),set()
        for j in range(bisect_left(stamps,cut)-1,bisect_left(stamps,cut-14*DAY)-1,-1):
            d=public[j]
            by,stream=d["issuer"],d["stream"]
            assert d["ts"]<cut
            if stream=="active" and d["uid"] not in local:continue
            if stream in REGULAR or stream=="LSR":
                if cut-d["ts"]>DAY or (by,stream) in periodic:continue
                periodic.add((by,stream))
            if d["content"] in seen or d["url"] in urls:continue
            seen.add(d["content"])
            urls.add(d["url"])
            kind="scheduled" if stream in REGULAR else ("bulletin" if subjects else "news")
            source=by+" "+stream
            if by=="PRESS":source="Press archive"
            yield i,card(source,kind,d["ts"],d["url"],d["title"],d["body"],preview(d["body"],SPEC[t]["question"]),
                 scope=PLACES[t],evidence=[d["uid"],d["sha256"],d["evidence"]])


def extract(text):
    # Only printed reports already available at prediction time. Do not infer unpublished fields.
    s=surface(text).replace(",","")
    v=[]
    for rx in (r"No\. of specimens tested\s+(\d+)",r"No\. of positive specimens\s*\(%\)\s+(\d+)",
               r"No\. of positive specimens\s*\(%\)\s+\d+\s*\(([0-9.]+)%",
               r"Influenza A\s+\d+\s*\(([0-9.]+)%",r"Influenza B\s+\d+\s*\(([0-9.]+)%"):
        match=re.search(rx,s,re.I)
        v.append(float(match[1]) if match else np.nan)
    if np.isfinite(v[:3]).all() and v[0]>0 and abs(v[1]/v[0]*100-v[2])<.15 and max(v[:2])<=1.e7:
        return np.array(v)
    return np.full(5,np.nan)


@lru_cache(maxsize=1)
def vintage():
    data=[]
    for day,ts,link,text,key in sorted(weekly()):
        assert dated(day)+4*DAY<ts
        data.append((day,ts,link,text,key,extract(text)))
    assert len(data)==len(set(d[0] for d in data))
    return data


def health(t,z):
    if not t.startswith("health"):return
    for i,cut in enumerate(z["times"]):
        pool=[d for d in vintage() if 0<cut-d[1]<=14*DAY and dated(d[0])<cut]
        if not pool:continue
        day,ts,link,text,key,x=pool[-1]
        prior=pool[-2] if len(pool)>1 else None
        diff=x-prior[-1] if prior else np.full_like(x,np.nan)
        title="US CDC FluView weekly influenza surveillance report, week ending "+day
        signal=readouts(("tested","positive","percent positive","share A pct","share B pct"),x)
        excerpt=title+". "+signal+" "+preview(text,SPEC[t]["question"])
        yield i,card("FluView","scheduled",ts,link,title,text,excerpt,x,diff,evidence=[key]+([prior[4]] if prior else []))
