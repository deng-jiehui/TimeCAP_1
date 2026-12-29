"""One as-of catalogue, including consecutive local bulletins and full news texts for any query."""
from news_health import *
from hashlib import sha256
from contextlib import contextmanager
import gzip,editions

LIB=RUN/"news/complete.json"
FILE=EXTERNAL/"corpus.json.gz"
EXTRA=("Official situation report","Influenza surveillance report","Regional respiratory update")
WHO="Official situation report"
LOCAL_TYPES={"discussion":"Forecast office discussion","NOW":"Local near-term bulletin",
             "HWO":"Hazardous weather outlook","LSR":"Local storm report"}


def pdf_available(doc,origin):
    dates=[]
    for key in ("/CreationDate","/ModDate"):
        stamp_=str((doc.metadata or {}).get(key,""))
        r=re.match(r"D:(20\d{6})",stamp_)
        if not r:return None
        dt=datetime.strptime(r[1],"%Y%m%d").replace(tzinfo=timezone.utc)
        dates.append(int(dt.timestamp()))
    if min(dates)<origin-DAY or max(dates)>origin+21*DAY:return None
    # Cover the entire printed local day and any location up to UTC-12.
    return max(*dates,origin)+36*CLOCK


def pdftext(doc):
    return simplify("\n".join(x.extract_text() or "" for x in doc.pages))


def extra_press(counts):
    book=captured(read(ACQUIRED))
    with patch.object(publishers,"CACHE",SOURCE):
        for key,page in book["pages"].items():
            if book["status"][key]!="ok":continue
            try:parsed=publishers.unpack(page,page,page)
            except publishers.Unavailable as e:
                counts[page["issuer"]+" "+str(e)]+=1
                continue
            if parsed["issuer"] in ("CDC","WHO"):continue
            counts[page["issuer"]+" official"]+=1
            yield card(parsed["issuer"]+" publication","news",parsed["ts"],parsed["url"],parsed["title"],
                   parsed["body"],parsed["body"][:1500],evidence=(parsed["uid"],parsed["sha256"]))
    with patch.object(download,"RAW",SOURCE):
        b,r=download.payload("governor")
        pdf=PdfReader(BytesIO(b))
        body=pdftext(pdf)
        assert "March 2, 2020" in body[:90] and "Bank of Japan" in body[:100]
        ts=pdf_available(pdf,dated("2020-03-02"))
        if ts:
            yield card("BOJ governor","news",ts,r["url"],"Bank of Japan statement by the Governor",body,body[:1500],
                 evidence=(r["sha256"],))
    # Dynamic WHO HTML has no trustworthy original version. Use PDFs with printed date and edition stamps.
    assert read(EDITION)["code"]==sha(HERE/"news_editions.py")
    for key,v in read(EDITION)["items"].items():
        if v["status"]!="ok" or not key.startswith("international_"):continue
        assert v["record"]==sha(PAGES/(key+".json"))
        with patch.object(download,"RAW",PAGES):b,r=download.payload(key)
        pdf=PdfReader(BytesIO(b))
        day=int(key.split("_")[-1])
        first=simplify(pdf.pages[0].extract_text())
        ts=pdf_available(pdf,dated(f"2020-03-{day:02d}"))
        if (not ts or not re.search(r"\b0?"+str(day)+r"\s+March\s+2020",first[:300],re.I)
                or str(day+40) not in first[:300]):
            counts["ambiguous situation report"]+=1
            continue
        body=pdftext(pdf)
        assert "COVID-19" in first[:250]
        yield card(WHO,"news",ts,r["url"],f"WHO coronavirus disease COVID-19 situation report {day+40}",
                   body,body[:1500],evidence=(r["sha256"],day))
        counts["situation report"]+=1


def weekly_texts(counts):
    with patch.object(download,"RAW",SOURCE):
        for k in read(ACQUIRED)["extra"]:
            if not k.startswith("weekly_") or not (SOURCE/(k+".json")).exists():continue
            b,ref=download.payload(k)
            day=k[7:]
            ts=int(parsedate_to_datetime(ref["modified"]).timestamp())+CLOCK if ref["modified"] else 0
            body=simplify(BeautifulSoup(b,"lxml").get_text(" "))
            if not 4*DAY<ts-dated(day)<=28*DAY or issue(day) not in body[:160]:
                counts["weekly edition rejected"]+=1
                continue
            yield card(EXTRA[1],"news",ts,ref["url"],"CDC influenza surveillance week ending "+day,body,
                      body[:1400],evidence=(day,ref["sha256"]))
    health=read(CLINIC)
    assert health["agent"]==sha(HERE/"news_health.py")
    for k,v in health["data"].items():
        if v["result"]!="ok":continue
        assert v["proof"]==sha(REPORTS/(k+".json"))
        with patch.object(download,"RAW",REPORTS):b,ref=download.payload(k)
        pdf=PdfReader(BytesIO(b))
        week=int(k[-2:])
        base=dated(str(date.fromisocalendar(2017,week,6)))
        text=pdftext(pdf)
        ts=pdf_available(pdf,base)
        if (not ts or ts<base+DAY or not re.search(r"\bEW\s*"+str(week)+r"\b",text[:260])
              or not re.search("United States|Estados Unidos",text,re.I)):
            counts["regional edition rejected"]+=1
            continue
        yield card(EXTRA[2],"news",ts,ref["url"],f"PAHO respiratory virus and influenza report 2017 EW {week}",
                 text,text[:1450],evidence=(ref["sha256"],week))


def pool_archive():
    assert sha(RAW)==read(LOCAL)["sha256"]
    bounds={t:[(min(data(t,s)["times"])-14*DAY,max(data(t,s)["times"]))for s in PERIODS]for t in TASKS}
    rows=defaultdict(list)
    with RAW.open() as f:
        for line in f:
            d=json.loads(line)
            if d["stream"]=="active":continue  # avoid inferring live warning status from publication alone
            for t,periods in bounds.items():
                if not any(a<=d["ts"]<=b for a,b in periods) or not relevance(t,d):continue
                assert sha256(d["body"].encode()).hexdigest()==d["content"]
                rows[t].append(d)
    for vals in rows.values():vals.sort(key=lambda d:d["ts"],reverse=True)
    return rows


def weather_docs(t,rows,cut):
    # All distinct local discussions within the last 12h, not just those with a predefined edit verb.
    for d in rows:
        if d["stream"] not in LOCAL_TYPES or not 0<=cut-d["ts"]<12*CLOCK:continue
        assert relevance(t,d)
        yield card(LOCAL_TYPES[d["stream"]],"bulletin",d["ts"],d["url"],d["title"],d["body"],
                  d["body"][:1400],scope=PLACES[t],evidence=(d["uid"],d["sha256"]))


def late_text(t,rows,cut):
    for d in rows:
        if not 0<=cut-d["ts"]<14*DAY or d["stream"] in LOCAL_TYPES:continue
        title=d["title"]
        yield card("Press archive" if d["issuer"]=="PRESS" else d["issuer"]+" public","news",d["ts"],d["url"],
                   title,d["body"],d["body"][:1400],evidence=(d["uid"],d["sha256"]))


@contextmanager
def late_weather():
    # Keep the full matrix for each city. Partial special-observation coverage is not silently substituted.
    airwire.wire.cache_clear()
    def providers(_):
        yield from (q for q in dated_files() if q[0] in ("PFM","SPS"))
    try:
        with patch.object(download,"RAW",SOURCE),patch.object(airwire,"items",providers):yield
    finally:airwire.wire.cache_clear()


def original(t,s,i,cut):
    if s=="practice":return [finding(k) for k in choices(t,i)]
    assert s in EPOCHS
    items=[doc(k) for k in listing(t,i)]
    items.extend(releases_at(t,i))
    if PLACES[t]:
        meter=measure(t,i,24)
        if meter:items.append(meter)
    if t.startswith("finance"):
        added=[x for x in compile_news() if x["source"]!=CURVE and 0<=cut-x["ts"]<14*DAY]
        replaced={x["evidence"][0]for x in added if x["source"]==NOTICE}
        items=[d for d in items if d["url"] not in replaced]+added
    return items


def dedup(items,t,cut,end):
    seen=set()
    for d in sorted(items,key=lambda v:(v["ts"],v["uid"]),reverse=True):
        assert valid(d,PLACES[t],cut,end)
        assert sha256(d["body"].encode()).hexdigest()==d["content"]
        key=digest("".join(d["body"].split()).lower())
        if key in seen:continue
        seen.add(key)
        yield d


def assembly():
    started=monotonic()
    check()
    assert not PLAN.exists()
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    counts=Counter()
    stationary=list(extra_press(counts))
    surveillance=list(weekly_texts(counts))
    print(utc(),"vintages",len(stationary),len(surveillance),dict(counts),flush=True)
    saved=pool_archive()
    print(utc(),"raw",dict((t,len(v))for t,v in saved.items()),flush=True)
    groups={}
    documents={}
    origins=[]
    for s in PERIODS:
        if s=="later":
            with late_weather():
                later={(t,j):list(airwire.changes(t,int(cut),int(data(t,s)["end"][j]))) for t in TASKS if PLACES[t] for j,cut in enumerate(data(t,s)["times"])}
        groups[s]={}
        for t in TASKS:
            group=[]
            z=data(t,s)
            for j,i in enumerate(phases(t,s)):
                cut,end=int(z["times"][j]),int(z["end"][j])
                if s!="later":batch=original(t,s,i,cut)
                elif PLACES[t]:
                    batch=later[t,j]
                else:
                    options=stationary if t.startswith("finance") else surveillance
                    batch=[d for d in options if 0<=cut-d["ts"]<14*DAY]+list(late_text(t,saved[t],cut))
                if PLACES[t]:batch.extend(weather_docs(t,saved[t],cut))
                batch=list(dedup(batch,t,cut,end))
                group.append([d["uid"]for d in batch])
                for d in batch:
                    if d["uid"] in documents:assert documents[d["uid"]]==d
                    documents[d["uid"]]=d
                n_text=sum(readable(d)for d in batch)
                origins.append(dict(task=t,stage=s,id=z["ids"][j],cut=cut,available=len(batch),prose=n_text,
                     has_news=int(n_text>0),multiple_news=int(n_text>1),
                     agency=int(any(d["source"]in EXTRA for d in batch))))
            groups[s][t]=group
        print(utc(),s,len(documents),flush=True)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(EMB,local_files_only=True)
    ranges={k:[(a,b) for a,b,_ in sections(tok,d["body"])] for k,d in documents.items() if readable(d)}
    blob=seal(dict(orders=groups,docs=documents,ranges=ranges),FILE)
    manifest=[dict(id=k,source=d["source"],time=d["ts"],scope=d["scope"],url=d["url"],
                title=d["headline"],kind=d["kind"],chars=len(d["body"]),sha256=d["content"],sections=len(ranges.get(k,())))
              for k,d in documents.items()]
    publish(LIB,dict(inputs=binding(),blob=blob,documents=len(documents),prose=len(ranges),sections=sum(map(len,ranges.values())),
                counts=dict(counts),directory=table(LIB.parent/"directory.csv",manifest),
                coverage=table(LIB.parent/"coverage.csv",origins),utc=utc(),seconds=monotonic()-started))


def binding():
    return dict(base=sha(MARK),parser=sha(Path(__file__)),preserved=sha(MANUAL),feeds=sha(ACQUIRED),
                source=sha(LOCAL),dated=sha(EDITION),health=sha(CLINIC))


@lru_cache(maxsize=1)
def corpus():
    meta=read(LIB)
    assert meta["inputs"]==binding() and meta["blob"]==sha(FILE)
    assert sha(LIB.parent/"directory.csv")==meta["directory"] and sha(LIB.parent/"coverage.csv")==meta["coverage"]
    return json.loads(gzip.decompress(FILE.read_bytes()))


def article(uid):return corpus()["docs"][uid]


def available(t,s,j):
    z=data(t,s)
    keys=corpus()["orders"][s][t][j]
    for k in keys:assert valid(article(k),PLACES[t],z["times"][j],z["end"][j])
    return keys


if __name__=="__main__":
    if not LIB.exists():assembly()
    print(len(corpus()["docs"]),read(LIB)["sections"])
