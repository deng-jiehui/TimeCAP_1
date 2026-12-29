"""Separate chronological ablation on the second *training* segment. No evaluation outcomes."""
from news_backfill import *
from release_config import weekly_reports
from pypdf import PdfReader
from io import BytesIO
import gzip,logging

CACHE_DOCS=LOCAL/"archive.json.gz"
DOC_RECEIPT=FOLLOWUP/"documents.json"
PUBLISHED={
    "international":"https://www.bea.gov/news/2019/us-international-trade-goods-and-services-january-2019",
    "employment":"https://www.bls.gov/news.release/archives/empsit_04052019.htm",
    "barriers":"https://ustr.gov/about-us/policy-offices/press-office/press-releases/2019/march/ustr-releases-2019-national-trade"}


def timestamp(doc,day):
    # Publication and edition are different. A PDF may be produced before or after a release.
    stamps=[]
    for key in ("/CreationDate","/ModDate"):
        v=str(doc.metadata[key])
        assert re.match(r"D:20\d{6}",v)
        d=datetime.strptime(v[2:10],"%Y%m%d").replace(tzinfo=timezone.utc)
        stamps.append(int(d.timestamp()))
    assert stamps[0]<=stamps[1]
    return max(dated(day),*stamps)+36*CLOCK,stamps


def released():
    manifest_=capture()
    for k,checksum in manifest_["sums"].items():
        day,issuer,title,url=PAGES_TO_CHECK[k]
        assert checksum==sha(LOCAL/(k+".json")) and manifest_["spec"]["calendar"][k]
        with patch.object(download,"RAW",LOCAL):buf,ref=download.payload(k)
        pdf=PdfReader(BytesIO(buf))
        assert ref["url"]==url
        at,stamps=timestamp(pdf,day)
        first=simplify(pdf.pages[0].extract_text()).casefold()
        if k=="barriers":
            assert "2019 national trade estimate report" in first and "foreign trade barriers" in first
        else:assert issue(day).casefold()in first[:210] and "embargo" in first[:150]
        print(utc(),issuer,stamp(at),len(pdf.pages),flush=True)
        text=pdftext(pdf)
        assert len(text)>4000
        yield card(issuer+" publication","news",at,url,title,text,text[:1400],
              evidence=(ref["sha256"],day,*stamps,PUBLISHED[k]))


def editions_():
    # Separate the published weekly issue from a derived record containing two different issues.
    # Never attach a date from one document to the combined text.
    instants={v["cut"] for v in historical_queries()}
    for day,doc in sorted(weekly_reports().items()):
        if not any(0<=cut-doc["ts"]<TTL_DAYS*DAY for cut in instants):continue
        assert issue(day)in doc["body"][:250]and doc["ts"]>dated(day)+4*DAY
        yield card("FluView original","news",doc["ts"],doc["url"],doc["headline"],
              doc["body"],doc["body"][:1400],evidence=(doc["uid"],doc["content"],day))


def check_source():
    note=read(DOC_RECEIPT)
    assert note["source"]==sha(RECEIVED) and note["prior"]==sha(LIB) and note["code"]==sha(Path(__file__))
    assert note["blob"]==sha(CACHE_DOCS)
    for k,h in note["files"].items():assert sha(FOLLOWUP/(k+".csv"))==h
    return note


@lru_cache(maxsize=1)
def volume():
    check_source()
    return json.loads(gzip.decompress(CACHE_DOCS.read_bytes()))


def prepare_volume():
    if DOC_RECEIPT.exists():return check_source()
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    start=monotonic()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(EMB,local_files_only=True)
    records=list(editions_())+list(released())
    rows=[];coverage=[];used=set();calendar={}
    known={v["uid"]:v for v in records}
    assert len(known)==len(records)
    for t,i in queries(CHANNEL):
        z=data(t,CHANNEL)
        item=str(z["ids"][i]);ts=int(z["times"][i]);end=int(z["end"][i])
        old=all_keys(t,CHANNEL,i)
        texts=[full(k)for k in old if readable(full(k))]
        old_content={v["content"]for v in texts}
        extra=[]
        for d in records:
            if 0<=ts-d["ts"]<TTL_DAYS*DAY and d["content"]not in old_content:
                assert valid(d,PLACES[t],ts,end)
                extra.append(d["uid"])
                old_content.add(d["content"])
        assert not set(extra)&set(old)
        used.update(extra)
        calendar[item]=extra
        coverage.append(dict(id=item,task=t,cut=ts,old=len(old),before=len(texts),
              added=len(extra),after=len(texts)+len(extra),new_articles=extra))
    assert len(calendar)==len(coverage)==107
    books={k:known[k]for k in sorted(used)}
    sections_={}
    for d in records:
        k=d["uid"]
        if k in used:
            # Avoid tokenizer sequence warnings. Only individual sections will enter the embedding model.
            sections_[k]=[(a,b)for a,b,_ in sections(tok,d["body"])]
        rows.append(dict(article=k,title=d["headline"],publisher=d["source"],url=d["url"],available=stamp(d["ts"]),
               chars=len(d["body"]),content=d["content"],new=k in used,sections=len(sections_.get(k,())),
               times=sum(k in v for v in calendar.values())))
    blob=seal(dict(catalogue=books,calendar=calendar,sections=sections_),CACHE_DOCS)
    files={k:table(FOLLOWUP/(k+".csv"),rows_)for k,rows_ in (("issues",rows),("coverage",coverage))}
    publish(DOC_RECEIPT,dict(blob=blob,source=sha(RECEIVED),prior=sha(LIB),code=sha(Path(__file__)),
               files=files,utc=utc(),seconds=monotonic()-start,articles=len(books),
               sections=sum(map(len,sections_.values())),origins=sum(bool(k)for k in calendar.values()),
               rule="Second training segment only. Admit all recovered full editions for 14 days after "
                   "conservative availability and remove exact duplicates already visible as text."))
    return check_source()


if __name__=="__main__":
    print(prepare_volume())
