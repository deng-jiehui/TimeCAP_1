"""Check individual CDC article PDFs against the registered title, printed date and file edition."""
from datetime import datetime,timezone
from pathlib import Path
from collections import Counter
from hashlib import sha256
from time import monotonic,sleep
import logging
import re
from free_config import CACHE,HISTORY,sha,read,publish,utc,DAY
from publishers import PdfReader,Unavailable,dated,MONTH
from inputs import clean
from weekly import PRINT,PLAN,candidate

DIRECTORY=CACHE/"indexed_v1"/("print_"+sha(Path(__file__))[:16])


def extract(r,item,old):
    f=CACHE/item["key"]
    meta=read(f.with_suffix(".json"))
    assert meta["source"]==item["url"] and sha(f)==meta["sha256"]
    with f.open("rb") as fp:
        if fp.read(5)!=b"%PDF-":
            raise Unavailable("bad_pdf")
    pdf=PdfReader(f,strict=False)
    clock=[]
    for key in ("/CreationDate","/ModDate"):
        field=(pdf.metadata or {}).get(key,"")
        if not field:
            continue
        m=re.match(r"D:(20\d{6})",str(field))
        if not m:
            raise Unavailable("invalid_pdf_date")
        dt=datetime.strptime(m[1],"%Y%m%d").replace(tzinfo=timezone.utc)
        clock.append(int(dt.timestamp())+36*3600)
    if not clock:
        raise Unavailable("undated_file")
    if max(clock)>r["ts"]+2*DAY:
        raise Unavailable("later_revision")
    pages=[clean(page.extract_text() or "") for page in pdf.pages]
    if not pages or any(not text for text in pages):
        raise Unavailable("unreadable_page")
    # PDF kerning occasionally inserts spaces in the running head (e.g. Februar y).
    header=pages[0][:240]
    for name in re.findall("[A-Za-z]{3,}",MONTH):
        header=re.sub(r"\s*".join(name),name,header,flags=re.I)
    issue=dated(header)
    if not issue or abs(issue[0]-r["ts"])>2*DAY:
        raise Unavailable("different_issue_date")
    title=old["text"].removeprefix("CDC MMWR").strip().split()
    for j in range(len(title)//2,0,-1):
        if title[:j]==title[-j:]:
            title=title[:j]
            break
    title=" ".join(title)
    words=lambda s:set(re.findall(r"[a-z]{4,}",s.lower()))
    terms=words(title)-words("weekly report morbidity mortality")
    body=" ".join(pages)
    if terms and not terms.intersection(words(body)):
        raise Unavailable("different_subject")
    return dict(uid=r["uid"],ts=max(r["ts"],issue[0],*clock),issuer=r["issuer"],stream=old["stream"],
                body=body,title="CDC MMWR "+title,url=meta["resolved"],sha256=sha(f),
                content=sha256(body.encode()).hexdigest(),evidence="official_pdf",edition=issue[0],
                updates=clock,canonical=True,pages=len(pages))


def parse_edition(r,item,old):
    path=DIRECTORY/(item["key"]+".json")
    if path.exists():
        q=read(path)
        assert q["key"]==r["key"] and q["download"]==sha(CACHE/item["key"])
        return q
    try:
        doc=extract(r,item,old)
        status="verified"
    except Unavailable as exc:
        doc,status=None,str(exc)
    except Exception as exc:
        if isinstance(exc,AssertionError):
            raise
        doc,status=None,"parse_"+type(exc).__name__
    out=dict(row=doc,status=status,key=r["key"],download=sha(CACHE/item["key"]))
    publish(path,out)
    return out


def warm():
    # Process files as the single-host downloader commits them. Final build only uses signed entries.
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    items={}
    docs={r["uid"]:r for r in read(HISTORY/"index/docs.json")}
    for r in read(PLAN)["requests"]:
        if r["issuer"]!="CDC":
            continue
        url=candidate(r)
        if url:
            items[sha256(url.encode()).hexdigest()]=(r,url)
    counts=Counter()
    start=monotonic()
    while items and monotonic()-start<1400:
        done=PRINT.exists()
        for key,(r,url) in list(items.items()):
            if not (CACHE/(key+".json")).exists():
                continue
            res=parse_edition(r,dict(key=key,url=url),docs[r["uid"]])
            del items[key]
            counts[res["status"]]+=1
            if sum(counts.values())%40==0:
                print(utc(),sum(counts.values()),dict(counts),flush=True)
        if done:
            break
        sleep(4)
    print(utc(),"PDF",dict(counts),flush=True)


if __name__=="__main__":
    warm()
