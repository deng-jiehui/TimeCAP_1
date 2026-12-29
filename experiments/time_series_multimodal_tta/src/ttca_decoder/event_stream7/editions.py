"""Issue-date and edition audit for the historical weekly releases in CDC Stacks."""
from records import *
from download import DOWNLOADS,RAW,save,items,path,payload
from email.utils import parsedate_to_datetime
from time import sleep
from io import BytesIO
import unicodedata,requests,logging
from collections import Counter
from bs4 import BeautifulSoup
from pypdf import PdfReader

STACKS=DOWNLOADS/"editions.json"
INDEX=HERE/"stacks_ids.json"
logging.getLogger("pypdf").setLevel(logging.ERROR)


def obtain(s,key,url,head):
    file=RAW/key
    note=RAW/(key+".json")
    if not note.exists():
        sleep(.8)
        response=s.get(url,timeout=(9,45),allow_redirects=False)
        response.raise_for_status()
        if head not in response.content[:700].lower() or len(response.content)>24*1024**2:raise ValueError("format")
        save(file,response.content)
        publish(note,dict(url=url,sha256=sha(file),utc=utc()))
    assert read(note)["url"]==url and sha(file)==read(note)["sha256"]
    return file.read_bytes()


def issue(day):
    dt=datetime.fromisoformat(day)
    return dt.strftime("%B %d, %Y").replace(" 0"," ")


def simplify(s):
    return re.sub(r"\s+"," ",unicodedata.normalize("NFKC",s)).strip()


def content(pdf):
    return "\n".join(simplify(p.extract_text() or "") for p in pdf.pages)


def check(s,day,idx):
    assert idx.isdigit()
    root="https://stacks.cdc.gov/view/cdc/"+idx
    name="cdc_"+idx
    meta=obtain(s,name+".html",root,b"html")
    tags={k.get("name"):k.get("content","") for k in BeautifulSoup(meta,"lxml").select("meta")}
    title=simplify(tags.get("citation_title",""))
    if "fluview" not in title.lower() or issue(day) not in title:return "other",{}
    published=datetime.strptime(tags["citation_publication_date"],"%B %d, %Y").replace(tzinfo=timezone.utc)
    ts=int(published.timestamp())+36*CLOCK
    if ts-dated(day)>28*DAY:return "late_issue",{}
    file=name+"_DS1.pdf"
    url=root+"/"+file
    raw=obtain(s,file,url,b"%pdf-")
    doc=PdfReader(BytesIO(raw))
    stamps=[]
    for label in ("/CreationDate","/ModDate"):
        if label in doc.metadata:
            match=re.match(r"D:(\d{8})",str(doc.metadata[label]))
            if not match:return "no_timestamp",{}
            printed=datetime.strptime(match[1],"%Y%m%d").replace(tzinfo=timezone.utc)
            stamps.append(int(printed.timestamp())+36*CLOCK)
    if not stamps:return "unknown_edition",{}
    ts=max(ts,*stamps)
    if not 4*DAY<ts-dated(day)<=28*DAY:return "late_edition",{}
    first=simplify(doc.pages[0].extract_text() or "")
    if issue(day) not in first[:330] or "nfluenza" not in first[:300]:return "title_mismatch",{}
    if len(first.split())<65:return "short",{}
    return "ok",dict(url=url,ts=ts,title=title,sha256=sha(RAW/file),filename=file,
             citation=sha(RAW/(name+".html")),metadata=stamps)


def recover():
    if STACKS.exists():return
    st=monotonic()
    results,valid={},{}
    with requests.Session() as s:
        for day,options in sorted(read(INDEX).items()):
            for idx in sorted(options,key=int):
                try:
                    status,data=check(s,day,idx)
                except requests.HTTPError as e:
                    status=str(e.response.status_code)
                except (requests.RequestException,KeyError,ValueError) as e:
                    status=type(e).__name__
                results[day+"/"+idx]=status
                if status=="ok":
                    valid[day]=data
                    break
                if status in ("403","429"):break
            print(utc(),day,status,len(valid),flush=True)
            if status in ("403","429"):break
    publish(STACKS,dict(code=sha(Path(__file__)),index=sha(INDEX),kept=valid,results=results,
            counts=dict(Counter(results.values())),utc=utc(),seconds=monotonic()-st))


def weekly():
    for key,_,_,_ in items("weekly"):
        day=key[-10:]
        if not path(key).is_file():continue
        raw,ref=payload(key)
        if not ref["modified"]:continue
        ts=int(parsedate_to_datetime(ref["modified"]).timestamp())+CLOCK
        if not 4*DAY<ts-dated(day)<=28*DAY:continue
        text=simplify(BeautifulSoup(raw,"lxml").get_text(" "))
        if issue(day) in text[:200]:
            yield day,ts,ref["url"],text,ref["sha256"]
    for day,ref in read(STACKS)["kept"].items():
        f=RAW/ref["filename"]
        assert sha(f)==ref["sha256"]
        text=content(PdfReader(str(f)))
        yield day,ref["ts"],ref["url"],text,ref["sha256"]


if __name__=="__main__":recover()
