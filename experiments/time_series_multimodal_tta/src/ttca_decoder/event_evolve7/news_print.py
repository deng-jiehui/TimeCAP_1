"""Append verified original issues to the still-unseen later pool, never mutate prior catalogues."""
from news_vectors import *
import news_writer
from urllib.parse import urljoin

MMWR=EXTERNAL/"mmwr"
STORED=MMWR/"confirmed.json.gz"
EXTRA_NOTE=LIB.parent/"editions_confirmed.json"
PDF_LINK=re.compile(r"/mmwr/volumes/\d+/wr/pdfs/(mm\d{4}a\d+)-H\.pdf$",re.I)


def originals():
    captured(read(ACQUIRED))
    links={}
    for k,row in read(ACQUIRED)["pages"].items():
        if row["issuer"]!="CDC" or not (SOURCE/k).is_file():continue
        if not re.search(r"influenza|pneumon|respiratory",row["text"],re.I):continue
        dom=BeautifulSoup((SOURCE/k).read_bytes(),"lxml")
        for anchor in dom.select("a[href]"):
            link=urljoin(row["url"],anchor["href"])
            tag=PDF_LINK.search(link)
            if tag and urlparse(link).hostname=="www.cdc.gov" and row["url"].lower().endswith(tag[1].lower()+".htm"):
                links[tag[1]]=(link,k)
    return links


def recover():
    if EXTRA_NOTE.exists():return
    start=monotonic()
    assert not PLAN.exists() and not (LEADS/"later").exists()
    MMWR.mkdir(exist_ok=True,parents=True)
    inventory={}
    audit={}
    with requests.Session() as ses,patch.object(download,"RAW",MMWR):
        for k,(url,source) in originals().items():
            if not (MMWR/(k+".json")).exists():sleep(1.25)
            state=download.collect(ses,k,url,{},b"%PDF")
            audit[k]=state
            print(utc(),k,state,flush=True)
            if state=="429":break
            if state!="ok":continue
            b,r=download.payload(k)
            pdf=PdfReader(BytesIO(b))
            text=pdftext(pdf)
            origin=read(ACQUIRED)["pages"][source]
            issued=publishers.dated(text[:1100])
            if origin["ts"] not in issued or "MMWR" not in text[:1000]:
                audit[k]="issue mismatch"
                continue
            # The press prepares PDFs *before* issue. Require the printed date to agree with the
            # separate archive record and both embedded edition dates to be on or before issue.
            dates=[re.match(r"D:(20\d{6})",str((pdf.metadata or {}).get(tag,""))) for tag in ("/CreationDate","/ModDate")]
            if not all(dates):
                audit[k]="undated"
                continue
            made=[datetime.strptime(v[1],"%Y%m%d").replace(tzinfo=timezone.utc).timestamp() for v in dates]
            if made[0]>made[1] or made[1]>origin["ts"]-36*CLOCK:
                audit[k]="revised edition"
                continue
            name=origin["text"]
            title=" ".join(name.split()[:18])
            if not re.search(r"influenza|pneumon|respiratory",text[:2400],re.I):
                audit[k]="subject mismatch"
                continue
            available_at=origin["ts"]
            d=card("CDC original issue","news",available_at,url,title,text,text[:1500],evidence=[r["sha256"],source])
            inventory[d["uid"]]=d
    calendar={}
    proof=[]
    for t,i in queries("later"):
        z=data(t,"later")
        cut=int(z["times"][i])
        new=[k for k,d in inventory.items()if t.startswith("health") and 0<=cut-d["ts"]<14*DAY]
        old=available(t,"later",i)
        assert not set(old)&set(new)
        calendar[str(z["ids"][i])]=new
        proof.append(dict(task=t,id=z["ids"][i],cutoff=cut,before=len(old),after=len(old)+len(new),
                found=int(bool(old or new)),news=int(bool(new or any(readable(article(k))for k in old)))))
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(EMB,local_files_only=True)
    bounds={k:[(a,b)for a,b,_ in sections(tok,item["body"])]for k,item in inventory.items()}
    blob=seal(dict(calendar=calendar,add=inventory,bounds=bounds),STORED)
    publish(EXTRA_NOTE,dict(code=sha(Path(__file__)),parent=sha(LIB),editions=audit,blob=blob,docs=len(inventory),
        clocks={k:dict(available=v["ts"],url=v["url"],source=v["evidence"])for k,v in inventory.items()},
        covered=sum(a["found"]for a in proof),news=sum(a["news"]for a in proof),
        coverage=table(EXTRA_NOTE.parent/"coverage_confirmed.csv",proof),utc=utc(),seconds=monotonic()-start))


@lru_cache(maxsize=1)
def extra_docs():
    note=read(EXTRA_NOTE)
    assert note["parent"]==sha(LIB) and note["code"]==sha(Path(__file__)) and sha(STORED)==note["blob"]
    assert sha(EXTRA_NOTE.parent/"coverage_confirmed.csv")==note["coverage"]
    return json.loads(gzip.decompress(STORED.read_bytes()))


def all_keys(t,s,i):
    old=available(t,s,i)
    if s!="later":return old
    z=data(t,s)
    more=extra_docs()["calendar"][str(z["ids"][i])]
    for k in more:assert valid(full(k),PLACES[t],z["times"][i],z["end"][i])
    return sorted(old+more,key=lambda h:full(h)["ts"],reverse=True)


def full(k):return extra_docs()["add"].get(k) or article(k)


def spans(k):
    more=extra_docs()
    if k in more["bounds"]:
        return [(a,b,full(k)["body"][a:b])for a,b in more["bounds"][k]]
    return chunks(k)


@contextmanager
def updated():
    with patch.multiple(news_writer,article=full,available=all_keys):yield


def new_items(*_):
    for k,d in sorted(extra_docs()["add"].items()):
        yield semantic(d)
        yield clean(d["headline"])
        for a,b,text in spans(k):yield text


if __name__=="__main__":
    recover()
    print(read(EXTRA_NOTE)["covered"],read(EXTRA_NOTE)["docs"],read(EXTRA_NOTE)["editions"])
