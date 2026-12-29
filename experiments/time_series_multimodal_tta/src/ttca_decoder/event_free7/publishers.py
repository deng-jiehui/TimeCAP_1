"""Parse dated institutional editions. Source-specific formats are confined to acquisition."""
from datetime import datetime, timezone
import re
from hashlib import sha256
from pathlib import Path
from bs4 import BeautifulSoup
from lxml.html import fromstring
from pypdf import PdfReader
from free_config import CACHE,DAY,read,sha
from inputs import clean

MONTH=r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE=re.compile(r"\b(?:"+MONTH+r"\s+\d{1,2},?\s+20\d\d|\d{1,2}\s+"+MONTH+r"\s+20\d\d|20\d\d-\d\d-\d\d)(?!\d)",re.I)
UPDATE=re.compile(r"\b(?:last (?:update[d]?|revised)|updated on|revised on|corrected on)[\s:]*("+DATE.pattern+")",re.I)
HEADINGS={"WHO":"World Health Organization","CDC":"CDC MMWR","ECB":"European Central Bank",
          "FED":"US Federal Reserve","BOJ":"Bank of Japan monetary policy"}
BAD=("requested page cannot be found","page not found","we are sorry, the page","access denied")


class Unavailable(ValueError):
    pass


def dated(text):
    result=[]
    for m in DATE.finditer(" ".join(text.split())):
        for fmt in ("%Y-%m-%d","%B %d %Y","%d %B %Y"):
            try:
                value=datetime.strptime(m[0].replace(",",""),fmt).replace(tzinfo=timezone.utc)
                result.append(int(value.timestamp())+36*3600)
                break
            except ValueError:
                continue
    return result


def cdc(text):
    # Old weekly reports include large multi-page tables, modern migrated pages carry
    # republication dates. Treat an undifferentiated later edition as unavailable.
    page=fromstring(text.decode("utf8",errors="replace"))
    meta={m.get("name") or m.get("property"):m.get("content","") for m in page.iter("meta")}
    clocks=[]
    for key in ("article:published_time","article:modified_time","dateModified","last_modified",
                "cdc:last_updated","cdc:first_published","cdc:last_published","DC.date"):
        clocks+=dated(meta.get(key,""))
    options=(page.xpath("//main") or page.xpath('//*[@id="content-main"]//*[contains(@class,"mSyndicate")]')
             or page.xpath('//*[@id="content-main"]'))
    if not options:
        raise Unavailable("no_article")
    node=options[0]
    for x in node.xpath(".//script|.//style|.//iframe|.//noscript|.//nav|.//header|.//footer|.//aside|"
                        ".//form|.//button|.//*[@id='archivedbox']|.//*[@class]"):
        junk=set(x.get("class","").split()).intersection(("socialShare","syndicateMore","breadcrumb",
                "page-share","share_container","cdc-footer","related-pages","relatedTopics",
                "page-last-reviewed","cdc-page-previous-next"))
        if not junk and x.get("id")!="archivedbox" and x.tag not in ("script","style","iframe","noscript",
                                                                      "nav","header","footer","aside","form","button"):
            continue
        if x.getparent() is not None:
            x.drop_tree()
    body=clean(" ".join(node.itertext()))
    for m in UPDATE.finditer(body):
        clocks+=dated(m[1])
    return body,dated(meta.get("Date","")) or dated(body[:540]),clocks


def html(text,agency):
    if agency=="CDC":
        return cdc(text)
    soup=BeautifulSoup(text,"lxml",from_encoding="utf8")
    def get(selector):
        q=soup.select_one(selector)
        return clean(q.get_text(" ",strip=True)) if q else ""
    def meta(key):
        q=soup.find("meta",attrs={"name":key}) or soup.find("meta",attrs={"property":key})
        return q.get("content","") if q else ""
    clocks=[]
    if agency=="WHO":
        node=soup.select_one("article") or soup.select_one(".sf-detail-body-wrapper")
        issue=dated(get(".timestamp"))
    elif agency=="FED":
        node=soup.select_one("#article") or soup.select_one("#content")
        issue=dated(get("#article")[:90] or get("#content")[:400])
        if not dated(get("#lastUpdate")):
            raise Unavailable("no_revision_date")
        clocks+=dated(get("#lastUpdate"))
    elif agency=="ECB":
        node=soup.select_one("main") or soup.select_one("article")
        issue=dated(get(".ecb-publicationDate")) or dated(meta("article:published_time")) or dated(get("main")[:100])
    else:
        raise Unavailable("unexpected_document_format")
    if not node:
        raise Unavailable("no_article")
    for field in ("article:modified_time","dateModified","last_modified"):
        clocks+=dated(meta(field))
    for x in node.select("script,style,iframe,noscript,nav,header,footer,aside,form,button,#archivedbox,"
                         ".socialShare,.syndicateMore,.breadcrumb,.page-share,.share_container,.cdc-footer,"
                         ".related-pages,.relatedTopics,.page-last-reviewed,.cdc-page-previous-next"):
        x.decompose()
    body=clean(node.get_text(" ",strip=True))
    for m in UPDATE.finditer(body):
        clocks+=dated(m[1])
    return body,issue,clocks


def pdf(path):
    doc=PdfReader(path,strict=False)
    pages=[clean(page.extract_text() or "") for page in doc.pages]
    if not pages or any(not v for v in pages):
        raise Unavailable("unreadable_page")
    clocks=[]
    for key in ("/CreationDate","/ModDate"):
        m=re.match(r"D:(20\d{6})",str((doc.metadata or {}).get(key,"")))
        if m:
            try:
                value=datetime.strptime(m[1],"%Y%m%d").replace(tzinfo=timezone.utc)
                clocks.append(int(value.timestamp())+36*3600)
            except ValueError:
                raise Unavailable("invalid_pdf_date")
    return " ".join(pages),dated(pages[0][:180]),clocks


def unpack(record,ref,old,alias=False):
    path=CACHE/ref["key"]
    manifest=read(path.with_suffix(".json"))
    assert manifest["sha256"]==sha(path) and manifest["source"]==ref["url"]
    with path.open("rb") as f:
        is_pdf=f.read(4)==b"%PDF"
    agency=record["issuer"]
    if is_pdf:
        body,issue,revision=pdf(path)
    else:
        body,issue,revision=html(path.read_bytes(),agency)
    if not issue:
        raise Unavailable("no_publication_date")
    if abs(issue[0]-record["ts"])>2*DAY:
        raise Unavailable("different_issue_date")
    if any(d>record["ts"]+2*DAY for d in revision):
        raise Unavailable("later_revision")
    if any(b in body[:300].lower() for b in BAD):
        raise Unavailable("not_article")
    # Disallow publisher redirects to different stories, even within the issue date.
    def words(s):
        return set(re.findall(r"[a-z]{4,}",s.lower()))
    headline=words(old["text"])-words(HEADINGS[agency])
    if headline and not headline.intersection(words(body)):
        raise Unavailable("different_subject")
    if len(body.split())<=len(headline) or len(words(body)-words(old["text"]))<5:
        raise Unavailable("headline_only")
    ts=max(record["ts"],issue[0],*revision)
    # Do not concatenate the duplicated headline in the historical excerpt.
    title=old["text"].removeprefix(HEADINGS[agency]).strip().split()
    for m in range(len(title)//2,0,-1):
        if title[:m]==title[-m:]:
            title=title[:m]
            break
    return dict(uid=old["uid"],ts=ts,issuer=agency,stream=old["stream"],title=HEADINGS[agency]+" "+" ".join(title),
                body=body,content=sha256(body.encode()).hexdigest(),url=manifest["resolved"],
                sha256=manifest["sha256"],evidence="official_pdf" if is_pdf else "official_html",
                edition=issue[0],updates=revision,canonical=alias)
