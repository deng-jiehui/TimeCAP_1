"""Further publication vintages, isolated from measured targets."""
from later_editions import *
from releases import assay,mortality
from records import card
from news import extract,preview
from bs4 import BeautifulSoup
from pypdf import PdfReader
import re,gzip,json
ISSUES=RUN/"bulletins.json"
TEXT=EXTRA_HOME/"editions.json.gz"


def fix_day():
    # A date with numeric month/day/year is unambiguous in this US publisher's citation metadata.
    # Month-only dates are still excluded.
    idx="53420"
    name="cdc_"+idx
    day="2018-04-07"
    base="https://stacks.cdc.gov/view/cdc/"+idx
    citation=LATER_RAW/(name+".html")
    tags={e.get("name"):e.get("content","") for e in BeautifulSoup(citation.read_bytes(),"lxml").select("meta")}
    assert editions.issue(day) in tags["citation_title"]
    pub=datetime.strptime(tags["citation_publication_date"],"%m/%d/%Y").replace(tzinfo=timezone.utc)
    filename=name+"_DS1.pdf"
    url=base+"/"+filename
    assert tags["citation_pdf_url"]==url
    with requests.Session() as session,edition_files():
        editions.obtain(session,filename,url,b"%pdf-")
    f=LATER_RAW/filename
    pdf=PdfReader(str(f))
    marks=[]
    for key in ("/ModDate","/CreationDate"):
        if key not in pdf.metadata:continue
        mark=re.match(r"D:(\d{8})",str(pdf.metadata[key]))
        if not mark:return
        marks.append(datetime.strptime(mark[1],"%Y%m%d").replace(tzinfo=timezone.utc))
    if not marks:return
    ts=int(max(pub,*marks).timestamp())+36*CLOCK
    text=editions.content(pdf)
    if not 4*DAY<ts-dated(day)<=28*DAY or editions.issue(day) not in text[:330]:return
    yield day,ts,url,text,sha(f)


def collect():
    if ISSUES.exists():return
    start=monotonic()
    records={}
    for day,ts,url,text,sign in (*vintage(),*fix_day()):
        assert day not in records and ts>dated(day)+4*DAY
        title="US CDC FluView weekly influenza surveillance report, week ending "+day
        source=card("FluView","scheduled",ts,url,title,text,title,extract(text),evidence=[sign])
        records[day]=source
    buf=json.dumps(records,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
    save(TEXT,gzip.compress(buf,mtime=0))
    publish(ISSUES,dict(n=len(records),editions=sha(DATED_FILE),index=sha(TEXT),code=sha(Path(__file__)),
        print=sum("pdf" in d["url"] for d in records.values()),clinical=sum(bool(assay(d))for d in records.values()),
        reported=sum(bool(mortality(d,day))for day,d in records.items()),seconds=monotonic()-start,utc=utc()))


def later_weeks():
    doc=read(ISSUES)
    assert doc["code"]==sha(Path(__file__)) and doc["index"]==sha(TEXT)
    return json.loads(gzip.decompress(TEXT.read_bytes()))


if __name__=="__main__":
    collect()
    print(read(ISSUES))
