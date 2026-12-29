"""Company releases and central bank publications spanning the complete training subperiod."""
from collect_texts import *
from io import BytesIO
from pypdf import PdfReader
OTHERS={
    "walmart": "https://corporate.walmart.com/news/2019/05/16/walmart-releases-q1-fy20-earnings",
    "home": "https://ir.homedepot.com/news-releases/2019/05-21-2019-110118554",
    "costco": "https://investor.costco.com/news/news-details/2019/Costco-Wholesale-Corporation-Reports-Third-Quarter-and-Year-To-Date-Operating-Results-for-Fiscal-2019-05-30-2019/default.aspx",
    "cisco": "https://newsroom.cisco.com/c/r/newsroom/en/us/a/y2019/m05/earnin-9.html",
    "opinion": "https://www.boj.or.jp/en/mopo/mpmsche_minu/opinion_2019/opi190425.pdf",
    "diet": "https://www.boj.or.jp/en/mopo/diet/d_state/data/ko190509a.pdf",
    "interventions": "https://www.mof.go.jp/english/policy/international_policy/reference/feio/monthly/index.html"
}
ATTACH=DEST/"official/other.json"


def fetch():
    if ATTACH.exists():return
    screen()
    pages={}
    start=monotonic()
    with patch.object(download,"RAW",PRESS_RAW),requests.Session() as session:
        for key,url in OTHERS.items():
            status=download.collect(session,key,url,{},b"%PDF" if url.endswith(".pdf") else b"html")
            print(utc(),key,status,flush=True)
            if status=="429":raise RuntimeError("rate limit")
            pages[key]=dict(url=url,status=status,receipt=sha(PRESS_RAW/(key+".json")) if status=="ok" else "")
            sleep(1.)
    publish(ATTACH,dict(code=sha(Path(__file__)),items=pages,seconds=monotonic()-start,utc=utc()))


def material(k):
    reg=read(ATTACH)
    assert reg["code"]==sha(Path(__file__))
    q=reg["items"][k]
    if q["status"]!="ok":return None,None
    assert sha(PRESS_RAW/(k+".json"))==q["receipt"]
    with patch.object(download,"RAW",PRESS_RAW):raw,s=download.payload(k)
    if raw.startswith(b"%PDF"):
        return surface(" ".join(page.extract_text() or "" for page in PdfReader(BytesIO(raw)).pages)),s
    return BeautifulSoup(raw,"lxml"),s


if __name__=="__main__":fetch()
