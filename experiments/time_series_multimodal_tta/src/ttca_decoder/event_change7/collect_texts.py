"""Follow the link from a contemporaneous press release to the full published minutes."""
from collect_official import *
from urllib.parse import urljoin

OTHER=DEST/"official/additional.json"
SECONDARY={"amazon_news":"https://press.aboutamazon.com/2019/4/amazon-com-announces-first-quarter-sales-up-17-to-59-7-billion",
    "march":"https://www.federalreserve.gov/newsevents/pressreleases/monetary20190410a.htm",
    "january":"https://www.federalreserve.gov/newsevents/pressreleases/monetary20190220a.htm"}


def more():
    if OTHER.exists():return
    pages={}
    screen()
    start=monotonic()
    with patch.object(download,"RAW",PRESS_RAW),requests.Session() as session:
        def one(key,url):
            status=download.collect(session,key,url,{},b"html")
            print(utc(),key,status,flush=True)
            if status=="429":raise RuntimeError("rate limited")
            pages[key]=dict(url=url,status=status,receipt=sha(PRESS_RAW/(key+".json")) if status=="ok" else "")
            sleep(.9)
            return status
        for key,url in SECONDARY.items():
            if one(key,url)!="ok" or key=="amazon_news":continue
            soup=BeautifulSoup(download.payload(key)[0],"lxml")
            links=[urljoin(url,a["href"])for a in soup.select("#article a[href]") if "fomcminutes20190" in a["href"]
                   and a["href"].endswith(".htm")]
            assert len(links)==1 and re.fullmatch(r"https://www[.]federalreserve[.]gov/monetarypolicy/fomcminutes20190\d{3}[.]htm",links[0])
            one(key+"_minutes",links[0])
    publish(OTHER,dict(code=sha(Path(__file__)),items=pages,seconds=monotonic()-start,utc=utc()))


def more_page(key):
    reg=read(OTHER)
    assert reg["code"]==sha(Path(__file__))
    q=reg["items"][key]
    assert q["status"]=="ok" and sha(PRESS_RAW/(key+".json"))==q["receipt"]
    with patch.object(download,"RAW",PRESS_RAW):raw,s=download.payload(key)
    return BeautifulSoup(raw,"lxml"),s


if __name__=="__main__":more()
