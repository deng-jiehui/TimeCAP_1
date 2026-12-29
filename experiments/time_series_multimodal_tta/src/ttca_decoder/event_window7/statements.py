"""Additional complete monetary-policy remarks plus timestamped, original GDP releases."""
from window_base import *
from urllib.parse import urljoin
from bs4 import BeautifulSoup
import requests,download
from time import sleep

FED="https://www.federalreserve.gov/newsevents/2019-speeches.htm"
JPN="https://www.esri.cao.go.jp/en/sna/data/sokuhou/files/2019/"
FILES=WORKSPACE/"reports"
# Published seasonally adjusted real quarterly and annualized percentages for the same Q1.
PRINTS=(("2019-05-20",.5,2.1,"qe191/pdf/gaiyou1911_e.pdf"),
        ("2019-06-10",.6,2.2,"qe191_2/pdf/gaiyou1912_e.pdf"))


def fetch():
    start=monotonic()
    key=scope()
    if PRESS.is_file():
        assert read(PRESS)["source"]==key
        return
    FILES.mkdir(exist_ok=True,parents=True)
    with requests.Session() as s,patch.object(download,"RAW",FILES):
        assert download.collect(s,"speeches",FED,{},b"html")=="ok"
        listing=BeautifulSoup(download.payload("speeches")[0],"lxml")
        jobs={}
        for ref in listing.select("a[href]"):
            url=urljoin(FED,ref["href"])
            m=re.fullmatch(r"https://www.federalreserve.gov/newsevents/speech/(powell20190[1-7]\d\d[a-z])\.htm",url)
            if m:jobs[m[1]]=url
        assert jobs
        results={}
        for name,url in sorted(jobs.items()):
            status=download.collect(s,name,url,{},b"html")
            print(utc(),name,status,flush=True)
            if status=="429":raise RuntimeError("rate limited")
            results[name]=dict(status=status,url=url,
                       file=sha(FILES/(name+".json"))if status=="ok" else "")
            sleep(.45)
        status=download.collect(s,"quarter",JPN+"toukei_2019.html",{},b"html")
        if status!="ok":raise RuntimeError(status)
        text=BeautifulSoup(download.payload("quarter")[0],"lxml")
        for dt,_,_,url in PRINTS:
            tag=next(a for a in text.select("a[href]") if urljoin(JPN,a["href"])==JPN+url)
            # The release archive pairs each date with its PDF summary in the same table row.
            line=surface(tag.find_parent("tr").get_text(" ",strip=True))
            assert datetime.strptime(dt,"%Y-%m-%d").strftime("%B. %d, %Y") in line
        publish(PRESS,dict(source=key,code=sha(Path(__file__)),jobs=results,quarter=sha(FILES/"quarter.json"),
          values=PRINTS,utc=utc(),seconds=monotonic()-start))


def speeches():
    meta=read(PRESS)
    assert meta["code"]==sha(Path(__file__)) and meta["quarter"]==sha(FILES/"quarter.json")
    with patch.object(download,"RAW",FILES):
        reports=[]
        for name,r in meta["jobs"].items():
            if r["status"]!="ok":continue
            assert r["file"]==sha(FILES/(name+".json"))
            raw,note=download.payload(name)
            article=BeautifulSoup(raw,"lxml").select_one("#article")
            if not article:continue
            text=surface(article.get_text(" ",strip=True))
            dt=datetime.strptime(name[6:-1],"%Y%m%d")
            date=dt.strftime("%B %d, %Y")
            if not text.startswith((date,date.replace(" 0"," "))) or "Powell" not in text[:420]:continue
            ts=dated(dt.strftime("%Y-%m-%d"))+36*CLOCK
            title=surface(BeautifulSoup(raw,"lxml").title.get_text())
            reports.append(card("Powell public remarks","news",ts,r["url"],title,text,text[:1000],
                                evidence=(date,note["sha256"])))
    for j,(ds,current,year,link) in enumerate(PRINTS):
        name="Japan Cabinet Office quarterly GDP"
        headline="Japan real GDP growth rate first quarter 2019 "+("revised estimate" if j else "preliminary estimate")
        body=(headline+". Release date "+ds+f". Seasonally adjusted real GDP growth {current:.1f}% quarter over "
              f"quarter and {year:.1f}% annualized.")
        if j:body+=" Earlier estimate for the same quarter was 0.5% and 2.1% annualized."
        reports.append(card(name,"macro_revision",dated(ds)+36*CLOCK,JPN+link,headline,body,body,[current,year],
                         evidence=(JPN+"toukei_2019.html",link,"original PDF, printed table, first page")))
    return reports


if __name__=="__main__":
    fetch()
    print(utc(),Counter(d["source"]for d in speeches()))
