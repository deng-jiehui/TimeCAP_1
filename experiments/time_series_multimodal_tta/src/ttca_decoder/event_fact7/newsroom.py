"""Archive only authenticated national releases and explicit forecast amendments. No target labels."""
from fact_base import *
from archives import document,HOME,PAGES,INDEX,register
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from hashlib import sha256
from news import RAW,LOCAL,relevance
from inputs import clean
from bisect import bisect_right

# No real-time status is inferred for date-only archival material.
DELAY=36*CLOCK
TRADE="Trade announcement"
SURVEY="Federal Reserve economic survey"
DISCUSSION="Forecaster adjustment"
INCIDENT="Domestic virus notice"
SOURCE_TEXT=(TRADE,SURVEY,DISCUSSION,INCIDENT)


def release_index():
    index,_=document("archive")
    dom=BeautifulSoup(index,"lxml")
    records={}
    for a in dom.select("li a[href]"):
        link=urljoin(INDEX,a["href"])
        item=surface(a.parent.get_text(" ",strip=True))
        m=re.match(r"^(2019-\d\d-\d\d)\s",item)
        if not m:continue
        assert records.get(link,m[1])==m[1]
        records[link]=m[1]
    return records


def national(audit):
    manifest=read(PAGES)
    index=release_index()
    assert manifest["links"]==register() and sha(HOME/"archive.json")==manifest["index"]
    for key,link in manifest["links"].items():
        if manifest["status"][key]!="ok":continue
        assert sha(HOME/(key+".json"))==manifest["keys"][key]
        raw,note=document(key)
        assert note["url"]==link
        dom=BeautifulSoup(raw,"lxml")
        if key.startswith("trade_"):
            src=TRADE
            if link not in index:
                audit["no_index_date"]+=1
                continue
            day=index[link]
            dt=datetime.strptime(day,"%Y-%m-%d")
            stamps={dt.strftime("%B %d, %Y"),dt.strftime("%B %d, %Y").replace(" 0"," ")}
            if not any(surface(p.get_text(" ",strip=True)) in stamps for p in dom.find_all("p")):
                audit["no_matching_article_date"]+=1
                continue
            node=dom.select_one("article[about]")
            if not node or urljoin(INDEX,node["about"])!=link:
                audit["bad_canonical"]+=1
                continue
            title=surface(dom.title.get_text(strip=True).split("|")[0])
        else:
            src=SURVEY
            title=surface(dom.title.get_text(strip=True))
            dt=datetime.strptime(title,"The Fed - Beige Book - %B %d, %Y")
            day=dt.strftime("%Y-%m-%d")
            assert dt.year==2019 and str(dt.month).zfill(2)==key[-2:]
            if not any(dt.strftime("%Y%m%d") in a["href"] for a in dom.select("a[href]")):
                audit["survey_edition"]+=1
                continue
            node=dom.select_one("#article")
        text=surface(node.get_text(" ",strip=True)) if node else ""
        if len(text)<80 or not title:
            audit["no_body"]+=1
            continue
        if dated(day)+DELAY>max(view("finance_sp500")["times"]):
            audit["future_for_dev"]+=1
            continue
        audit[src]+=1
        yield card(src,"news",dated(day)+DELAY,link,title,text,text[:1050],evidence=(day,note["sha256"]))


# Keep exact excerpts, not inferred directions. Require direct revision language with a precipitation object.
EDIT=re.compile(r"\b(?:RAISE[D]?|RAISING|BUMP(?:ED|ING)?(?: UP)?|LOWER(?:ED|ING)?|TRIM(?:MED|MING)?|"
    r"REMOVE[D]?|REMOVING|REDUC(?:ED|ING)|INCREASED|DECREASED|ADJUST(?:ED|ING)?|ADDED|REVISED|INTRODUCED)"
    r"(?:\s+(?:THE|OUR|A|AN|SLIGHT|FOR|OF|IN|WITH|SOME|THESE|FORECAST|CHANCE|COVERAGE|LIKELY|"
    r"CATEGORICAL|MENTION|SCT|ISOLATED|SCATTERED|LIMITED|ALL|LOW|UP|DOWN|SLIGHTLY|ANY)){0,5}"
    r"\s+(?:POP[S]?|PRECIP(?:ITATION)?|QPF|RAIN(?:FALL)?|SHOWERS?|THUNDERSTORMS?|TSTMS?|SNOW)\b",re.I)
NEGATIVE=re.compile(r"(?:NO|NOT|AVOID|DIDN.T|MAY|MIGHT|COULD|WOULD|IF|SHOULD|MAY NEED TO|"
                    r"WILL NEED TO|LITTLE NEED TO|TOO EARLY TO)\s+$",re.I)
DISCARD=re.compile(r"(?:\bPREV(?:IOUS)? DISCUSSION\b|\bPREV DISC\b|&&\s*\.(?:AVIATION|MARINE))",re.I)


def highlight(article):
    text=DISCARD.split(article)[0]
    for m in EDIT.finditer(text):
        if NEGATIVE.search(text[max(0,m.start()-35):m.start()]):continue
        return text[max(0,m.start()-190):m.end()+500],m.group(0)
    return None


@lru_cache(maxsize=1)
def newswire():
    assert sha(RAW)==read(LOCAL)["sha256"]
    a=int(min(view("weather_ny")["times"]))-DAY
    b=int(max(view("weather_ny")["times"]))
    rows=[]
    with RAW.open() as f:
        for line in f:
            v=json.loads(line)
            if v["stream"]!="discussion" or not a<=v["ts"]<=b:continue
            hit=highlight(v["body"])
            if not hit:continue
            assert v["content"]==sha256(v["body"].encode()).hexdigest()
            rows.append((v,hit))
    return sorted(rows,key=lambda v:v[0]["ts"])


def weather_text(t,z,audit):
    distinct=set()
    bucket=[]
    for d,(excerpt,edit) in newswire():
        if not relevance(t,d):continue
        code=digest(re.sub(r"\s+","",excerpt.lower()))
        if code in distinct:continue
        distinct.add(code)
        title=d["title"]+" | precipitation outlook change discussed | "+edit
        bucket.append(card(DISCUSSION,"bulletin",d["ts"],d["url"],title,d["body"],excerpt,
            scope=PLACES[t],evidence=(d["uid"],d["sha256"],"regional discussion, not a station forecast")))
    audit[t+"_adjustments"]=len(bucket)
    for j,ts in enumerate(z["times"]):
        at=bisect_right(bucket,ts,key=lambda e:e["ts"])
        if at and 0<=ts-bucket[at-1]["ts"]<DAY:yield j,bucket[at-1]


def market_text(t,z,docs):
    for i,when in enumerate(z["times"]):
        for d in docs:
            if 0<=int(when)-d["ts"]<14*DAY:yield i,d
