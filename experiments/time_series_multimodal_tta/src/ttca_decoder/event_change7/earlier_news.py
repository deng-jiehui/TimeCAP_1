"""Cite original time-stamped releases, never the date of the underlying meeting or quarter."""
from collect_texts import *
from collect_charts import ISSUES,FIG
from PIL import Image
from scipy.ndimage import label
from releases import mortality
from release_config import weekly_reports
from hashlib import sha256

BULLETINS=DEST/"official/validated.json"
NOTES=STORE/"evidence.json.gz"
CORPORATE=(("apple","article","2019-04-30","April 30, 2019","Apple Reports Second Quarter Results"),
           ("microsoft",".WordSection1","2019-04-24","April 24, 2019","Microsoft Cloud Strength Drives Third Quarter Results"),
           ("amazon_news","main","2019-04-25","Apr. 25, 2019","Amazon.com Announces First Quarter Sales"))
MEETINGS=(("january","january_minutes","2019-02-20","January 29-30, 2019","EST"),
          ("march","march_minutes","2019-04-10","March 19-20, 2019","EDT"),
          ("fed_release","fed_minutes","2019-05-22","April 30-May 1, 2019","EDT"))
NOTICE="FOMC full minutes"
COMPANY="Corporate results"
GDP="US national accounts"
CURVE="Clinical surveillance chart"
EXT=(COMPANY,NOTICE,GDP,CURVE)


def section(k,tag):
    soup,receipt=(page if k in URLS else more_page)(k)
    node=soup.select_one(tag)
    assert node
    body=surface(node.get_text(" ",strip=True))
    assert len(body)>750 and not re.search(r"\b202[3-9]\b",body)
    return body,receipt


def statements():
    for key,selector,day,seen,title in CORPORATE:
        article,meta=section(key,selector)
        assert seen in article[:220] and "quarter" in article[:220].lower()
        if key=="amazon_news":
            assert "Amazon.com" in article[:125] and "$59.7 billion" in article
        else:assert title in article[:145]
        yield card(COMPANY,"news",dated(day)+36*CLOCK,meta["url"],"US earnings release "+title,
                   article,article[:1200],evidence=(day,meta["sha256"]))
    for release,full,day,when,zone in MEETINGS:
        brief,d=section(release,"#article")
        title="Minutes of the Federal Open Market Committee"
        assert brief.startswith(datetime.fromisoformat(day).strftime("%B %d, %Y")+" "+title)
        assert when in brief[:200] and "For release at 2:00 p.m. "+zone in brief
        article,meta=section(full,"#article")
        assert article.startswith(title) and len(article)>50_000
        s,_=(page if release in URLS else more_page)(release)
        assert meta["url"] in {urljoin(d["url"],a["href"]) for a in s.select("#article a[href]")}
        # An explicit time is printed. Leave one hour for publication.
        issued=dated(day)+(19 if zone=="EST" else 18)*CLOCK
        yield card(NOTICE,"news",issued+CLOCK,meta["url"],"US Federal Reserve FOMC "+title+", "+when,
                   article,article[:1200],evidence=(d["url"],meta["sha256"],d["sha256"],day))
    for key,tag,dt,marker,pct in (("usfirst",".main-container","2019-04-26","April 26, 2019","3.2 percent"),
         ("ussecond","article","2019-05-30","May 30, 2019","3.1 percent")):
        body,m=section(key,tag)
        start="EMBARGOED UNTIL" if key=="ussecond" else "GDP Increases in First Quarter April 26"
        body=body[body.index(start):]
        assert marker in body[:250] and pct in body[:550] and "2019" in body[:160]
        field="second estimate" if key=="ussecond" else "advance estimate"
        yield card(GDP,"news",dated(dt)+36*CLOCK,m["url"],"US GDP growth first quarter 2019 "+field,body,
                body[:1200],evidence=(dt,m["sha256"]))
    # A document referring to April cannot be treated as available in April.
    late,_=section("jp","main")
    assert "June 25, 2019" in late[:110] and dated("2019-06-25")>max(clock("finance_nikkei")["times"])


def counts(x):
    components,n=label(x)
    return [int(round(float(np.flatnonzero(components==i).mean()))) for i in range(1,n+1)]


def weekly_measure(v):
    # Published clinical-laboratory figures use two views of the same curve.
    # These hand-checked axes apply only to 2016 weeks 22-36 in the 2015-16 edition.
    week=(datetime.fromisoformat(v["day"])-timedelta(days=3)).isocalendar()[1]
    assert 22<=week<=36 and v["day"].startswith("2016-")
    b=v["full"]
    with Image.open(FIG/b["file"]) as gif:black=np.max(np.array(gif.convert("RGB")),axis=2)<100
    if black.shape!=(720,960):return
    left=np.flatnonzero(black[220:389,599:618].sum(0)>123)+599
    right=np.flatnonzero(black[220:389,800:835].sum(0)>123)+800
    if not left.size or not right.size:return
    a,c=int(left[0]),int(right[-1])
    ticks=[x+185 for x in counts(black[185:430,c+1:c+5].sum(1)>=3)]
    main=counts(black[:,855:859].sum(1)>=3)[-6:]
    if len(ticks) not in (7,8,11) or main!=[147,235,323,411,499,587]:return
    inset_max=5 if len(ticks)==11 else len(ticks)-1
    if abs(a-c+203)>1 or np.ptp(np.diff(ticks))>2:return
    def read_tip(x,top,bottom,high,minimum):
        # Look at the dark line above the colored bars. Discard the inset bracket in the main chart.
        rows=np.flatnonzero(black[minimum:bottom-4,int(np.floor(x))])
        if not rows.size:return np.nan
        y=np.mean(rows[rows<rows.min()+3])+minimum
        return float(high*(bottom-y)/(bottom-top))
    small=read_tip(a+(week-20.5)*(c-a)/19,ticks[0],ticks[-1],inset_max,ticks[0])
    big=read_tip(101+(week+12.5)*(853-101)/52,main[0],main[-1],25,514)
    return small,big


def chart_files(v):
    for k in ("small","full"):
        d=v[k]
        if d["status"]!="ok":return False
        assert sha(FIG/d["file"])==d["hash"]
        assert d["url"]==v["small"]["url"].replace("_small.gif",".gif" if k=="full" else "_small.gif")
    return True


def health(log):
    archive=read(ISSUES)
    assert archive["code"]==sha(DIR/"collect_charts.py")
    weekly=weekly_reports()
    for item in archive["rows"]:
        if not chart_files(item):continue
        t=item["t"]
        mark=max(item["week_time"],item["full"]["time"],item["small"]["time"])+CLOCK
        day=item["day"]
        row=dict(task=t,week=day,available=stamp(mark),main="",inset="",label="",status="")
        log.append(row)
        if item["group"]=="NCHS":
            # Prefer already archived printed figures. No duplicate pseudo-observation from the graph.
            record=weekly.get(day)
            if not record:
                row["status"]="late_parent"
                continue
            r=mortality(record,day)
            if r:
                row.update(label=r[0],status="keep_earlier_printed")
            else:row["status"]="missing_reference"
            continue
        pair=weekly_measure(item)
        if pair is None or not np.isfinite(pair).all():
            row["status"]="unreadable"
            continue
        small,big=pair
        row.update(label=day,main=big,inset=small)
        # Three pixels on each percentage scale are allowed as reading uncertainty, not forecast weights.
        # Reject if the two approximations disagree by over three pixels on the coarser plot.
        if abs(small-big)>3*25/440:
            row["status"]="conflict"
            continue
        if not dated(day)<mark<=min(dated(day)+28*DAY,max(clock(t)["times"])):
            row["status"]="out_of_period"
            continue
        row["status"]="available"
        lo=np.floor(max(0.,min(pair)-3*25/440)*10)/10
        hi=np.ceil((max(pair)+3*25/440)*10)/10
        title=f"US CDC clinical laboratory influenza specimen positivity estimate for week ending {day}"
        body=(title+f". Percentage read from two views of the same published chart, approximately {lo:.1f}% to "
                f"{hi:.1f}%. A reading range, not a change. Provisional historical measurement. "
                "Exact counts and future values are unavailable.")
        refs=(day,item["week_url"],item["week_hash"],item["small"]["hash"],item["full"]["hash"])
        yield card(CURVE,"chart_estimate",mark,item["full"]["url"],title,body,body,[lo,hi],evidence=refs)


def compile_news():
    from inventory import seal
    start=monotonic()
    screen()
    info=dict(files=[sha(p) for p in (REGISTRY,OTHER,ISSUES)],code=sha(Path(__file__)))
    if not BULLETINS.exists():
        log=[]
        records=[*statements(),*health(log)]
        assert all(sha256(d["body"].encode()).hexdigest()==d["content"] for d in records)
        assert len({v["uid"] for v in records})==len(records)
        sig=seal(records,NOTES)
        publish(BULLETINS,dict(sources=info,hash=sig,chart_audit=table(DEST/"official/measurements.csv",log),
            n=len(records),per_source=dict(Counter(x["source"] for x in records)),elapsed=monotonic()-start,utc=utc()))
    meta=read(BULLETINS)
    assert meta["sources"]==info and meta["hash"]==sha(NOTES)
    assert meta["chart_audit"]==sha(DEST/"official/measurements.csv")
    return json.loads(gzip.decompress(NOTES.read_bytes()))


if __name__=="__main__":
    print(Counter(x["source"] for x in compile_news()))
