"""Read two clinical measurements from dated editions. Reject ambiguous table joins and future editions."""
from release_config import *
from bs4 import BeautifulSoup
from datetime import timedelta
import re,gzip

PERCENT=re.compile(r"(\d+(?:\.\d+)?)%ofthedeathsoccurringduringtheweekending"
                   r"([a-z]+\d{1,2},\d{4})\(week\d+\)wereduetop&i\.")
TOTALS=re.compile(r"No\.?\s*of\s*specimens\s*tested\s*([\d, ]+?)\s*No\.?\s*of\s*positive\s*specimens\s*"
                  r"\(%\)\s*([\d,]+)\s*\(([\d.]+)%\)\s*([\d,]+)\s*\(([\d.]+)%\)",re.I)
INT=re.compile(r"(?:[1-9]\d{0,2}(?:,\d{3})+|\d+)")


def mortality(d,day):
    text=re.sub(r"\s+","",d["body"]).lower()
    hit=[]
    for m in PERCENT.finditer(text):
        if "nchs" not in text[m.start()-180:m.start()]:continue
        data_day=datetime.strptime(m[2],"%B%d,%Y").date()
        if not 0<(datetime.fromisoformat(day).date()-data_day).days<=35:continue
        if data_day.weekday()!=5 or float(m[1])>100:continue
        hit.append((str(data_day),float(m[1])))
    if len(set(hit))!=1:return None
    return hit[0]


def parse_number(s):
    if not INT.fullmatch(s):return None
    return int(s.replace(",",""))


def consistent(p,n,r):
    return n and p is not None and 0<=p<=n and abs(100*p/n-float(r))<=.05001


def isolate(pair,npoint,portion,aggregate,percent):
    # When the PDF puts two columns on the same line, both independent printed rates must agree.
    options=set()
    small,large=map(parse_number,(npoint,aggregate))
    if small is None or large is None or large<small:return
    for j in range(1,len(pair)):
        a,b=pair[:j].strip(),pair[j:].strip()
        if not a or not b or a.startswith("0") or b.startswith("0"):continue
        n,m=map(parse_number,(a,b))
        if not consistent(small,n,portion) or not consistent(large,m,percent) or n>m:continue
        options.add((n,small,float(portion)))
    if len(options)==1:return next(iter(options))


def assay(d):
    text=surface(d["body"])
    matches=TOTALS.findall(text)
    if not matches:return
    return isolate(*matches[0])


def linked(day,item):
    assert item["status"]=="ok" and item["day"]==day
    f=CHARTS/(day+".gz")
    assert sha(f)==item["sha256"]
    page=BeautifulSoup(gzip.decompress(f.read_bytes()),"lxml")
    r=[[x.get_text(strip=True) for x in row.select("td,th")] for row in page.select("tr")]
    assert r[0]==["Week","Total A","Total B","Percent Positive A","Percent Positive B","Total # Tested","% Positive"]
    stamp,a,b,pa,pb,n,all_pct=r[-1]
    yr,wk,_=(datetime.fromisoformat(day)-timedelta(days=3)).isocalendar()
    if stamp!=f"{yr}{wk:02d}" or int(stamp)!=max(int(x[0]) for x in r[1:]):return
    a,b,n=int(a),int(b),int(n)
    if not all(consistent(numerator,n,rate) for numerator,rate in ((a,pa),(b,pb),(a+b,all_pct))):return
    return (n,a+b,float(all_pct)),surface(page.get_text(" "))


def sources():
    tables=read(RECEIPTS)
    assert tables["stream"]==sha(LOCK) and tables["code"]==sha(CODE/"tables.py")
    packets=[]
    for day,d in sorted(weekly_reports().items()):
        owner=d["uid"]
        fresh=assay(d)
        old=np.asarray(d["level"][:3],float)
        if np.isfinite(old).all() and fresh:
            np.testing.assert_allclose(fresh,old,atol=1.e-5)
        if fresh is None and np.isfinite(old).all():fresh=tuple(old)
        if fresh:
            packets.append(dict(date=day,series="Clinical specimen counts",source=owner,
                 available=d["ts"],value=values(fresh),method="printed",url=d["url"],extra=""))
        note=tables["articles"].get(day,{})
        if note.get("status")=="ok":
            assert note["parent"]==owner
            aux=linked(day,note)
            if aux:
                v,s=aux
                if not fresh or note["ts"]<d["ts"]:
                    packets.append(dict(date=day,series="Clinical specimen counts",source=owner,
                        available=note["ts"],value=values(v),method="linked",url=note["url"],extra=s))
        deaths=mortality(d,day)
        if deaths:
            packets.append(dict(date=deaths[0],series="Reported mortality share",source=owner,
                 available=d["ts"],value=[deaths[1]],method="dated text",url=d["url"],extra=""))
    assert all(dated(p["date"])<p["available"] for p in packets)
    return packets
