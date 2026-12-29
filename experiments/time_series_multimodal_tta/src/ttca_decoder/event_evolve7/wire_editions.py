"""Admit complete, dated local text products by publisher and geographic coverage.

Only the two original training segments. A routine issue and an observed edit to the same
evening's paragraph are distinct. Neither is a realized future observation.
"""
from retrieval_infer import *
from datetime import timedelta
from zoneinfo import ZoneInfo
import zipfile,gzip

WIRE_DIR=ROOT/"timecap_origin7_zfp_emb06_d64_lr-1e4_bs16_s2022-26/zones"
WIRES=RUN/"training_editions"
WIRE_CACHE=EXTERNAL/"edition_bank"
BOOK=WIRE_CACHE/"originals.json.gz"
ISSUES=WIRES/"inventory.json"
# Publisher identifiers, historic UGC edition, and geographic names printed in local headers.
ZONES={
    "ZFPOKX":("NYZ072","New York City","NEW YORK (MANHATTAN)","America/New_York"),
    "ZFPMTR":("CAZ006","San Francisco","SAN FRANCISCO","America/Los_Angeles"),
    "ZFPHGX":("TXZ213","Houston","HOUSTON","America/Chicago")}
GAP=1800  # same publication buffer as the upstream bulletin catalogue
STAMP_RX=re.compile(r"(?m)^(\d{3,4}) ([AP]M) (\w{3}) \w{3} ([A-Z]{3} \d{1,2} \d{4})\s*$")
SEGMENT=re.compile(r"(?m)^\.([A-Z][A-Z ]+)\.\.\.")


def subjects():
    for phase in EPOCHS:
        for t,i in queries(phase):
            z=data(t,phase)
            yield dict(phase=phase,task=t,i=i,id=str(z["ids"][i]),where=PLACES[t],
                       cut=int(z["times"][i]),end=int(z["end"][i]))


def file_set():
    limits=[w["cut"]for w in subjects()if w["where"]in {k[1]for k in ZONES.values()}]
    for pil in ZONES:
        for path in sorted(WIRE_DIR.glob(pil+"_*.zip")):
            _,u,v=path.stem.split("_")
            if dated(u)<max(limits)and dated(v)>min(limits)-2*DAY:yield path


def stamp_local(header,zone):
    m=STAMP_RX.search(header)
    if not m:return
    hhmm,period,tz,datepart=m.groups()
    local=datetime.strptime(f"{hhmm.zfill(4)} {period} {datepart}","%I%M %p %b %d %Y")
    local=local.replace(tzinfo=ZoneInfo(zone))
    if local.tzname()!=tz:return
    return local


def expire(code,reference):
    # The UGC purge time is an administrative freshness check only, never a forecast valid time.
    for step in (0,1,2):
        x=(reference+timedelta(days=step)).replace(hour=int(code[2:4]),minute=int(code[4:]))
        if x.day==int(code[:2])and x>reference:return int(x.timestamp())


def evening(text):
    headings=list(SEGMENT.finditer(text))
    for i,h in enumerate(headings):
        if h[1]!="TONIGHT":continue
        end=headings[i+1].start()if i+1<len(headings)else len(text)
        q=text[h.end():end]
        return " ".join(q.upper().split())


def parse_product(pil,stamp_,raw):
    zone,place,signature,timezone_=ZONES[pil]
    wmo=re.search(r"(?m)^FPUS\d\d K"+pil[-3:]+r" (\d{6})(.*)$",raw)
    if not wmo or wmo[1]!=stamp_.strftime("%d%H%M"):return "clock",None
    parts=raw.split("$$")
    matches=[]
    for part in parts:
        m=re.search(r"(?m)^"+zone+r"-(\d{6})-\s*$",part)
        if m:matches.append((part[m.start():].strip(),m[1]))
    if len(matches)!=1:return "scope",None
    body,code_=matches[0]
    start=SEGMENT.search(body)
    if not start or signature not in body[:start.start()]:return "header",None
    loc=stamp_local(body[:start.start()],timezone_)
    if not loc:return "local",None
    purge=expire(code_,stamp_)
    if not purge:return "purge",None
    sent=int(stamp_.timestamp())
    if int(loc.timestamp())!=sent:return "mismatch",None
    at=max(sent,int(loc.timestamp()))+GAP
    if at>=purge:return "expired",None
    paragraph=evening(body)
    y=dict(location=place,zone=zone,product=pil,administrative=purge,sent=sent,available=at,
           printed=int(loc.timestamp()),local=loc.date().isoformat(),body=body,evening=paragraph or "",
           declaration=wmo[2].strip(),digest=digest(raw))
    return "ok",y


def sources(traces):
    roster=list(subjects())
    for file in file_set():
        pil=file.stem.split("_")[0]
        note=read(file.with_suffix(".json"))
        assert note["sha256"]==sha(file)
        dates=[r["cut"]for r in roster if r["where"]==ZONES[pil][1]]
        with zipfile.ZipFile(file)as archive:
            assert len(archive.infolist())==note["count"]
            for member in archive.infolist():
                label,code_,_=member.filename.split("_")
                assert label==pil and member.file_size<2_000_000
                at=datetime.strptime(code_,"%Y%m%d%H%M").replace(tzinfo=timezone.utc)
                if not any(0<cut-int(at.timestamp())<=2*DAY for cut in dates):continue
                payload=archive.read(member)
                doc=payload.decode("latin1").replace("\r","")
                status,info_=parse_product(pil,at,doc)
                traces[status]+=1
                if info_:
                    yield dict(info_,link=note["url"],key=member.filename,hash=sha256(payload).hexdigest())


def wording(old,current):
    # Descriptive only. This code never participates in eligibility, ranking, training or prediction.
    words_=re.compile(r"\b(?:RAIN|RAINFALL|SHOWERS?|THUNDERSTORMS?|DRIZZLE|PRECIPITATION)\b")
    percent=re.compile(r"\bCHANCE OF (?:RAIN|PRECIPITATION|SHOWERS?)\s+(\d{1,3}) PERCENT\b")
    def exact(text):
        probabilities=list(map(int,percent.findall(text)))
        if len(probabilities)==1 and 0<=probabilities[0]<=100:return probabilities[0]
    if not old:return dict(mention_change=False,comparable=False,pct_change=False)
    prev,now=exact(old),exact(current)
    numeric=prev is not None and now is not None
    return dict(mention_change=bool(words_.search(old))!=bool(words_.search(current)),
                comparable=numeric,pct_change=bool(numeric and prev!=now))


def by_subject(w,archive):
    z=w["where"]
    if not z:return
    lo,hi=w["cut"],w["end"]
    usable=[d for d in archive if d["location"]==z and d["available"]<=lo]
    if not usable:return
    current=max(usable,key=lambda d:(d["available"],d["sent"],d["key"]))
    if not (lo<current["administrative"] and lo-current["available"]<12*CLOCK):return
    local=datetime.fromtimestamp(lo,ZoneInfo(ZONES[current["product"]][-1]))
    if local.date().isoformat()!=current["local"] or not current["evening"]:return
    # Match the literal TONIGHT period on the same local date, including an earlier superseded version.
    earlier=[d for d in usable if d["local"]==current["local"] and d["evening"] and
               d["sent"]<current["sent"] and d["printed"]<current["printed"] and
               d["available"]<current["available"]]
    previous=max(earlier,key=lambda d:(d["available"],d["sent"],d["key"]),default=None)
    changed=bool(previous and current["evening"]!=previous["evening"])
    evidence=[current["product"],current["zone"],current["key"],current["hash"],current["sent"],
              current["printed"],current["administrative"]]
    title="National Weather Service "+z+" zone forecast"
    doc=card("Local forecast publication","bulletin",current["available"],current["link"],title,
              current["body"],current["body"][:1400],scope=z,evidence=evidence)
    assert valid(doc,z,lo,hi)
    assert not valid(doc,z,current["available"]-1,hi) and not valid(doc,z+" other",lo,hi)
    assert not any(full(k)["content"]==doc["content"]for k in all_keys(w["task"],w["phase"],w["i"]))
    return doc,dict(changed=changed,available=doc["ts"],local=current["local"],declared=current["declaration"],
        prior=previous["key"]if previous else "",issued=current["key"],expires=current["administrative"],
        previous_text=previous["evening"]if previous else "",latest_text=current["evening"],
        old_sha=previous["hash"]if previous else "",new_sha=current["hash"])


def binding():
    return dict(code=sha(Path(__file__)),original={x.name:sha(x)for f in file_set()for x in (f,f.with_suffix(".json"))},
            sections=sha(LIB),appendix=sha(EXTRA_NOTE),setup=sha(MARK),windows=digest(list(subjects())),
            groups=list(EPOCHS),margin=GAP,admission="same local date TONIGHT, 12h freshness, unexpired UGC",
            definition="An edit means text changed for the same local evening, not an official amendment or new rainfall.")


@lru_cache(maxsize=1)
def confirmed():
    note=read(ISSUES)
    assert note["spec"]==binding() and note["full"]==sha(BOOK)
    for name,h in note["files"].items():assert sha(WIRES/name)==h
    return note


@lru_cache(maxsize=1)
def library():
    confirmed()
    return json.loads(gzip.decompress(BOOK.read_bytes()))


def build():
    if ISSUES.exists():return confirmed()
    from transformers import AutoTokenizer
    started=monotonic()
    WIRE_CACHE.mkdir(exist_ok=True,parents=True)
    records={};catalog={};locations={};traces=Counter();audit=[]
    stream=list(sources(traces))
    tokenizer=AutoTokenizer.from_pretrained(EMB,local_files_only=True)
    for w in subjects():
        match=by_subject(w,stream)
        item=dict(w,doc="",edition=False,changed=False)
        if match:
            d,detail=match
            uid=d["uid"]
            records[uid]=d
            locations[uid]=[(a,b)for a,b,_ in sections(tokenizer,d["body"])]
            item.update(doc=uid,edition=True,changed=detail["changed"])
            detail.update(wording(detail["previous_text"],detail["latest_text"]))
            audit.append(dict(id=w["id"],phase=w["phase"],doc=uid,**detail))
        assert w["id"]not in catalog
        catalog[w["id"]]=item
    assert len(catalog)==214 and len(records)==len(audit)
    files={"coverage.csv":table(WIRES/"coverage.csv",list(catalog.values())),
           "updates.csv":table(WIRES/"updates.csv",audit)}
    data_=dict(issues=records,offsets=locations,calendar=catalog)
    payload=gzip.compress(json.dumps(data_,sort_keys=True).encode(),mtime=0)
    if not BOOK.exists():BOOK.write_bytes(payload)
    assert BOOK.read_bytes()==payload
    counts=dict(issues=len(audit),paired=sum(bool(v["prior"])for v in audit),
                edited=sum(v["changed"]for v in audit),declared=sum(bool(v["declared"])for v in audit))
    counts.update({f:sum(v[f]for v in audit)for f in ("mention_change","comparable","pct_change")})
    publish(ISSUES,dict(spec=binding(),counts=counts,full=sha(BOOK),audit=dict(traces),files=files,
                        seconds=monotonic()-started,utc=utc()))
    return confirmed()


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--verify",action="store_true")
    opt=cli.parse_args()
    WIRES.mkdir(exist_ok=True,parents=True)
    with (WIRES/"ingest.lock").open("a+")as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        v=confirmed()if opt.verify else build()
        print(v["counts"],v["audit"])
