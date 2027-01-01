"""Schedules, not outcomes. Full publication text and explicitly planned auction/exercise days."""
from value_data import (CACHE,OUT,TASKS,SEED,SEEDS,SETUP,data,np,sha,Path,utc,read,publish,
                        monotonic,table,ArgumentParser,lru_cache)
from value_sources import save,clean
from value_purchaseschedulelinks import LINKS
from datetime import datetime,date,timedelta
from zoneinfo import ZoneInfo
from hashlib import sha256
from io import BytesIO
from pypdf import PdfReader
from collections import Counter
import value_purchaseschedulelinks,pypdf,re,time,requests

FOLDER=CACHE/'official_jp'
DEST=OUT/'field_guide'/'schedules'
RECEIPT=DEST/'complete.json'
ISSUER='Bank of Japan'
TITLE='Outright purchases of corporate bonds'
AREA=ZoneInfo('Asia/Tokyo')
DELAY=36
SUBJECT=re.compile(r'\boutright\s+purchases\s+of\s+corporate\s+bonds\b',re.I)
DATES=re.compile(r'\b(?:January|February|March|April|May|June|July|August|September|October|'
     r'November|December)\s+\d{1,2},\s+20\d\d\b')


def date_list(s):return [datetime.strptime(clean(x),'%B %d, %Y').date()for x in DATES.findall(s)]


def section(s,day):
    # A revision may also describe the operation in the preamble. Require a table header,
    # not just a match in the introductory paragraph.
    boundaries=[v for v in SUBJECT.finditer(s)if 'Auction Exercise' in clean(DATES.split(s[v.end():],1)[0])]
    if not boundaries or date_list(s)[:1]!=[day]or ISSUER not in clean(s[:440]):
        raise ValueError('inconsistent document identity')
    dates=date_list(s[boundaries[-1].end():])
    if len(dates)not in (4,6,8):raise ValueError('incomplete date pairs')
    pairs=list(zip(dates[::2],dates[1::2]))
    if len(set(pairs))!=len(pairs) or any(not (day<x<y<=day+timedelta(days=95))for x,y in pairs):
        raise ValueError('invalid interval')
    return pairs


def local(day):return datetime.combine(day,datetime.min.time(),tzinfo=AREA)


def availability(day,metadata):
    versions=[metadata.creation_date,metadata.modification_date]
    if any(not v or not v.tzinfo for v in versions):raise ValueError('unknown file time')
    dates=[v.astimezone(AREA)for v in versions]
    if any(v.date()>day for v in dates):raise ValueError('later version')
    return int((max(local(day),*dates)+timedelta(hours=DELAY)).timestamp())


def fetch(url,offline):
    if not re.fullmatch(r'https://www\.boj\.or\.jp/en/mopo/mpmdeci/mpr_20[12]\d/rel\d{6}[a-z]\.pdf',url):
        raise ValueError('unexpected location')
    checksum=LINKS[url][1];f=FOLDER/'source'/sha256(url.encode()).hexdigest()
    if not f.exists() and not offline:
        with requests.Session()as session:
            session.trust_env=False
            time.sleep(1.)
            r=session.get(url,timeout=(8,30),allow_redirects=False)
            if r.status_code!=200 or sha256(r.content).hexdigest()!=checksum:raise ValueError('unverified file')
            save(f,r.content)
    if sha(f)!=checksum:raise ValueError('changed source')
    return f.read_bytes()


def extract(url,offline):
    stamp,checksum=LINKS[url];day=date.fromisoformat(stamp)
    assert day.strftime('%y%m%d')in url
    pdf=PdfReader(BytesIO(fetch(url,offline)))
    pages=[p.extract_text(extraction_mode='layout')for p in pdf.pages]
    if len(pages)!=1 or len(clean(pages[0]))<500:raise ValueError('incomplete PDF')
    when=availability(day,pdf.metadata)
    full='\n'.join(pages)
    digest=sha256(full.encode()).hexdigest()
    pairs=section(full,day)
    save(FOLDER/'text'/(digest+'.txt'),full.encode())
    notes=[]
    for a,b in sorted(pairs):
        for operation,scheduled in [('auction',a),('exercise',b)]:
            dt=int(local(scheduled).timestamp())
            notes.append(dict(event=operation,date=scheduled.isoformat(),first=dt,last=dt+86400))
    return dict(issuer=ISSUER,title=TITLE,day=stamp,release=when,url=url,input=checksum,
         content=digest,characters=len(full),notes=notes)


def config():
    return dict(source=sha(Path(value_purchaseschedulelinks.__file__)),script=sha(Path(__file__)),
            data=sha(SETUP),extractor=pypdf.__version__,delay=DELAY,seed=SEED,seeds=list(SEEDS))


def effective(entries,cut):
    q=[(i,r)for i,r in enumerate(entries)if r['release']<cut]
    if not q:return -1
    assert len({v['release']for k,v in q})==len(q)
    return max(q,key=lambda x:x[1]['release'])[0]


def plan(entries,cut,start,end):
    # Days reflect scheduled dates in Tokyo. No assumed intraday operation time or transaction.
    assert cut<=start<end
    pos=effective(entries,cut)
    if pos<0:return -1,[]
    events=[r for r in entries[pos]['notes']if max(start,r['first'])<min(end,r['last'])]
    return pos,events


def body(row):
    p=FOLDER/'text'/(row['content']+'.txt')
    if sha(p)!=row['content']:raise ValueError('bad text checksum')
    return p.read_text()


@lru_cache(1)
def load():
    x=read(RECEIPT)
    assert x['spec']==config() and x['report']==sha(RECEIPT.with_suffix('.csv'))
    for r in x['items']:assert len(body(r))==r['characters']
    return x['items']


def run(offline):
    start=monotonic()
    if RECEIPT.exists():load();return
    rows=[]
    for url in sorted(LINKS):
        item=extract(url,offline)
        rows.append(item)
        print(utc(),item['day'],len(item['notes']),item['characters'],flush=True)
    assert all(a['release']<b['release']for a,b in zip(rows,rows[1:]))
    counts=[]
    for t in TASKS:
        d=data(t)
        for s in dict.fromkeys(d['stage']):
            q=np.flatnonzero(d['stage']==s)
            events=[plan(rows,int(d['times'][j]),int(d['start'][j]),int(d['end'][j]))for j in q]
            counts.append(dict(task=t,stage=s,n=len(q),eligible=sum(bool(a)for i,a in events),
                auction=sum(any(v['event']=='auction'for v in a)for i,a in events),
                exercise=sum(any(v['event']=='exercise'for v in a)for i,a in events)))
    publish(RECEIPT,dict(spec=config(),items=rows,utc=utc(),report=table(RECEIPT.with_suffix('.csv'),counts),
                         seconds=monotonic()-start))
    print(utc(),len(rows),sum(x['characters']for x in rows),Counter(n['event']for x in rows for n in x['notes']))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true');run(p.parse_args().offline)
