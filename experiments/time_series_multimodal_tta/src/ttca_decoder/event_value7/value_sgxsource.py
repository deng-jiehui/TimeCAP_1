"""Cache public exchange settlement files for local academic use. No dataset outcomes or private endpoints."""
from value_data import CACHE,OUT,sha,Path,read,digest,utc,monotonic,publish,table,ArgumentParser,SEED,SEEDS
from value_sources import save
from datetime import date,datetime,timedelta,timezone
from fcntl import flock,LOCK_EX,LOCK_NB
from io import BytesIO
from zipfile import ZipFile
from collections import Counter
import csv,requests,time,json

DIR=CACHE/'policy_documents'/'sgx_settlements'
AREA=OUT/'external_rates'/'singapore'
DONE=AREA/'archive.json'
PAGE='https://www.sgx.com/research-education/derivatives'
LINK='https://links.sgx.com/1.0.0/derivatives-daily/{}/FUTURE.zip'
LICENSE='Local personal non-commercial research. Do not republish the data.'
ID='d_8ef23381f9417e4d4254ee8b4dcdb176'
MOM='https://data.gov.sg/api/action/datastore_search?resource_id='+ID+'&limit=500'
MOMFILE=DIR/'MOM.json'
FIRST=5625
LAST=6364
MAXDATE=date(2022,1,6)
COLUMNS='DATE,COM,COM_MM,COM_YY,OPEN,HIGH,LOW,CLOSE,SETTLE,VOLUME,OINT,SERIES'.split(',')
DELAY=.69
TRIES=3
SG=timezone(timedelta(hours=8))
# Working days for 2019 use the published Singapore public holiday and substitute Monday calendar.
FIXED=('01-01','02-05','02-06','04-19','05-01','05-20','06-05','08-09','08-12','10-28','12-25')
HEADER='https://asean.org/wp-content/uploads/2018/12/4.-ASEAN-National-Holidays-2019.pdf#page=4'


def download(client,url):
    for attempt in range(TRIES):
        if attempt:time.sleep(3.0*(attempt+1))
        try:
            r=client.get(url,timeout=(7,25))
            if r.status_code in (404,410):return None
            if 400<=r.status_code<500:r.raise_for_status()
            if r.status_code>=500 and attempt<TRIES-1:continue
            r.raise_for_status()
            if not r.content:raise ValueError('empty archive')
            return r.content
        except (requests.Timeout,requests.ConnectionError):
            if attempt+1>=TRIES:raise


def calendar(doc):
    assert doc['success'] and doc['result']['resource_id']==ID
    days={date.fromisoformat('2019-'+x)for x in FIXED}
    for x in doc['result']['records']:
        d=date.fromisoformat(x['date'])
        if date(2020,1,1)<=d<=MAXDATE:days.add(d)
    assert all(sum(d.year==y for d in days)>=11 for y in (2019,2020,2021))
    assert date(2022,1,1)in days
    return days


def next_business(d,rest):
    v=d+timedelta(days=1)
    while v.weekday()>=5 or v in rest:v+=timedelta(days=1)
    return v


def visible(d,archive_time,rest):
    # The exact historical instant is unknown. Use the later of the publisher's next-business-day
    # rule plus one hour and the file's local modification stamp interpreted conservatively as UTC.
    v=next_business(d,rest)
    schedule=datetime(v.year,v.month,v.day,15,tzinfo=SG)
    clock=datetime(*archive_time,tzinfo=timezone.utc)+timedelta(hours=1)
    return int(max(schedule,clock).timestamp())


def contents(buf):
    with ZipFile(BytesIO(buf))as z:
        members=z.infolist()
        assert len(members)==1
        info=members[0]
        assert info.file_size<=4*1024**2 and info.filename.lower().endswith(('.txt','.csv'))
        raw=z.read(info).decode('utf-8-sig')
    rows=csv.reader(raw.splitlines())
    head=[v.strip()for v in next(rows)]
    assert head==COLUMNS,(info.filename,head)
    content=[[s.strip()for s in r]for r in rows if r]
    # A holiday can have a header but no quotes. Do not infer a session date from its filename.
    if not content:return None,info,[]
    assert all(len(r)==len(COLUMNS) for r in content)
    dates={r[0]for r in content}
    assert len(dates)==1
    d=datetime.strptime(next(iter(dates)),'%Y%m%d').date()
    return d,info,content


def retrieve(i,s,offline,rest):
    url=LINK.format(i)
    p=DIR/(str(i)+'.zip')
    if not p.exists():
        if offline:raise FileNotFoundError(p)
        time.sleep(DELAY)
        b=download(s,url)
        if b is None:return dict(id=i,link=url,status='missing')
        d,info,rows=contents(b)
        save(p,b)
    else:d,info,rows=contents(p.read_bytes())
    if d is None:
        return dict(id=i,link=url,status='empty',file=p.name,member=info.filename,sha=sha(p))
    if d>MAXDATE:return dict(id=i,link=url,status='outside')
    return dict(id=i,link=url,status='present',file=p.name,member=info.filename,day=d.isoformat(),
            available=visible(d,info.date_time,rest),modified=list(info.date_time),rows=len(rows),
            matches=sum(v[1]=='NK' for v in rows),sha=sha(p))


def setup(rest):
    return dict(code=sha(Path(__file__)),first=FIRST,last=LAST,source=PAGE,calendar=MOM,prior=HEADER,
        use=LICENSE,rest=sorted(map(str,rest)),seed=SEED,seeds=list(SEEDS),latest=str(MAXDATE),
        minimum_delay_seconds=3600)


def validate():
    r=read(DONE)
    assert r['spec']==setup(calendar(read(MOMFILE)))
    rows=r['files']
    assert [v['id']for v in rows]==list(range(FIRST,LAST+1))
    assert digest(rows)==r['digest']
    for v in rows:
        if v['status']in ('present','empty'):assert v['sha']==sha(DIR/v['file'])
    return rows


def run(offline=False):
    tic=monotonic();DIR.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (DIR/'download.lock').open('a+')as lock,requests.Session()as s:
        flock(lock,LOCK_EX|LOCK_NB);s.trust_env=False
        if DONE.exists():validate();return
        if not MOMFILE.exists():
            if offline:raise FileNotFoundError(MOMFILE)
            b=download(s,MOM);calendar(json.loads(b));save(MOMFILE,b)
        rest=calendar(read(MOMFILE));cfg=setup(rest)
        rows=[];count=Counter()
        for i in range(FIRST,LAST+1):
            record=retrieve(i,s,offline,rest)
            rows.append(record);count[record['status']]+=1
            if len(rows)==1 or not len(rows)%25 or i==LAST:
                print(utc(),i,len(rows),'/',LAST-FIRST+1,dict(count),round(monotonic()-tic,1),flush=True)
        assert count['present']>0
        publish(DONE,dict(spec=cfg,files=rows,digest=digest(rows),utc=utc(),seconds=monotonic()-tic))
        validate()


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true')
    run(p.parse_args().offline)
