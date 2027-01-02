"""Fetch only the Board's archive listings and Chair Powell press-conference transcript files."""
from value_positionfiles import (OUT,CACHE,SEED,SEEDS,TASKS,Path,sha,digest,read,publish,table,utc,monotonic,
    np,lru_cache,ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,
    SESSION,save,hashkey,YEARS,requests,time,re,BytesIO,MAX_BYTES)
from value_sources import BeautifulSoup,PdfReader,clean
from urllib.parse import urljoin,urlsplit
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo
from fcntl import flock,LOCK_EX,LOCK_NB

AGENCY='https://www.federalreserve.gov'
INDEX='/monetarypolicy/'
LIBRARY=REPO/'transcripts'
AREA=ROOM/'transcripts'
BOOK=AREA/'inventory.json'
PAUSE=2.1
PRESS=re.compile(r'/monetarypolicy/fomcpresconf(20[0-9]{6})\.htm',re.I)
TRANSCRIPT=re.compile(r'/mediacenter/files/FOMCpresconf(20[0-9]{6})\.pdf',re.I)
BASE=ZoneInfo('America/New_York')


def annual(y):
    assert y in YEARS
    # The current calendar moves into the historical collection over time.
    return INDEX+('fomchistorical'+str(y)if y<2021 else 'fomccalendars')+'.htm'


def eligible(url):
    return (url in (annual(y)for y in YEARS) or
       any((m:=p.fullmatch(url))and int(m[1][:4])in YEARS for p in (PRESS,TRANSCRIPT)))


def links(blob,url,pattern):
    found={}
    for a in BeautifulSoup(blob,'html.parser').select('a[href]'):
        u=urlsplit(urljoin(AGENCY+url,a['href']))
        if u.scheme!='https' or 'https://'+u.netloc!=AGENCY or u.query:continue
        m=pattern.fullmatch(u.path)
        if not m:continue
        if pattern is TRANSCRIPT and 'transcript'not in clean(a.get_text()).lower():continue
        date_=datetime.strptime(m[1],'%Y%m%d')
        if date_.year in YEARS:
            assert found.setdefault(m[1],u.path)==u.path
    return found


def get(path,offline):
    assert eligible(path)
    name=LIBRARY/Path(path).name
    p=name.with_suffix(name.suffix+'.json')
    if not p.exists():
        if offline:raise FileNotFoundError(p)
        for j in range(4):
            try:
                time.sleep(PAUSE)
                r=SESSION.get(AGENCY+path,timeout=(9,40),allow_redirects=False)
                r.raise_for_status()
                if r.status_code!=200 or not r.content or len(r.content)>MAX_BYTES:
                    raise ValueError('source not available '+path)
                pdf=path.lower().endswith('.pdf')
                if pdf and not r.content.startswith(b'%PDF'):raise ValueError('pdf')
                if not pdf and b'<html'not in r.content.lower():raise ValueError('html')
                save(name,r.content)
                save(p,dict(url=AGENCY+path,utc=utc(),file=sha(name),length=len(r.content),
                       last_modified=r.headers.get('Last-Modified'),type=r.headers.get('Content-Type')))
                break
            except requests.RequestException:
                if j==3:raise
                time.sleep(2**j)
    d=read(p)
    assert d['url']==AGENCY+path and d['file']==sha(name)and d['length']==name.stat().st_size
    return name,d,sha(p)


def config():
    return dict(source=sha(Path(__file__)),seed=SEED,years=list(YEARS),guide=AGENCY,delay=PAUSE)


def crawl(offline):
    tic=monotonic()
    if BOOK.exists():validated();return
    files={};items={}
    for y in YEARS:
        url=annual(y);v,_,files[url]=get(url,offline)
        all_=links(v.read_bytes(),url,PRESS)
        meetings={date:u for date,u in all_.items()if date.startswith(str(y))}
        if not meetings:raise ValueError('refresh calendar index for year '+str(y))
        for date_,u in sorted(meetings.items()):
            origin,_,files[u]=get(u,offline)
            pdf=links(origin.read_bytes(),u,TRANSCRIPT)
            assert set(pdf)=={date_}
            k=pdf[date_]
            f,meta,files[k]=get(k,offline)
            items[date_]=dict(page=u,pdf=k)
            print(utc(),date_,len(items),meta['length'],round(monotonic()-tic,1),flush=True)
    publish(BOOK,dict(spec=config(),files=files,records=items,utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def validated():
    m=read(BOOK)
    assert m['spec']==config()
    for k,h in m['files'].items():assert get(k,True)[2]==h
    return m['records']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    LIBRARY.mkdir(parents=True,exist_ok=True)
    with (LIBRARY/'download.lock').open('a')as f:
        flock(f,LOCK_EX|LOCK_NB)
        crawl(a.offline)
