"""Collect only actual minutes attachments linked by the Board's dated press releases."""
from value_pressfiles import (OUT,CACHE,SEED,SEEDS,TASKS,Path,sha,digest,read,publish,table,utc,monotonic,
    np,lru_cache,ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,
    SESSION,save,hashkey,YEARS,requests,time,re,BytesIO,MAX_BYTES,AGENCY,PAUSE,BASE,
    BeautifulSoup,PdfReader,clean,flock,LOCK_EX,LOCK_NB,urljoin,urlsplit,parsedate_to_datetime)
from value_board import DIRECTORY as SOURCE,ARCHIVED,START,STOP,instant,fetch,DOMAIN
import value_board,value_pressfiles,gzip,json

DIRECTORY=REPO/'minutes_releases'
AREA=ROOM/'minutes_releases'
NOTE=AREA/'inventory.json'
ATTACHMENT=re.compile(r'/monetarypolicy/files/fomcminutes(20[0-9]{6})\.pdf',re.I)
RELEASE='Minutes of the Federal Open Market Committee'
CLOCK=re.compile(r'For release at (\d{1,2}:\d{2}) (a|p)\.m\. (EST|EDT)\b',re.I)


def entry(html,meta,posted):
    a=BeautifulSoup(html,'html.parser').find(id='article')
    if not a or RELEASE.lower()not in clean(a.get_text(' ')).lower():return None
    body=clean(a.get_text(' '))
    m=CLOCK.search(body)
    assert m and body.startswith(posted.strftime('%B %d, %Y'))
    at=datetime.strptime(posted.strftime('%Y%m%d')+m[1]+m[2].upper()+'M','%Y%m%d%I:%M%p').replace(tzinfo=BASE)
    assert at.tzname()==m[3]and at==posted
    links=set()
    for link in a.select('a[href]'):
        u=urlsplit(urljoin(meta['url'],link['href']))
        if 'https://'+u.netloc!=AGENCY or u.scheme!='https'or u.query or u.fragment:continue
        if ATTACHMENT.fullmatch(u.path):links.add(u.path)
    assert len(links)==1
    target=links.pop()
    event=ATTACHMENT.fullmatch(target)[1]
    assert datetime.strptime(event,'%Y%m%d').date()<posted.date()
    return dict(issuer=AGENCY,release=meta['url'],release_hash=meta['sha256'],published=int(at.timestamp()),
              release_day=posted.strftime('%Y%m%d'),meeting=event,asset=target)


def sources():
    _,blob=fetch('press',DOMAIN['press'],True)
    output={}
    for item in json.loads(blob):
        if 'd'not in item or len(item['d'].split())<2:continue
        name=Path(item.get('l','')).stem
        if not re.fullmatch(r'monetary20\d{6}[a-z]',name):continue
        stamp=instant(item['d'])
        if not START<=stamp.date()<STOP:continue
        url=urljoin(AGENCY,item['l'])
        meta,html=fetch(name,url,True)
        if html is None:continue
        e=entry(html,meta,stamp)
        if e is None:continue
        assert output.setdefault(e['meeting'],e)==e
    return dict(sorted(output.items()))


def download(item,offline):
    part=item['asset']
    assert ATTACHMENT.fullmatch(part)[1]==item['meeting']
    p=DIRECTORY/Path(part).name;f=p.with_suffix('.json')
    if not f.exists():
        if offline:raise FileNotFoundError(f)
        for j in range(4):
            time.sleep(PAUSE+2**j-1)
            try:
                r=SESSION.get(AGENCY+part,timeout=(10,50),allow_redirects=False)
                if r.status_code in (403,429):raise RuntimeError(f'service limit {r.status_code}')
                r.raise_for_status()
                if r.status_code!=200 or not r.content.startswith(b'%PDF') or len(r.content)>MAX_BYTES:
                    raise ValueError('unexpected attachment')
                if p.exists():assert p.read_bytes()==r.content
                else:save(p,r.content)
                save(f,dict(item=item,url=AGENCY+part,body=sha(p),size=p.stat().st_size,
                            modified=r.headers.get('Last-Modified'),utc=utc()))
                break
            except requests.RequestException:
                if j==3:raise
    note=read(f)
    assert note['item']==item and note['body']==sha(p)and note['url']==AGENCY+part
    return p,note,sha(f)


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),source=sha(ARCHIVED),start=str(START),
        end=str(STOP),pause=PAUSE,programs=[sha(Path(m.__file__))for m in (value_board,value_pressfiles)])


def gather(offline):
    tic=monotonic();d=sources();cfg=spec()
    assert d
    files={}
    for k,v in d.items():
        f,m,files[k]=download(v,offline)
        print(utc(),k,v['release_day'],m['size'],m['modified'],round(monotonic()-tic,1),flush=True)
    if not NOTE.exists():publish(NOTE,dict(spec=cfg,files=files,releases=d,utc=utc(),seconds=monotonic()-tic))
    q=read(NOTE)
    assert q['spec']==cfg and q['releases']==d and q['files']==files


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('list','fetch','verify'))
    a=p.parse_args()
    if a.mode=='list':
        x=sources();print(utc(),len(x),list(x))
    else:
        DIRECTORY.mkdir(parents=True,exist_ok=True)
        with (DIRECTORY/'transfer.lock').open('a')as g:
            flock(g,LOCK_EX|LOCK_NB)
            gather(a.mode=='verify')
