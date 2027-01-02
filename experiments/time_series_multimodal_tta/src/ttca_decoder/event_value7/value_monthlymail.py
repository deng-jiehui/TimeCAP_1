"""Read the original Japanese Statistics Bureau newsletters in date order, without forecast inputs."""
from value_sources import (SESSION,RAW,save,stamp,hashkey,read,
       time,re,json,Path,BeautifulSoup,urlsplit,urljoin,requests,datetime,timezone)
from argparse import ArgumentParser
from datetime import date
from collections import Counter

BASE='https://www.stat.go.jp/info/mail/'
START=date(2019,1,1)
END=date(2022,1,7)
PILOT='pdf/20201120_no1295.pdf'
STORE=RAW/'statistics_mail'
MEMBER=re.compile(r'pdf/((?:2019|202[01])\d{4})_no(\d{4})\.pdf')
INDEX=re.compile(r'back_(?:2019|202[01])\.html')
MARK=STORE/'ledger.json'
WAIT=1.


def local(file):
    assert MEMBER.fullmatch(file)or INDEX.fullmatch(file)
    return STORE/file


def obtain(file,fetch):
    path=local(file);note=path.with_suffix(path.suffix+'.receipt')
    origin=urljoin(BASE,file)
    if not note.exists():
        if not fetch:raise FileNotFoundError(file)
        for retry in (0,1,2):
            time.sleep(WAIT*(1+retry*3))
            try:
                r=SESSION.get(origin,timeout=(12,38),allow_redirects=False)
                if r.status_code in (404,410):break
                r.raise_for_status()
                if file.endswith('.pdf'):assert r.content[:5]==b'%PDF-'
                else:assert b'</html>'in r.content.lower()
                assert r.url==origin and r.status_code==200
                save(path,r.content)
                break
            except requests.RequestException:
                if retry==2:raise
        save(note,dict(url=origin,utc=stamp(),status=r.status_code,
               digest=hashkey(r.content)if r.status_code==200 else ''))
    info=read(note)
    assert origin==info['url']and info['status']in (200,404,410)
    if info['status']!=200:return None
    raw=path.read_bytes();assert hashkey(raw)==info['digest']
    return raw


def catalogue(raw):
    soup=BeautifulSoup(raw,'html.parser');names=set()
    for a in soup.select('a[href]'):
        url=urljoin(BASE,a['href'])
        if not url.startswith(BASE):continue
        suffix=url[len(BASE):]
        m=MEMBER.fullmatch(suffix)
        if m and START<=datetime.strptime(m[1],'%Y%m%d').date()<END:
            names.add(suffix)
    return sorted(names)


def manifest(fetch=False):
    tic=time.monotonic();records={};status=Counter();files=[]
    for year in range(START.year,END.year):
        file=f'back_{year}.html'
        data=obtain(file,fetch);entries=catalogue(data)
        assert entries and all(f'pdf/{year}'in x for x in entries)
        records[file]=hashkey(data);files.extend(entries)
    assert PILOT in files and len(files)==len(set(files))
    for i,file in enumerate(files,1):
        body=obtain(file,fetch)
        status['ok'if body else 'missing']+=1
        records[file]=hashkey(body)if body else ''
        if i%25==0:print(stamp(),i,len(files),file,status,flush=True)
    spec=dict(url=BASE,files=records,start=START.isoformat(),end=END.isoformat(),
              downloader=hashkey(Path(__file__).read_bytes()),wait=WAIT)
    if not MARK.exists():save(MARK,dict(spec=spec,utc=stamp(),seconds=time.monotonic()-tic))
    assert read(MARK)['spec']==spec
    return files


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--fetch',action='store_true')
    print(stamp(),len(manifest(p.parse_args().fetch)))
