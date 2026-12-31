"""Archive public releases and explicitly preannounced dates. No inference from actual event times."""
from value_sources import (get,RAW,ROOT,ALLOWED,pdf_pages,save,hashkey,SESSION,clean,read,stamp,
                timezone,datetime,timedelta,BeautifulSoup,time,re,requests,json,gzip)
from datetime import date
from zoneinfo import ZoneInfo
from collections import Counter
from fcntl import flock,LOCK_NB,LOCK_EX

FOLDER=ROOT/'editions'
BUNDLE=FOLDER/'announced.json.gz'
RECEIPT=FOLDER/'announced.json.manifest'
NY=ZoneInfo('America/New_York')
PUBLISHED=('20180525','20190517','20200702','20210604')
YEAR=r'(?:19|20)\d{2}'
MONTH=r'(?:January|February|March|April|May|June|July|August|September|October|November|December)'
DATE=MONTH+r' \d{1,2}, '+YEAR
RANGE=re.compile(r'^('+MONTH+r') (\d{1,2})\s*[-–]\s*(?:('+MONTH+r') )?(\d{1,2})(?:, (\d{4}))?')
ALLOWED.add('fraser.stlouisfed.org')


def local(month,day,year):
    return datetime.strptime(f'{month} {day} {year}','%B %d %Y').replace(tzinfo=NY)


def day(s):
    return datetime.strptime(s,'%B %d, %Y').replace(tzinfo=timezone.utc)


def passage(when,last,value):
    assert last>when
    return dict(start=int(when.timestamp()),end=int(last.timestamp()),text=clean(value))


def document(issuer,title,text,spans,url,raw,pub,ver):
    ts=int((max(pub,ver)+timedelta(hours=36)).timestamp())
    assert len(text)>300
    return dict(uid=hashkey(url.encode()+raw),ts=ts,stream='announced',issuer=issuer,title=title,
            body=text,url=url,source_digest=hashkey(raw),content=hashkey(text.encode()),
            published=pub.date().isoformat(),edition=ver.date().isoformat(),
            spans=[row for row in spans if row['start']>ts],scope='tentative dates only')


def meetings(pub):
    submitted=datetime.strptime(pub,'%Y%m%d').replace(tzinfo=timezone.utc)
    url='https://www.federalreserve.gov/newsevents/pressreleases/monetary'+pub+'a.htm'
    raw=get(url,'fomc_'+pub+'.htm')
    web=BeautifulSoup(raw,'lxml')
    whole=clean(web.get_text(' '))
    visible=web.select_one('#article')
    text=clean(visible.get_text(' '))
    assert day(re.search(DATE,text[:70])[0])==submitted
    edition=day(re.search('Last Update: ('+DATE+')',whole)[1])
    year=submitted.year+1
    assert 'tentative meeting schedule for '+str(year) in text
    rows=[]
    for node in visible.select('p,li'):
        line=clean(node.get_text(' '))
        m=RANGE.match(line)
        if not m:continue
        first=local(m[1],m[2],int(m[5]or year))
        last=local(m[3] or m[1],m[4],first.year)+timedelta(days=1)
        assert (last-first).days==2
        if not rows or rows[-1]['start']!=int(first.timestamp()):
            rows.append(passage(first,last,line))
    assert len(rows)>=8
    return document('FOMC','Tentative Federal Open Market Committee meeting schedule for '+str(year),
                     text,rows,url,raw,submitted,edition)


def releases(month):
    name='bls_employnews_'+month+'.pdf'
    url='https://fraser.stlouisfed.org/files/docs/releases/bls/'+name
    raw=get(url,name,True)
    edition,pages=pdf_pages(raw)
    text='\n'.join(pages)
    primary=clean(text[:1400])
    if 'embargoed' not in primary[:220].lower() or 'employment situation' not in primary.lower():
        raise ValueError('issuer or edition uncertain')
    release=day(re.search(DATE,primary[:290])[0])
    reference=datetime.strptime(month,'%Y%m').replace(tzinfo=timezone.utc)
    if not 0<(release-reference).days<55 or (edition-release).days>14:
        raise ValueError('revision or date conflict')
    rows=[]
    txt=clean(text)
    pattern=r'The Employment Situation for [\w ]{3,25} is scheduled to be released on \w+, ('+DATE+r'),? at 8:30 a\.m\. \(E[DS]?T\)'
    for m in re.finditer(pattern,txt,re.I):
        first=day(m[1]).replace(hour=8,minute=30,tzinfo=NY)
        rows.append(passage(first,first+timedelta(minutes=1),m[0]))
    return document('BLS','Employment situation, US unemployment and nonfarm payrolls, '+reference.strftime('%B %Y'),
                     text,rows,url,raw,release,edition)


def run():
    if RECEIPT.exists():
        assert read(RECEIPT)['hash']==hashkey(BUNDLE.read_bytes())
        return
    tic=time.monotonic()
    inputs=[(meetings,day)for day in PUBLISHED]+[(releases,f'{year}{m:02d}')
        for year in range(2018,2022) for m in range(1,13) if 201812<=100*year+m<=202111]
    documents={};excluded={}
    for load,key in inputs:
        dest=FOLDER/'calendar'/(key+'.json')
        if dest.exists():
            d=read(dest)
        else:
            try:
                d=load(key)
            except (AttributeError,TypeError,ValueError,IndexError,requests.RequestException) as exc:
                excluded[key]=str(exc)[:140]
                print(stamp(),key,'not admitted',excluded[key])
                continue
            save(dest,d)
        documents[d['uid']]=d
        print(stamp(),key,d['issuer'],d['published'],len(d['body']),len(d['spans']))
    assert sum(a['issuer']=='FOMC'for a in documents.values())==len(PUBLISHED)
    assert sum(a['issuer']=='BLS'for a in documents.values())>0
    save(BUNDLE,gzip.compress(json.dumps(documents,sort_keys=True).encode(),mtime=0))
    save(RECEIPT,dict(hash=hashkey(BUNDLE.read_bytes()),excluded=excluded,utc=stamp(),
        seconds=time.monotonic()-tic,documents=dict(Counter(a['issuer']for a in documents.values())),
        announced=sum(len(a['spans'])for a in documents.values()),
        parser=hashkey(__import__('pathlib').Path(__file__).read_bytes())))


if __name__=='__main__':
    FOLDER.mkdir(exist_ok=True,parents=True)
    with (FOLDER/'calendar.lock').open('a+')as f:
        flock(f,LOCK_EX|LOCK_NB)
        run()
