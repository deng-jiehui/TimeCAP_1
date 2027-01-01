"""Record printed economic releases. Calendars are built only from a *preceding* published announcement."""
from value_sources import (save,read,hashkey,SESSION,stamp,datetime,timedelta,timezone,
      BeautifulSoup,re,clean,requests,gzip,json,time,io,PdfReader,Path)
from value_calendar import DATE,NY,day,passage
from value_data import SEED,CACHE,OUT,utc,sha,digest,publish,table,Counter,monotonic
from fcntl import flock,LOCK_EX,LOCK_NB

ROOT=CACHE/'scratch'/'macro'
HOST='https://fraser.stlouisfed.org'
INDEX=HOST+'/title/united-states-department-commerce-news-6148?browse=2020s'
ARCHIVE=HOST+'/files/docs/publications/bea/newsreleases/'
STORE=OUT/'archive/economic'
BEGIN='2019-01-01'
END='2022-01-07'
URLS=STORE/'index.json'
LOCKED=STORE/'complete.json'
CATALOG=CACHE/'editions/commerce.json.gz'
HOUR=3600
PREFIXES=('personal income and outlays','gross domestic product','u.s. international trade in goods and services')
NEXT=r'(?:next release(?: date)?|the next release)(?:\s*[:,])?\s*(?:\w+,\s*)?('+DATE+r'),?\s+at\s+8:30\s*a\.\s*m\.\s*E[DS]?T'
TIME=r"^D:(\d{14})([+-])(\d{2})'?(\d{2})'?$"
UTC=timezone.utc


def fetch(url,label):
    assert Path(label).name==label and url.startswith(HOST+'/')
    path=ROOT/label
    entry=path.with_suffix(path.suffix+'.receipt')
    if path.exists():
        raw=path.read_bytes()
        if entry.exists():
            known=read(entry)
            assert known['url']==url and known['sha']==hashkey(raw)
        else:save(entry,dict(url=url,sha=hashkey(raw),origin='prior archive inspection'))
        return raw
    for pause in (1.,5.,16.):
        time.sleep(pause)
        try:
            with SESSION.get(url,timeout=(8,23),allow_redirects=False)as r:
                if r.status_code in (403,429):raise RuntimeError('source refused request')
                if r.status_code in (404,410):raise ValueError('missing')
                if r.status_code!=200:raise requests.RequestException('HTTP '+str(r.status_code))
                raw=r.content
                if len(raw)>24*1024**2:raise ValueError('size')
                if label.endswith('.pdf')and not raw.startswith(b'%PDF'):raise ValueError('unexpected document')
                if label.endswith('.html')and b'html'not in raw[:1200].lower():raise ValueError('expected index')
                save(path,raw)
                save(entry,dict(url=url,sha=hashkey(raw),origin=utc()))
                return raw
        except requests.RequestException:
            if pause==16.:raise


def dates():
    raw=fetch(INDEX,'bea.html').decode()
    s=next(l for l in raw.splitlines()if 'var browseByData =' in l)
    obj=json.JSONDecoder().raw_decode(s.split(' = ',1)[1])[0]
    for mark in ('2010s','2020s'):
        for r in obj[mark]['items']:
            if not re.match(r'^20(19|20|21)-',str(r['sortOrder'])):continue
            name=clean(r['name'])
            if not name.lower().startswith(PREFIXES):continue
            if re.match(r'^gross domestic product (?:by|for|of) ',name,re.I):continue
            if not r['url'].startswith('/title/united-states-department-commerce-news-6148/'):continue
            yield dict(title=name,link=HOST+r['url'],key=r['id'])


def directory():
    config=dict(url=INDEX,version=sha(Path(__file__)),seed=SEED)
    if URLS.exists():
        doc=read(URLS)
        assert doc['spec']==config
        return doc['editions']
    started=monotonic()
    rows=[];reasons=Counter()
    for i,x in enumerate(dates()):
        try:
            key=x['link'].rsplit('/',1)[1]+'.html'
            page=fetch(x['link'],key)
            parsed=BeautifulSoup(page,'lxml')
            meta={t['name']:t.get('content','')for t in parsed.select('meta[name^=citation]')}
            when=meta.get('citation_date','')
            if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',when) or not BEGIN<=when<END:raise ValueError('no date')
            name='bea_newsreleases_'+when.replace('-','')+'.pdf'
            rows.append(dict(x,date=when,folder=key,sheet=hashkey(page),url=ARCHIVE+name,name=name))
        except ValueError as e:reasons[str(e)]+=1
        if i%20==0:print(utc(),'index',i,len(rows),dict(reasons))
    assert len(rows)>0
    publish(URLS,dict(spec=config,editions=rows,missing=dict(reasons),seconds=monotonic()-started,utc=utc()))
    return rows


def timestamp(v):
    m=re.fullmatch(TIME,str(v))
    if m is not None:
        hours,mins=int(m[3]),int(m[4])
        if hours>14 or mins>59:raise ValueError('invalid timezone')
        off=timedelta(hours=hours,minutes=mins)*(1 if m[2]=='+'else -1)
        return datetime.strptime(m[1],'%Y%m%d%H%M%S').replace(tzinfo=timezone(off)).astimezone(UTC)
    if not re.match('D:[0-9]{8}',str(v)):raise ValueError('unknown edition')
    return datetime.strptime(str(v)[2:10],'%Y%m%d').replace(tzinfo=UTC)+timedelta(hours=36)


def embargo(first):
    s=clean(first).upper()
    m=re.search(r'EMBARGOED UNTIL RELEASE AT 8:30 A\.M\. (E[SD]T), [A-Z]+, ('+DATE+r')\b',s[:380],re.I)
    if m is None:raise ValueError('unspecified embargo')
    value=day(m[2]).replace(hour=8,minute=30,tzinfo=NY)
    if value.tzname()!=m[1]:raise ValueError('offset conflict')
    return value.astimezone(UTC)


def bulletin(entry):
    raw=fetch(entry['url'],entry['name'])
    doc=PdfReader(io.BytesIO(raw),strict=False)
    props=doc.metadata or {}
    revisions=[timestamp(props[k]) for k in ('/CreationDate','/ModDate')if k in props]
    # Several PDFs use an XRef stream as their top-level metadata. Require a revision
    # timestamp and take the latest, including an updated XMP packet where present.
    for x in re.findall(rb'/(?:CreationDate|ModDate)\s*\((D:[^)]{4,30})\)',raw):
        revisions.append(timestamp(x.decode('ascii')))
    for x in re.findall(rb'<xmp:(?:ModifyDate|CreateDate|MetadataDate)>([^<]+)</xmp:',raw):
        date=datetime.fromisoformat(x.decode('ascii').replace('Z','+00:00'))
        revisions.append(date.astimezone(UTC)if date.tzinfo is not None else
                         date.replace(tzinfo=UTC)+timedelta(hours=14))
    if not revisions or not 1<=len(doc.pages)<=80:raise ValueError('unknown edition')
    first=clean(doc.pages[0].extract_text()or '')
    release=embargo(first)
    if str(release.date())!=entry['date']:raise ValueError('printed date disagreement')
    version=max(revisions)
    if version-release>timedelta(days=14):raise ValueError('late revision')
    # Last dated revision and embargo, followed by a one-hour publication buffer.
    cutoff=int(max(version,release).timestamp())+HOUR
    if not BEGIN<=str(datetime.fromtimestamp(cutoff,UTC).date())<END:raise ValueError('out of range')
    if 'BEA'not in first[:430]:raise ValueError('issuer mismatch')
    if not any(term in first.lower()for term in PREFIXES):raise ValueError('unknown subject')
    name=next(v for v in PREFIXES if entry['title'].lower().startswith(v))
    if name not in first.lower():raise ValueError('different title')
    pages=[first]+[clean(p.extract_text()or '')for p in list(doc.pages)[1:]]
    if any(not p for p in pages):raise ValueError('missing page text')
    body='\n'.join(pages)
    ts={}
    for m in re.finditer(NEXT,body,re.I):
        valid=day(m[1]).replace(hour=8,minute=30,tzinfo=NY)
        if valid.tzname()!=m[0][-3:].upper():continue
        if not cutoff<int(valid.timestamp())<=cutoff+70*24*HOUR:continue
        ts[int(valid.timestamp())]=passage(valid,valid+timedelta(minutes=1),m[0])
    return dict(issuer='BEA',url=entry['url'],title=entry['title'],family=name,
       ts=cutoff,published=int(release.timestamp()),revision=int(version.timestamp()),spans=list(ts.values()),
       stream='economic',source_digest=hashkey(raw),index=entry['sheet'],content=hashkey(body.encode()),body=body)


def compile_():
    tic=monotonic()
    if LOCKED.exists():
        meta=read(LOCKED)
        assert meta['parser']==sha(Path(__file__))and meta['sha']==sha(CATALOG)
        return
    assert not (OUT/'frozen.json').exists()
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'economic.lock').open('a+')as m:
        flock(m,LOCK_EX|LOCK_NB)
        rows=directory()
        out={};log=[]
        for i,x in enumerate(rows):
            name=ROOT/'parsed'/sha(Path(__file__))/(x['key']+'.json')
            if not name.exists():
                try:doc=dict(state='available',value=bulletin(x))
                except (ValueError,KeyError,IndexError) as e:doc=dict(state=str(e))
                save(name,doc)
            doc=read(name)
            if doc['state']=='available':
                raw=doc['value']
                assert raw['source_digest']==sha(ROOT/x['name'])
                out[digest(raw)]=raw
            log.append(dict(item=x['key'],release=x['date'],state=doc['state']))
            if i%10==0:print(utc(),'release',i,'of',len(rows),len(out))
        save(CATALOG,gzip.compress(json.dumps(out,sort_keys=True).encode(),mtime=0))
        counts=dict(Counter(x['state']for x in log))
        print(utc(),counts,'tentative schedules',sum(len(v['spans'])for v in out.values()))
        publish(LOCKED,dict(parser=sha(Path(__file__)),source=sha(URLS),sha=sha(CATALOG),counts=counts,
             inventory=table(STORE/'editions.csv',log),utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':compile_()
