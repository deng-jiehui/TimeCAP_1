"""Parse original September US release calendars. Dates represent plans, never realized surprises."""
from value_data import (TASKS,SEED,OUT,CACHE,DAY,read,sha,publish,np,Counter,defaultdict,lru_cache,
                        monotonic,utc,table,digest,Path,ArgumentParser)
from value_sequences import AREA
from value_sources import (get,hashkey,ALLOWED,pdf_pages,datetime,timezone,io,PdfReader)
from datetime import date,timedelta
from zoneinfo import ZoneInfo
import re

DIRECTORY=AREA/'announcements'
MANIFEST=DIRECTORY/'us.json'
ZONE=ZoneInfo('America/New_York')
DIGESTS={
    2019:'53cf62915b240ab4daee731ee0bebf48587124709e0c514b2e1bcf49ddd5c42e',
    2020:'98d20caa70f8ff320ae14ca06a2eb4035521b31a8bf51ac3931bda27dcd016ed',
    2021:'f26ef237fc9ce0ab0e6d72f5ceabe6fc3dbd3a11707e177d2771104acb7a1d72',
    2022:'9eee0f10aeb3c2727ace0d090755b9f5261f3c86d18e3ce4a1e01f5b6e68e0c2'}
TOPICS=('The Employment Situation','Consumer Price Index','New Residential Construction',
        'New Residential Sales','Advance Monthly Sales for Retail and Food Services',
        'Industrial Production and Capacity Utilization','U.S. Import and Export Price Indexes',
        'Gross Domestic Product')
PUBLISHER='US Office of Management and Budget'


def pdf(y):
    host=('trump'if y==2020 else 'biden')+'whitehouse.archives.gov'
    ALLOWED.add(host)
    sep=''if y==2019 else '_'
    url=f'https://{host}/wp-content/uploads/{y-1}/09/pfei_schedule_release{sep}dates_{y}.pdf'
    file=CACHE/'scratch'/f'pfei{y}.pdf'
    raw=file.read_bytes()if file.is_file()else get(url,f'omb_schedule_{y}.pdf',True)
    assert hashkey(raw)==DIGESTS[y]
    return raw,url


def monthly(y,name,text):
    match=list(re.finditer(re.escape(name)+r'[^)]{0,111}\)\s+(.+?)(?= [A-Z][a-zA-Z.]{1,})',text,re.I))
    assert len(match)==1,(name,y,len(match))
    excerpt=match[0][0].rstrip(' I')
    paragraph=match[0][1].rstrip(' I')
    if name=='Gross Domestic Product':
        paragraph=re.sub(r"\s+[1-4]Q['’]\d{2}",'',paragraph)
    # The first January cell of the 2020 jobs schedule is split into its two digits by PDF extraction.
    if name=='The Employment Situation'and y==2020 and paragraph.startswith('1 0 '):
        paragraph='10 '+paragraph[4:]
    assert re.fullmatch(r'\d{1,2}( \d{1,2}){11}',paragraph),(name,y,paragraph)
    days=[]
    for i,v in enumerate(paragraph.split(),1):
        local=date(y,i,int(v))
        assert local.weekday()<5,(name,local)
        days.append(local.isoformat())
    return days,excerpt


def parse(y):
    raw,url=pdf(y)
    doc=PdfReader(io.BytesIO(raw))
    modified=doc.metadata.modification_date
    created=doc.metadata.creation_date
    assert created<=modified and modified.year==y-1 and modified.month==9
    # Conservative appearance date for the September version, independent of any event outcome.
    available=datetime(y-1,12,1,tzinfo=ZONE)
    assert modified+timedelta(days=30)<available
    pages=[' '.join(p.extract_text().replace('\u00ad','').split())for p in doc.pages]
    text=' '.join(pages)
    assert 'PRINCIPAL FEDERAL ECONOMIC INDICATORS FOR '+str(y) in text
    scheduled={}
    for topic in TOPICS:
        days,excerpt=monthly(y,topic,text)
        page,=[i+1 for i,p in enumerate(pages)if excerpt in p]
        scheduled[topic]=dict(dates=days,line=excerpt,page=page)
    return dict(year=y,issuer=PUBLISHER,url=url,version=modified.isoformat(),posted=int(available.timestamp()),
               full=pages,sha=DIGESTS[y],plans=scheduled)


def config():
    return dict(files={str(y):v for y,v in DIGESTS.items()},topics=list(TOPICS),parser=sha(Path(__file__)),
                seed=SEED,buffer='December 1 following the original September posting, Eastern')


def build():
    start=monotonic()
    if MANIFEST.exists():
        assert read(MANIFEST)['spec']==config()
        return
    assert not (OUT/'frozen.json').exists()
    annual={};counts=[]
    for y in DIGESTS:
        f=CACHE/'schedules'/f'plan_{y}.json'
        if not f.exists():publish(f,dict(spec=config(),record=parse(y)))
        item=read(f)
        assert item['spec']==config()
        annual[str(y)]=sha(f)
        d=item['record']
        planned=[v for p in d['plans'].values()for v in p['dates']]
        row=dict(year=y,source=d['url'],sha=d['sha'],modified=d['version'],posted=d['posted'],
                 releases=len(planned),days=len(set(planned)),pages=len(d['full']))
        counts.append(row)
        print(utc(),y,row['releases'],row['days'],'distinct days')
    publish(MANIFEST,dict(spec=config(),annual=annual,table=table(MANIFEST.with_suffix('.csv'),counts),
                     utc=utc(),seconds=monotonic()-start))


@lru_cache(1)
def bank():
    r=read(MANIFEST)
    assert r['spec']==config()
    out={}
    for key,identity in r['annual'].items():
        f=CACHE/'schedules'/f'plan_{key}.json'
        assert sha(f)==identity
        out[int(key)]=read(f)['record']
    return out


def planned(cut,start,end):
    """Membership by date only, in publication timezone. No actual release clock is imputed."""
    assert cut<=start<end
    first=datetime.fromtimestamp(int(start),ZONE).date()
    last=datetime.fromtimestamp(int(end-1),ZONE).date()
    dates=[first+timedelta(days=j)for j in range((last-first).days+1)]
    # When forecasting after an Eastern close, the current date is not a new future release day.
    if datetime.fromtimestamp(int(start),ZONE).hour>=16:dates=dates[1:]
    records=bank()
    if not dates or not all(k.year in records and records[k.year]['posted']<cut for k in dates):return
    refs=[]
    rows=[]
    for day in dates:
        document=records[day.year]
        if document['url']not in refs:refs.append(document['url'])
        hits=[name for name,r in document['plans'].items()if day.isoformat()in r['dates']]
        rows.append((day.isoformat(),hits))
    return rows,refs


if __name__=='__main__':build()
