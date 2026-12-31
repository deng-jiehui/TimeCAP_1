"""Verify original archived HTML versions and PDF ligatures. No use of revised surveillance labels."""
from value_sources import (HOME,RAW,ROOT,SESSION,run,save,clean,read,hashkey,DAYS,datetime,timedelta,
        timezone,time,re,BeautifulSoup,gzip,stamp,get,pdf_pages,parse_day,requests)
from email.utils import parsedate_to_datetime

def entries():
    d=datetime(2016,1,16,tzinfo=timezone.utc)
    while d<=datetime(2019,10,5,tzinfo=timezone.utc):
        year,w,_=(d-timedelta(days=3)).isocalendar()
        season=year-int(w<40)
        yield d.date().isoformat(),f'https://www.cdc.gov/flu/weekly/weeklyarchives{season}-{season+1}/Week{w:02}.htm'
        d+=timedelta(days=7)


def html(day,url):
    key='weekly_'+day
    for root in (RAW,HOME/'stream_v1/raw',HOME/'release_v1/raw',HOME/'evolve_v1/raw'):
        p=root/(key+'.gz')
        if p.is_file() and p.with_suffix('.json').is_file():
            r=read(p.with_suffix('.json'))
            if r['url']!=url:continue
            assert r['sha256']==hashkey(p.read_bytes())
            return gzip.decompress(p.read_bytes()),r
    for attempt in range(3):
        time.sleep(.65+attempt)
        try:
            r=SESSION.get(url,allow_redirects=False,timeout=(7,22))
            if r.status_code!=200:raise ValueError('HTTP '+str(r.status_code))
            if len(r.content)>2000000:raise ValueError('oversized')
            data=gzip.compress(r.content,mtime=0)
            rec=dict(url=url,sha256=hashkey(data),modified=r.headers.get('Last-Modified'),utc=stamp())
            save(RAW/(key+'.gz'),data)
            save(RAW/(key+'.json'),rec)
            return r.content,rec
        except requests.RequestException:
            if attempt==2:raise


def issue(day,docs):
    url=URLS[day]
    raw,r=html(day,url)
    if not r['modified']:raise ValueError('untimed')
    d=datetime.fromisoformat(day).replace(tzinfo=timezone.utc)
    ts=int(parsedate_to_datetime(r['modified']).timestamp())+3600
    if not 4*DAYS<ts-int(d.timestamp())<=28*DAYS:raise ValueError('revision outside four weeks')
    b=clean(BeautifulSoup(raw,'lxml').get_text(' '))
    if d.strftime('%B %d, %Y').replace(' 0',' ') not in b[:200] or 'Influenza' not in b[:240]:
        raise ValueError('wrong week')
    if len(b)<640:raise ValueError('short')
    key=hashkey(b.encode())
    docs[key]=dict(issuer='CDC',title='US CDC FluView weekly influenza surveillance report, week ending '+day,
         url=url,ts=ts,source_digest=r['sha256'],body=b,edition=r['modified'],content=key,
         lead_rule='archived HTML Last-Modified plus one hour',reported=day)


def ligature(idx,docs):
    base='https://stacks.cdc.gov/view/cdc/'+idx
    stem='cdc_'+idx
    source=get(base,stem+'.html')
    tags={tag.get('name'):clean(tag.get('content','')) for tag in BeautifulSoup(source,'lxml').select('meta')}
    title=tags['citation_title']
    pub=parse_day(tags['citation_publication_date'])
    filename=stem+'_DS1.pdf'
    url=base+'/'+filename
    if tags['citation_pdf_url']!=url:raise ValueError('unmatched PDF')
    raw=get(url,filename,True)
    edition,pages=pdf_pages(raw)
    body='\n'.join(pages)
    if not re.search(r'weekly U\.S\. In(?:!| )uenza Surveillance Report',body[:500],re.I) or \
            'fluview' not in title.lower():raise ValueError('document mismatch')
    ts=int((max(pub,edition)+timedelta(hours=36)).timestamp())
    if not 1451606400<ts<1631404800:raise ValueError('outside original train')
    key=hashkey(body.encode())
    docs[key]=dict(issuer='CDC',title=title,body=body,ts=ts,url=url,metadata=hashkey(source),
            source_digest=hashkey(raw),content=key,edition=edition.date().isoformat(),
            published=pub.date().isoformat(),lead_rule='later of publication date and PDF edition plus 36h')


if __name__=='__main__':
    URLS=dict(entries())
    prior=read(ROOT/'editions/flu_extra.json.manifest')['entries']
    run('flu_print',{k:v['source']for k,v in prior.items() if v['state']=='document mismatch'},ligature)
    run('flu_web',{k:['archive'] for k in URLS},issue)
