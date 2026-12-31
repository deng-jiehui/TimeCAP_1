"""Complete historical source coverage from official archives, without searching on outcomes."""
from value_sources import (get,ROOT,read,clean,report,parse_day,run,pdf_pages,hashkey,BeautifulSoup,
                            re,datetime,timezone,timedelta,argparse,urljoin)
from urllib.parse import urlsplit
BOJ='https://www.boj.or.jp'


def monetary():
    records={}
    for year in range(2019,2022):
        for root,local in (('state','policy'),('mpr','boj')):
            url=f'{BOJ}/en/mopo/mpmdeci/{root}_{year}/index.htm'
            raw=get(url,f'{local}_{year}.html')
            for a in BeautifulSoup(raw,'lxml').select('tr td a[href]'):
                link=urljoin(url,a['href'])
                path=urlsplit(link).path
                m=re.fullmatch(r'/en/mopo/mpmdeci/(?:state|mpr)_(20\d\d)/((?:rel|k)(\d{6})[a-z]*)\.(?:htm|pdf)',path)
                if not m or not link.startswith(BOJ+'/'):continue
                title=clean(a.text).split('[PDF')[0].strip()
                d=parse_day(clean(a.find_parent('tr').select_one('td').text))
                if d.strftime('%y%m%d')!=m[3] or d.year!=year:continue
                records[m[2]]=(link,title,d,raw)
    return records


def policy(key,docs):
    link,title,d,meta=RECORDS[key]
    if link.endswith('.htm'):
        html=get(link,key+'.htm')
        links=[urljoin(link,a['href']) for a in BeautifulSoup(html,'lxml').select('main a[href]')
                     if a['href'].endswith('/'+key+'.pdf')]
        if len(links)!=1:raise ValueError('unlinked edition')
        link=links[0]
        meta=meta+html
    raw=get(link,'japan_'+key+'.pdf',True)
    report('BOJ',link,title,d,raw,meta,docs,1546300800,1641513600)


def remainder():
    prior=read(ROOT/'editions/flu.json.manifest')['entries']
    return {k:v['source'] for k,v in prior.items() if v['state'] in ('uncertain publication date','document mismatch')}


def flu_extra(idx,docs):
    base='https://stacks.cdc.gov/view/cdc/'+idx
    stem='cdc_'+idx
    source=get(base,stem+'.html')
    tags={tag.get('name'):clean(tag.get('content','')) for tag in BeautifulSoup(source,'lxml').select('meta')}
    title=tags['citation_title']
    text=tags['citation_publication_date'].strip().strip(',')
    if re.fullmatch(r'\d{4}/\d\d/\d\d',text):text=text.replace('/','-')
    text=re.sub(r'(\d{1,2})\. (\d{4})$',r'\1, \2',text)
    pub=parse_day(text)
    if not 2016<=pub.year<=2021:raise ValueError('wrong year')
    filename=stem+'_DS1.pdf'
    url=base+'/'+filename
    if tags.get('citation_pdf_url')!=url:raise ValueError('unmatched PDF')
    raw=get(url,filename,True)
    # A subset of 2021 printed reports use an embedded ligature instead of "fl".
    edition,pages=pdf_pages(raw)
    body='\n'.join(pages)
    if not (re.search(r'weekly u\.s\. influenza surveillance report',body[:2000],re.I) or
            re.search(r'Influenza Season',body[:2000],re.I)):raise ValueError('document mismatch')
    ts=int((max(pub,edition)+timedelta(hours=36)).timestamp())
    if not 1451606400<ts<1631404800:raise ValueError('outside original training')
    doc=dict(issuer='CDC',ts=ts,title=title,body=body,url=url,metadata=hashkey(source),
             source_digest=hashkey(raw),content=hashkey(body.encode()),edition=edition.date().isoformat(),
             published=pub.date().isoformat(),lead_rule='later of publication date and PDF edition plus 36h')
    docs[doc['content']]=doc


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['monetary','flu_extra'])
    opt=p.parse_args()
    if opt.kind=='monetary':
        RECORDS=monetary()
        run('monetary',{k:['publisher'] for k in RECORDS},policy)
    else:
        run('flu_extra',remainder(),flu_extra)
