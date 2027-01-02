"""Dated public meeting transcripts, opinion summaries, and speeches. No outcome data in the downloader."""
from value_sources import (save,get,hashkey,read,stamp,clean,parse_day,BeautifulSoup,urljoin,urlsplit,
                           datetime,timezone,Path,RAW,HOME,ROOT,gzip,requests,re)
from value_data import (OUT,SEED,SEEDS,sha,digest,table,publish,monotonic,utc,ArgumentParser,Counter)
import value_sources

PATH=OUT/'meeting_publications'
SHELF=ROOT/'meeting_publications'
LOCK=PATH/'public.json'
HOST='https://www.boj.or.jp'
PERIODS=(2019,2020,2021)
SITES={'speech':'about/press/koen_', 'minutes':'mopo/mpmsche_minu/minu_',
       'opinion':'mopo/mpmsche_minu/opinion_'}
CATEGORIES={'speech':'Speech','minutes':'Minutes of the Monetary Policy Meeting',
            'opinion':'Summary of Opinions at the Monetary Policy Meeting'}
OLD=HOME/'change_v1/official'
START='2019-04-01'
END='2022-01-07'


def source(site,year):
    return HOST+'/en/'+SITES[site]+str(year)+'/index.htm'


def entry(url,link):
    target=urljoin(url,link)
    u=urlsplit(target)
    if not (u.scheme=='https'and u.netloc=='www.boj.or.jp'and
        u.path.startswith(('/en/about/press/koen_','/en/mopo/mpmsche_minu/'))
        and u.path.lower().endswith(('.htm','.pdf'))and not u.query):
        raise ValueError('not a public archive record')
    return u._replace(fragment='').geturl()


def archive(url,pdf=False,offline=False):
    name='public_note_'+hashkey(url.encode())+('.pdf'if pdf else '.html')
    for tag in ('jp','opinion'):
        note=OLD/(tag+'.json');data=OLD/(tag+'.gz')
        if note.exists()and read(note)['url']==url and data.exists():
            assert sha(data)==read(note)['sha256']
            return gzip.decompress(data.read_bytes())
    if offline and not ((RAW/name).exists()and(RAW/(name+'.json')).exists()):raise FileNotFoundError(name)
    return get(url,name,pdf)


def listings(site,year,raw):
    rows=BeautifulSoup(raw,'lxml').select('table tr')
    if not rows:raise ValueError('empty directory')
    result=[]
    for row in rows:
        cells=row.select('td')
        if not cells:continue
        stamp0=parse_day(clean(cells[0].get_text(' ',strip=True))).date().isoformat()
        if not START<=stamp0<=END:continue
        links=cells[-1].select('a[href]')
        if not links:raise ValueError('no link on a dated row')
        link=links[0]
        url=entry(source(site,year),link['href'])
        title=' '.join(clean(v.get_text(' ',strip=True))for v in cells[1:])
        title=re.sub(r'\[PDF.*?\]','',title).strip()
        result.append(dict(category=site,year=year,listed=stamp0,link=url,
                      title=CATEGORIES[site]+' / '+title,source=source(site,year),catalogue=hashkey(raw)))
    return result


def pdf_link(url,doc):
    h=BeautifulSoup(doc,'lxml')
    found=[]
    for n in h.select('a[href]'):
        if not n['href'].lower().endswith('.pdf'):continue
        text=clean(n.get_text(' ',strip=True))
        if not re.match(r'^(full text|pdf version|text of (the )?(speech|remarks)|main text|text)\s*\[PDF',text,re.I):
            continue
        href=entry(url,n['href'])
        if href not in found:found.append(href)
    if len(found)!=1:raise ValueError('no unique full PDF')
    return found[0]


def collect(x,offline):
    link=x['link'];target=link;ref=''
    if not link.lower().endswith('.pdf'):
        raw=archive(link,offline=offline);ref=hashkey(raw)
        target=pdf_link(link,raw)
    data=archive(target,True,offline)
    if not data.lstrip().lower().startswith(b'%pdf-'):raise ValueError('unknown format')
    return dict(url=target,web=ref,raw=hashkey(data),bytes=len(data),status='archived')


def spec():
    return dict(source=sha(Path(__file__)),reader=sha(Path(value_sources.__file__)),seed=SEED,
         seeds=list(SEEDS),years=list(PERIODS),sites=SITES,lower=START,upper=END)


def run(offline=False):
    start=monotonic();cfg=spec()
    if not LOCK.exists():
        rows=[];seen=set()
        for year in PERIODS:
            for site in SITES:
                url=source(site,year);data=archive(url,offline=offline)
                work=listings(site,year,data)
                print(utc(),site,year,len(work),flush=True)
                for x in work:
                    if x['link']in seen:raise ValueError('repeated landing page')
                    seen.add(x['link'])
                    try:result=collect(x,offline)
                    except ValueError as exc:
                        result=dict(url='',web='',raw='',bytes=0,status=str(exc))
                    rows.append(x|result)
                    if len(rows)%10==0:print(utc(),len(rows),Counter(k['status']for k in rows),flush=True)
        assert rows
        publish(LOCK,dict(cfg=cfg,rows=rows,count=dict(Counter(x['status']for x in rows)),
                    records=digest(rows),table=table(LOCK.with_suffix('.csv'),rows),seconds=monotonic()-start,utc=utc()))
    v=read(LOCK)
    assert v['cfg']==cfg and digest(v['rows'])==v['records']and v['table']==sha(LOCK.with_suffix('.csv'))
    for x in v['rows']:
        if x['status']=='archived':assert hashkey(archive(x['url'],True,True))==x['raw']
    print(utc(),len(v['rows']),v['count'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['collect'])
    parser.add_argument('--offline',action='store_true')
    run(parser.parse_args().offline)
