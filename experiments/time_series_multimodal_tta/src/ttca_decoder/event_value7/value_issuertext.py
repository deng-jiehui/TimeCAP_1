"""Public issuer releases. Extract only the release, pin bytes, match both issuer and filing day."""
from value_data import CACHE,OUT,DAY,SEED,SEEDS,TASKS,SETUP,data,np,sha,utc,monotonic,read,publish,table,ArgumentParser
from value_sources import save
from value_filings import groups,CHECKSUM,DELAY
from value_issuerlinks import LINKS
from collections import Counter, defaultdict
from datetime import date,datetime,timedelta,timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo
from bs4 import BeautifulSoup
from pypdf import PdfReader
import re,requests,time,unicodedata
import value_issuerlinks,value_filings,bs4,pypdf

AREA=ZoneInfo('America/New_York')
USERS={'www.apple.com':(320193,'Apple','article.article'),
       'www.microsoft.com':(789019,'Microsoft','#pressreleasecontent'),
       's2.q4cdn.com':(1018724,'Amazon',None),
       's21.q4cdn.com':(1326801,'Facebook',None),
       's206.q4cdn.com':(1652044,'Alphabet',None)}
DOMAINS={'s2.q4cdn.com':'299287126','s21.q4cdn.com':'399680738','s206.q4cdn.com':'479360582'}
DIRECTORY=CACHE/'corporate_text'/'releases'
STORE=DIRECTORY.parent/'checked'
ROOT=OUT/'field_guide/issuertext'
INDEX=ROOT/'complete.json'
START=date(2019,1,1)
END=date(2022,1,1)
DATES=re.compile(r'\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|'
         r'Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s*'
         r'([0-3]?\d)\s*,?\s*(20\d\d)',re.I)


def timestamp(d):
    return int(datetime.combine(d,datetime.min.time(),tzinfo=AREA).timestamp())


def release_day(text):
    m=DATES.search(text[:550])
    if not m:raise ValueError('missing release date in the first 550 characters')
    month,day,year=m.groups()
    d=date(int(year),datetime.strptime(month[:3],'%b').month,int(day))
    if not START<=d<END:raise ValueError('outside the requested window')
    return d


def available(stamp,day):
    if datetime.fromtimestamp(stamp,AREA).date()!=day:raise ValueError('filing day mismatch')
    return max(stamp+DELAY,timestamp(day+timedelta(days=1)))


def provider(url):
    p=urlparse(url)
    if p.scheme!='https' or p.netloc not in USERS or p.query or p.fragment:raise ValueError('unknown location')
    if p.netloc in DOMAINS and p.path.split('/')[1]!=DOMAINS[p.netloc]:raise ValueError('unknown issuer')
    return USERS[p.netloc]


def source(url,offline):
    provider(url)
    file=DIRECTORY/sha256(url.encode('ascii')).hexdigest()
    if not file.exists() and not offline:
        time.sleep(1)
        r=requests.get(url,timeout=(10,40),allow_redirects=False)
        if r.status_code!=200 or sha256(r.content).hexdigest()!=LINKS[url]:
            raise ValueError('need original file for '+url)
        save(file,r.content)
    if sha(file)!=LINKS[url]:raise ValueError('changed publication '+url)
    return file


def extract(url,f):
    _,name,selector=provider(url)
    if selector:
        doc=BeautifulSoup(f.read_bytes(),'html.parser')
        elems=doc.select(selector)
        if len(elems)!=1:raise ValueError('ambiguous release body')
        for k in elems[0].select('script,style,nav,noscript,iframe,form'):k.decompose()
        pages=[' '.join(elems[0].stripped_strings)]
    else:
        pdf=PdfReader(f)
        pages=[p.extract_text()for p in pdf.pages]
    # Three pinned PDFs end with a page containing only space characters. Fail closed for empty
    # pages with images or missing fonts. Keep the physical page count, including blank leaves.
    count=len(pages)
    if pages and not selector and pages[-1].isspace():
        assert count==16 and set(pdf.pages[-1]['/Resources'])=={'/Font'}
        assert all(c in ' \n' for c in pages[-1])
        pages.pop()
    pages=[' '.join(unicodedata.normalize('NFKC',p).split())for p in pages]
    if not pages or not all(pages):raise ValueError('incomplete body')
    text='\n'.join(pages)
    if name.lower() not in text[:600].lower() or len(text)<5000 or '$' not in text:raise ValueError('check issuer')
    return text,count


def filings():
    x,_=groups(timestamp(END)+DAY)
    result=defaultdict(list)
    for i in np.flatnonzero(x['issued']>=timestamp(START)):
        dt=datetime.fromtimestamp(int(x['issued'][i]),AREA).date()
        result[int(x['identity'][i]),dt].append((int(x['issued'][i]),x['record'][i].item()))
    return result


def get(url,lookup,offline):
    cik,name,selector=provider(url)
    path=source(url,offline)
    text,n=extract(url,path)
    day=release_day(text)
    matched=lookup.get((cik,day),[])
    if len(matched)!=1:raise ValueError('no unique filing for '+name+' '+str(day))
    (issued,accession),=matched
    return dict(company=name,cik=cik,day=str(day),accession=accession,issued=issued,
          time=available(issued,day),link=url,raw=LINKS[url],format='html' if selector else 'pdf',pages=n,
          characters=len(text),body=sha256(text.encode()).hexdigest()),text


def inventory(offline):
    index=filings();rows=[]
    for link in LINKS:
        cache=STORE/(LINKS[link]+'-'+sha(Path(__file__))+'.json')
        if not cache.exists():
            r,text=get(link,index,offline)
            save(STORE/(r['body']+'.txt'),text.encode())
            save(cache,r)
        r=read(cache)
        assert r['link']==link and sha(STORE/(r['body']+'.txt'))==r['body']
        rows.append(r)
        print(r['company'],r['day'],r['pages'],r['characters'],flush=True)
    keys=Counter((r['company'],r['day'][:4],(int(r['day'][5:7])-1)//3)for r in rows)
    assert len(keys)==len(rows)==len(USERS)*3*4
    assert len({r['accession']for r in rows})==len(rows)==len({r['body']for r in rows})
    return sorted(rows,key=lambda r:(r['time'],r['cik']))


def recent(ts,at,age):
    # Source times are the earliest defensible availability, not quarter-end or report datelines.
    assert age>0
    lo,hi=np.searchsorted(ts,[at-age,at],side='left')
    return slice(int(lo),int(hi))


def coverage(rows):
    clocks=np.array([r['time']for r in rows])
    result=[]
    for t in TASKS:
        z=data(t)
        for s in ('fit','cal','review'):
            cuts=z['times'][(z['stage']==s)&(z['source']!='support')]
            counts=[]
            for days in (1,7):
                hits=[len(clocks[recent(clocks,at,days*DAY)])for at in cuts]
                counts.append(sum(bool(i)for i in hits))
            result.append(dict(task=t,stage=s,n=len(cuts),day=counts[0],week=counts[1]))
    return result


def params():
    return dict(code=sha(Path(__file__)),filings=CHECKSUM,clock=sha(Path(value_filings.__file__)),
           catalog=sha(Path(value_issuerlinks.__file__)),background=sha(SETUP),min_delay=DELAY,
           bs4=bs4.__version__,pypdf=pypdf.__version__,seed=SEED,seeds=list(SEEDS))


def load():
    x=read(INDEX)
    assert x['parameters']==params()
    for r in x['entries']:
        assert r['raw']==LINKS[r['link']] and sha(STORE/(r['body']+'.txt'))==r['body']
        assert r['time']==available(r['issued'],date.fromisoformat(r['day']))
    assert sha(ROOT/'coverage.csv')==x['coverage']
    return x['entries']


def main(offline):
    tic=monotonic()
    if INDEX.is_file():load();return
    rows=inventory(offline)
    cov=coverage(rows)
    publish(INDEX,dict(parameters=params(),entries=rows,coverage=table(ROOT/'coverage.csv',cov),
         utc=utc(),seconds=monotonic()-tic))
    assert rows==load()
    print('issuer matches',len(rows),sum(r['characters']for r in rows),'characters')


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--fetch',action='store_true')
    main(not p.parse_args().fetch)
