"""Public edition acquisition. Keep complete source text locally; only admit timestamped versions."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json, re, os, gzip, requests, logging, time, hashlib, unicodedata, argparse, tempfile, io
from urllib.parse import urljoin,urlsplit
from bs4 import BeautifulSoup
from pypdf import PdfReader

logging.getLogger('pypdf').setLevel(logging.ERROR)
HERE=Path(__file__).resolve().parent
HOME=Path('/disk/dengjiehui/.cache/timecap-research')
ROOT=HOME/'value_v1'
RAW=ROOT/'raw'
DAYS=86400
ALLOWED={'stacks.cdc.gov','www.cdc.gov','www.boj.or.jp','www.federalreserve.gov','api.stlouisfed.org'}
CDC='https://www.cdc.gov/fluview/surveillance/past-reports.html'
SESSION=requests.Session()
SESSION.trust_env=False
read=lambda p:json.loads(p.read_bytes())
hashkey=lambda x:hashlib.sha256(x).hexdigest()
stamp=lambda:datetime.now(timezone.utc).isoformat()
clean=lambda v:' '.join(unicodedata.normalize('NFKC',v).replace('\x00',' ').split())


def save(dest,buf):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not isinstance(buf,bytes):
        buf=json.dumps(buf,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()
    if dest.exists():
        assert dest.read_bytes()==buf, dest
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
        f.write(buf)
    try:
        os.link(f.name,dest)
    finally:
        os.unlink(f.name)


def get(url,name,pdf=False):
    parts=urlsplit(url)
    assert parts.scheme=='https' and parts.netloc in ALLOWED and Path(name).name==name
    for root in (RAW,HOME/'release_v1/raw',HOME/'stream_v1/raw'):
        f=root/name
        meta=root/(name+'.json')
        if not (f.is_file() and meta.is_file()): continue
        r=read(meta)
        if r.get('url')!=url:continue
        data=f.read_bytes()
        assert r['sha256']==hashkey(data)
        return data
    for j in range(3):
        time.sleep(.5+j)
        try:
            with SESSION.get(url,stream=True,timeout=(8,20),allow_redirects=False) as response:
                if response.status_code in (403,404,410):raise ValueError('HTTP '+str(response.status_code))
                if response.status_code!=200: raise requests.RequestException('HTTP '+str(response.status_code))
                chunks=bytearray()
                for x in response.iter_content(65536):
                    chunks.extend(x)
                    if len(chunks)>30*1024**2:raise ValueError('size')
                data=bytes(chunks)
                if (b'%pdf-' if pdf else b'html') not in data[:1300].lower():raise ValueError('unexpected content')
                save(RAW/name,data)
                save(RAW/(name+'.json'),dict(sha256=hashkey(data),url=url,utc=stamp()))
                return data
        except requests.RequestException:
            if j==2:raise


def discovery():
    for p in sorted((ROOT/'discovery').glob('*.json')):
        meta=read(p)
        if not meta.get('for_discovery_only'):continue
        for row in meta['results']:
            yield row['url'].split('#')[0],row['title']


def parse_day(token):
    s=re.sub(r'\s+',' ',token.replace('Sept.','Sep').replace('.','').strip())
    for fmt in ('%B %d, %Y','%b %d, %Y','%m/%d/%Y','%Y-%m-%d','%d %B %Y'):
        try:return datetime.strptime(s,fmt).replace(tzinfo=timezone.utc)
        except ValueError: pass
    raise ValueError('uncertain publication date')


def pdf_pages(data):
    doc=PdfReader(io.BytesIO(data),strict=False)
    if len(doc.pages)>80:raise ValueError('not a bulletin')
    stamps=[]
    for key in ('/CreationDate','/ModDate'):
        if key not in doc.metadata:continue
        match=re.match(r'D:(\d{8})',str(doc.metadata[key]))
        if not match:raise ValueError('undated revision')
        stamps.append(datetime.strptime(match[1],'%Y%m%d').replace(tzinfo=timezone.utc))
    if not stamps:raise ValueError('unknown version')
    if max(stamps).year>2022:raise ValueError('later version')
    pages=[clean(p.extract_text() or '') for p in doc.pages]
    return max(stamps),pages


def report(source,url,headline,pub,raw,metadata,docs,lo,hi):
    edition,pages=pdf_pages(raw)
    # Wait a full day plus 12 hours when the publisher only gives a local date.
    ts=int((max(pub,edition)+timedelta(hours=36)).timestamp())
    if not lo<ts<hi:raise ValueError('outside original training dates')
    body='\n'.join(pages)
    if len(body)<320:raise ValueError('short edition')
    if source=='CDC':
        if 'influenza' not in body[:900].lower():raise ValueError('document mismatch')
    if source=='BOJ':
        if not re.search('Bank of Japan',body[:1200],re.I):raise ValueError('document mismatch')
    doc=dict(issuer=source,ts=ts,title=clean(headline),body=body,url=url,metadata=hashkey(metadata),
             source_digest=hashkey(raw),content=hashkey(body.encode()),edition=edition.date().isoformat(),
             published=pub.date().isoformat(),lead_rule='later of publication date and PDF edition plus 36h')
    docs[doc['content']]=doc


def flu_ids():
    tagged={}
    def add(id_,source):
        tagged.setdefault(id_,set()).add(source)
    for url,title in discovery():
        m=re.match(r'https://stacks.cdc.gov/view/cdc/(\d+)',url)
        if m and re.search('fluview|influenza season',title,re.I):
            add(m[1],'web')
    for path in (HERE.parent/'event_stream7/stacks_ids.json',HERE.parent/'event_release7/later_editions.json'):
        for opts in read(path).values():
            for num in opts:add(str(num),'legacy')
    page=BeautifulSoup(get(CDC,'cdc-directory.html'),'lxml')
    for a in page.select('a[href]'):
        m=re.match(r'https://stacks.cdc.gov/view/cdc/(\d+)',urljoin(CDC,a['href']))
        if m and re.search(r'201[6-9]|2020|2021',a.get_text(' ',strip=True)):
            add(m[1],'directory')
    return tagged


def flu_record(idx,docs):
    base='https://stacks.cdc.gov/view/cdc/'+idx
    stem='cdc_'+idx
    source=get(base,stem+'.html')
    tags={tag.get('name'):clean(tag.get('content','')) for tag in BeautifulSoup(source,'lxml').select('meta')}
    title=tags.get('citation_title','')
    if not re.search('fluview|influenza season',title,re.I):raise ValueError('other article')
    pub=parse_day(tags['citation_publication_date'])
    if not 2016<=pub.year<=2021:raise ValueError('wrong year')
    filename=stem+'_DS1.pdf'
    url=base+'/'+filename
    if tags.get('citation_pdf_url')!=url:raise ValueError('unmatched PDF')
    raw=get(url,filename,True)
    report('CDC',url,title,pub,raw,source,docs,1451606400,1631404800)


def run(kind,entries,handler):
    from collections import Counter
    start=time.monotonic()
    dest=ROOT/'editions'/(kind+'.json.gz')
    if dest.is_file():
        assert read(dest.with_suffix('.manifest'))['digest']==hashkey(dest.read_bytes())
        print('Reused',kind)
        return
    docs,status={},{}
    for i,(idx,source) in enumerate(entries.items()):
        try:
            handler(idx,docs)
            state='accepted'
        except Exception as exc:
            if isinstance(exc,AssertionError):raise
            state=str(exc)[:60] if isinstance(exc,ValueError) else type(exc).__name__
        status[idx]=dict(source=sorted(source),state=state)
        if (i+1)%10==0 or i==0:
            print(stamp(),kind,i+1,len(entries),len(docs),state,flush=True)
    if not docs:raise RuntimeError('No verified records')
    out=gzip.compress(json.dumps(docs,sort_keys=True,ensure_ascii=False).encode(),mtime=0)
    save(dest,out)
    counter=dict(Counter(v['state'] for v in status.values()))
    save(dest.with_suffix('.manifest'),dict(digest=hashkey(out),entries=status,counts=counter,n=len(docs),
         code=hashkey(Path(__file__).read_bytes()),seconds=time.monotonic()-start,utc=stamp()))
    print(kind,len(docs),counter,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('job',choices=['flu'])
    args=parser.parse_args()
    run('flu',flu_ids(),flu_record)
