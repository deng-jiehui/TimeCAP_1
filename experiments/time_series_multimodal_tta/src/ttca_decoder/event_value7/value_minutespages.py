"""Preserve full page text and pin each edition to the latest publication evidence plus a buffer."""
from value_minutesfile import (OUT,CACHE,SEED,SEEDS,TASKS,Path,sha,digest,read,publish,table,utc,monotonic,
    np,lru_cache,ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,
    SESSION,save,hashkey,YEARS,requests,time,re,BytesIO,MAX_BYTES,AGENCY,PAUSE,BASE,
    BeautifulSoup,PdfReader,clean,flock,LOCK_EX,LOCK_NB,urljoin,urlsplit,parsedate_to_datetime)
from value_board import DIRECTORY as SOURCE,ARCHIVED,START,STOP,instant,fetch,DOMAIN
import value_board,value_pressfiles,gzip,json
from value_minutesfile import DIRECTORY,AREA,NOTE,ATTACHMENT,RELEASE,spec as outline,download
import value_minutesfile,pypdf
from value_data import data,SPEC

TEXT=DIRECTORY/'pages'
STATS=AREA/'pages'
READY=AREA/'pages.json'
LAG=DAY
ALT=7*DAY
BUCKET=30*DAY


def timestamp(day):
    assert day.tzinfo is not None
    return int(day.timestamp())


def timing(item,d,meta):
    created=timestamp(meta.creation_date);modified=timestamp(meta.modification_date)
    web=timestamp(parsedate_to_datetime(d['modified']))
    last=max(item['published'],created,modified,web)
    assert created<=last and modified<=last
    return dict(created=created,modified=modified,url_stamp=web,
        available=last+LAG,delay=last-item['published'],later=last+LAG+ALT)


def title_matches(text,key):
    d=datetime.strptime(key,'%Y%m%d')
    header=text.partition('A joint meeting')[0][:130]
    return (text.startswith(RELEASE)and d.strftime('%B')in header and
            re.search(r'\b'+str(d.day)+r', '+str(d.year)+r'\b',header)is not None)


def make_pages(p,key):
    a=PdfReader(p)
    pages=[clean(s.extract_text())for s in a.pages]
    assert len(pages)>0 and all(pages)
    assert title_matches(pages[0],key),key
    return pages,a.metadata


def edition(key,item,source):
    p,d,e=download(item,True);assert e==source
    g=STATS/(key+'.json');record=TEXT/(key+'.json.gz')
    cfg=dict(parser=sha(Path(__file__)),pypdf=pypdf.__version__,source=source,sha=sha(p))
    if not g.exists():
        pages,meta=make_pages(p,key)
        t=timing(item,d,meta);a=t['available']
        out=dict(meeting=key,source=d['url'],release=item['release'],published=item['published'],
              pages=pages,hashes=[hashkey(x.encode())for x in pages],pdf=sha(p),**t)
        raw=json.dumps(out,sort_keys=True,ensure_ascii=False).encode()
        save(record,gzip.compress(raw,mtime=0))
        audit=dict(meeting=key,published=item['published'],**t,pages=len(pages),chars=sum(map(len,pages)),
                   shortest=min(map(len,pages)),document=sha(p),content=sha(record),site=d['url'])
        publish(g,dict(cfg=cfg,row=audit))
    m=read(g)
    assert m['cfg']==cfg and m['row']['content']==sha(record)
    return m['row']


@lru_cache(25)
def document(key):
    p=TEXT/(key+'.json.gz')
    m=read(STATS/(key+'.json'))['row'];assert m['content']==sha(p)
    b=json.loads(gzip.decompress(p.read_bytes()))
    assert b['meeting']==key and b['pdf']==m['document']and b['available']==m['available']
    assert b['hashes']==[hashkey(x.encode())for x in b['pages']]
    return b


def latest(rows,at,extra=0,span=BUCKET):
    # A late edit of a much older report must never displace a more recently released meeting.
    choices=[r for r in rows if r['available']+extra<at and 0<at-r['published']<=span]
    return max(choices,key=lambda x:x['published'],default=None)


def coverage(rows):
    dates={}
    for t in TASKS:
        if SPEC[t]['calendar']!='C2':continue
        d=data(t)
        for key in dict.fromkeys(d['stage']):
            times=d['times'][d['stage']==key]
            for more in (0,ALT):
                refs=[latest(rows,int(u),more)for u in times]
                kept=[q['meeting']for q in refs if q is not None]
                dates[t,str(key),more]=dict(task=t,stage=str(key),extra=more,dates=len(refs),
                      hits=len(kept),meetings=len(set(kept)))
    return list(dates.values())


def cfg():
    return dict(code=sha(Path(__file__)),input=sha(NOTE),seed=SEED,seeds=list(SEEDS),lag=LAG,late=ALT,
         span=BUCKET,parser=pypdf.__version__,loader=sha(Path(value_minutesfile.__file__)))


@lru_cache(1)
def ready():
    tic=monotonic();b=read(NOTE)
    assert b['spec']==outline()
    if not READY.exists():
        rows=[]
        for key,item in b['releases'].items():
            row=edition(key,item,b['files'][key]);rows.append(row)
            print(utc(),key,row['pages'],row['chars'],row['delay'],flush=True)
        publish(READY,dict(cfg=cfg(),rows=rows,ids=digest(rows),files=table(READY.with_suffix('.csv'),rows),
                coverage=table(AREA/'range.csv',coverage(rows)),seconds=monotonic()-tic,utc=utc()))
    z=read(READY)
    assert z['cfg']==cfg()and z['ids']==digest(z['rows'])and z['files']==sha(READY.with_suffix('.csv'))
    assert z['coverage']==sha(AREA/'range.csv')and len(z['rows'])==len(b['files'])
    return z['rows']


if __name__=='__main__':
    ArgumentParser().parse_args()
    q=ready()
    for r in q:document(r['meeting'])
    print(utc(),len(q),sum(v['pages']for v in q),sum(v['chars']for v in q))
