"""Transcript timing is distinct from the meeting date. Retain the PDF, complete pages and hashes locally."""
from value_pressfiles import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,
    SESSION,save,hashkey,YEARS,requests,time,re,BytesIO,MAX_BYTES,BOOK,AREA,LIBRARY,BASE,
    parsedate_to_datetime,clean,PdfReader,validated,get)
import value_pressfiles,pypdf

TRANSCRIPTS=AREA/'pages.json'
SHELF=LIBRARY/'page_text'
OFFSET=DAY
LATE=DAY*7


def instant(x):
    if x is None or x.tzinfo is None:raise ValueError('no timestamp with time zone')
    return int(x.timestamp())


def release(date_,header,created,modified):
    d=instant(datetime.strptime(date_,'%Y%m%d').replace(tzinfo=BASE))
    a=instant(parsedate_to_datetime(header));c=instant(created);m=instant(modified)
    if min(c,m,a)<d:raise ValueError('clock before event')
    return dict(held=d,header=a,created=c,modified=m,at=max(a,c,m)+OFFSET)


def pages(pdf,date_):
    d=datetime.strptime(date_,'%Y%m%d')
    expect=d.strftime('%B')+str(d.day)+d.strftime(',%Y')
    texts=[clean(v.extract_text())for v in pdf.pages]
    assert len(texts)>1
    for i,t in enumerate(texts,1):
        prefix=re.sub(r'\s','',t[:225]).lower()
        assert prefix.startswith(expect.lower()),(date_,i,'date')
        assert 'powell'in prefix and 'pressconference'in prefix and 'final'in prefix,(date_,i,'title')
        assert 'page%dof%d'%(i,len(texts))in prefix,(date_,i,'page')
    return texts


def inspect(day_,info):
    f,d,h=get(info['pdf'],True)
    doc=PdfReader(f)
    times=release(day_,d['last_modified'],doc.metadata.creation_date,doc.metadata.modification_date)
    text=pages(doc,day_)
    content=dict(day=day_,published=times,url=d['url'],receipt=h,pages=text,source=sha(f))
    path=SHELF/(day_+'.json')
    save(path,content)
    return dict(day=day_,**times,pages=len(text),chars=sum(map(len,text)),paper=sha(f),
                file=sha(path),link=d['url'])


def config():
    return dict(code=sha(Path(__file__)),seed=SEED,source=sha(BOOK),version=pypdf.__version__,
           collection=sha(Path(value_pressfiles.__file__)),offset=OFFSET,late=LATE)


def run():
    tic=monotonic();spec=config()
    if TRANSCRIPTS.exists():catalog();return
    items=[]
    for day_,info in sorted(validated().items()):
        note=AREA/(day_+'.json')
        if not note.exists():
            r=inspect(day_,info)
            publish(note,dict(spec=spec,row=r))
        report=read(note);assert report['spec']==spec
        row=report['row']
        assert row['file']==sha(SHELF/(day_+'.json'))
        items.append(row)
        print(utc(),day_,row['pages'],row['chars'],(row['at']-row['held'])//DAY,flush=True)
    publish(TRANSCRIPTS,dict(spec=spec,rows=items,summary=table(TRANSCRIPTS.with_suffix('.csv'),items),
                     utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def catalog():
    m=read(TRANSCRIPTS)
    assert m['spec']==config()and m['summary']==sha(TRANSCRIPTS.with_suffix('.csv'))
    assert sorted(validated())==[r['day']for r in m['rows']]
    return m['rows']


def choose(rows,cut,late=0):
    assert late in (0,LATE)
    # A later meeting's transcript may have arrived before an older release.
    ok=[j for j,v in enumerate(rows)if v['at']+late<cut]
    return max(ok,key=lambda j:rows[j]['held'],default=-1)


@lru_cache(32)
def transcript(j):
    assert j>=0
    r=catalog()[j];f=SHELF/(r['day']+'.json')
    assert sha(f)==r['file']
    book=read(f)
    assert book['published']['at']==r['at']and len(book['pages'])==r['pages']
    return book['pages']


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
