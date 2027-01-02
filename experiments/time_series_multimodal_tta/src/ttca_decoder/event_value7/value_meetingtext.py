"""Keep dated text and its release provenance. The public meeting date is never the release date."""
from value_meetingshelf import (SEED,SEEDS,PATH,SHELF,Path,read,publish,sha,table,utc,digest,monotonic,Counter,
    stamp,hashkey,clean,parse_day,archive,LOCK,HOST,START,END,CATEGORIES,ArgumentParser,spec)
from value_sources import pdf_pages,save
from value_archive import MARK,archive as catalogue
from value_passagebank import split,CEILING
from value_linebook import UNIT,TOKEN
from datetime import timedelta
from functools import lru_cache
import value_meetingshelf,value_sources,value_passagebank,re

AGE=36
LIFE=7*86400
DOCUMENTS=SHELF/'full.json'
INDEX=PATH/'full.json'
RULE='later of the release date on the English archive and dated PDF version, at UTC midnight plus 36 hours'


def timestamp(date,revision):
    if revision.tzinfo is None:raise ValueError('ambiguous version clock')
    return int((max(parse_day(date),revision)+timedelta(hours=AGE)).timestamp())


def normalized(s):return hashkey(clean(s).casefold().encode('utf-8'))


def authenticate(row,day,pages):
    assert row['category']in CATEGORIES
    if not pages:raise ValueError('empty edition')
    at=timestamp(row['listed'],day)
    if at>=int(parse_day(END).timestamp()):raise ValueError('outside time range')
    text='\n'.join(pages)
    if len(text)<320:raise ValueError('short extraction')
    if not re.search(r'\bbank\s+of\s+japan\b',text[:1600],re.I):raise ValueError('publisher not confirmed')
    # Keep full pages and raw PDF locally. Offsets are not themselves extra independent releases.
    spans=[[a,b]for a,b in split(text)if len(TOKEN.findall(text[a:b].lower()))>=UNIT]
    if not spans:raise ValueError('no searchable text')
    assert all(0<=a<b<=len(text)and b-a<=CEILING for a,b in spans)
    return dict(issuer='Bank of Japan',title=row['title'],listed=row['listed'],version=day.date().isoformat(),
         published=at,url=row['url'],kind=row['category'],source=row['raw'],body=text,spans=spans,
         fingerprint=normalized(text),pages=len(pages))


def prepare():
    used=catalogue()['docs'].values()
    previous=[d for d in used if 'boj.or.jp/'in str(d.get('url',''))or
              d['issuer'].casefold()in ('boj','bank of japan','boj governor')]
    return ({normalized(x['body'])for x in previous},{x['url']for x in previous if x.get('url')})


def cfg():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),inventory=sha(LOCK),
         previous=sha(MARK),release=RULE,expiry=LIFE,parser=sha(Path(value_sources.__file__)),
         splitter=sha(Path(value_passagebank.__file__)),downloader=sha(Path(value_meetingshelf.__file__)))


def document(row):
    data=archive(row['url'],pdf=True,offline=True)
    assert hashkey(data)==row['raw']
    day,pages=pdf_pages(data)
    return authenticate(row,day,pages)


def process():
    start=monotonic();settings=cfg()
    if not INDEX.exists():
        listing=read(LOCK)
        assert listing['cfg']==spec()and digest(listing['rows'])==listing['records']
        old,links=prepare();got=set();results=[];entries=[]
        for i,row in enumerate(listing['rows']):
            p=SHELF/'verified'/(row['raw']+'.json')if row['raw']else None
            status=row['status']
            name=row['url']
            active=None
            if status=='archived':
                if name in links:status='duplicate URL'
                else:
                    if not p.exists():
                        try:found=document(row)
                        except ValueError as exc:save(p,dict(cfg=settings,why=str(exc)))
                        else:save(p,dict(cfg=settings,body=found,proof=digest(found)))
                    check=read(p)
                    assert check['cfg']==settings
                    if 'body'not in check:status=check['why']
                    else:
                        d=check['body']
                        assert digest(d)==check['proof']and d['source']==row['raw']
                        key=d['fingerprint']
                        if key in old:status='duplicate text'
                        elif key in got:status='repeated text'
                        else:
                            status='accepted';got.add(key);entries.append(d);active=d
            results.append(dict(number=i,kind=row['category'],listed=row['listed'],edition=active['version']if active else '',
                 arrived=active['published']if active else 0,pages=active['pages']if active else 0,
                 characters=len(active['body'])if active else 0,spans=len(active['spans'])if active else 0,
                 source=row['raw'],url=name,status=status))
            if (i+1)%10==0:print(utc(),i+1,len(entries),round(monotonic()-start,1),flush=True)
        entries.sort(key=lambda d:(d['published'],d['url']))
        assert entries
        save(DOCUMENTS,entries)
        publish(INDEX,dict(cfg=settings,file=sha(DOCUMENTS),prior=len(old),count=len(entries),
             table=table(INDEX.with_suffix('.csv'),results),status=dict(Counter(x['status']for x in results)),
             utc=utc(),seconds=monotonic()-start))
    d=read(INDEX)
    assert d['cfg']==settings and d['table']==sha(INDEX.with_suffix('.csv'))and d['file']==sha(DOCUMENTS)
    print(utc(),d['count'],d['status'],flush=True)


@lru_cache(1)
def corpus():
    h=read(INDEX)
    assert h['cfg']==cfg()and sha(DOCUMENTS)==h['file']
    items=read(DOCUMENTS)
    assert len(items)==h['count']
    return items


def visible(items,cut):
    return [i for i,r in enumerate(items)if cut-LIFE<=r['published']<cut]


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['extract'])
    p.parse_args();process()
