"""Turn verified Federal Reserve press releases and speeches into as-of article views."""
from value_dispatches import (OUT,SEED,SEEDS,DAY,Path,TASKS,CACHE,SETUP,read,utc,sha,digest,publish,
     table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,data,signature,split_body,H,WIDTH,
     build,marker,save,normalized,closing,open_archive)
from value_board import (ARCHIVED,NY,BeautifulSoup,instant,sources,fetch,datetime,timedelta,date,
       re,gzip,json,clean,hashkey)
from bisect import bisect_left
import value_board,value_dispatches

LABEL='board'
INDEX=OUT/'dispatches/federal/editions.json'
RECORDS=CACHE/'dispatches/federal.json.gz'
LIFE=14*DAY
LAG=H
CALENDAR=re.compile(r'([A-Z][a-z]+ \d{1,2}, \d{4})')
TIME=re.compile(r'(?:[Ff]or release at|[Ee]mbargoed until)\s*(\d{1,2}):(\d\d)\s*([ap])\.?m\.?\s*(ES[Tt]|ED[Tt]|ET)?',re.I)


def calendar(node):
    if node is None:return None
    text=clean(node.get_text(' '))
    matches=CALENDAR.findall(text)
    if len(matches)!=1:return None
    try:return datetime.strptime(matches[0],'%B %d, %Y').date()
    except ValueError:return None


def availability(issued,heading,updated):
    if not updated or not heading or issued.date()!=heading or updated<heading:return 0
    if updated==heading:return int(issued.timestamp())+LAG
    # Do not retroactively substitute later edits on the original publication date.
    dt=datetime.combine(updated+timedelta(days=1),datetime.min.time(),tzinfo=NY)
    return max(int(dt.timestamp()),int(issued.timestamp())+LAG)


def confirmed(issued,header):
    match=TIME.search(header)
    if not match:return True
    hh,mm,mer,zone=match.groups()
    hour=int(hh)%12+(12 if mer.lower()=='p'else 0)
    return (hour,int(mm))==(issued.hour,issued.minute)and (
        not zone or zone.upper()in ('ET',issued.tzname()))


def extract(row,raw):
    sheet=BeautifulSoup(raw,'lxml')
    header=sheet.select_one('#article > .heading')
    zones=sheet.select('#article > .col-sm-8:not(.heading)')
    if header is None or len(zones)!=1:return 'missing',None
    updated=calendar(sheet.select_one('#lastUpdate'))
    issued=instant(row['publication'])
    date_=calendar(header.select_one('.article__time'))
    known=availability(issued,date_,updated)
    if not known:return 'clock',None
    if not confirmed(issued,clean(header.get_text(' '))):return 'conflict',None
    article=zones[0]
    for node in article.select('script,style,iframe,noscript,nav,.panel-attachments,.pull-right,.social-media'):
        node.decompose()
    body=clean(article.get_text(' '))
    if len(body)<100:return 'incomplete',None
    title=clean(row['title'])
    if not title:return 'untitled',None
    content=signature(body)
    doc=dict(uid=digest([row['url'],known,content]),stream='board_'+row['kind'],
          ts=known,title=title,url=row['url'],body=body,content=content,issuer='Federal Reserve Board',
          issued=int(issued.timestamp()),modified=updated.isoformat(),source=row['name'],
          edition=hashkey(raw),ranges=list(split_body(body)))
    return ('original_day'if updated==date_ else 'later_update'),doc


def config():
    return dict(code=sha(Path(__file__)),source=sha(ARCHIVED),seed=SEED,life=LIFE,delay=LAG,clock=sha(SETUP),
                dependencies=[sha(Path(m.__file__))for m in (value_board,value_dispatches)])


def convert():
    tic=monotonic();cfg=config()
    if INDEX.is_file():return editions()
    assert not (OUT/'frozen.json').exists()
    new={};seen=set();dt=read(ARCHIVED)['spec']
    assert dt['code']==sha(Path(value_board.__file__))
    jobs,files,excluded=sources(True)
    assert dt['index']==files and dt['other']==excluded
    notes=[];status=Counter()
    for r in jobs:
        n=r['name'];m,raw=fetch(n,r['url'],True)
        assert m['sha256']==dt['hashes'][n]
        label,d=extract(r,raw)if raw else ('status_'+str(m['status']),None)
        if d:
            if d['content']in seen:label='duplicate';d=None
            else:seen.add(d['content']);new[n]=d
        status[label]+=1
        notes.append(dict(name=n,source=r['kind'],url=r['url'],status=label,
           time=r['publication'],known=d['ts']if d else 0,bytes=len(d['body'].encode())if d else 0,
           digest=d['content']if d else '',sections=len(d['ranges'])if d else 0))
    assert len(dt['hashes'])==len(notes)
    save(RECORDS,gzip.compress(json.dumps(new,sort_keys=True).encode(),mtime=0))
    publish(INDEX,dict(cfg=cfg,file=sha(RECORDS),table=table(INDEX.with_suffix('.csv'),notes),
             counts=dict(status),unindexed=excluded,retained=len(new),utc=utc(),seconds=monotonic()-tic))
    print(utc(),len(notes),len(new),dict(status),round(monotonic()-tic,2))
    return new


@lru_cache(1)
def editions():
    m=read(INDEX)
    assert m['cfg']==config()and m['file']==sha(RECORDS)and m['table']==sha(INDEX.with_suffix('.csv'))
    return json.loads(gzip.decompress(RECORDS.read_bytes()))


def documents():
    all_=editions()
    keys=sorted(all_,key=lambda n:(all_[n]['ts'],n))
    times=[all_[n]['ts']for n in keys]
    for t in TASKS:
        u=data(t)
        for i in np.flatnonzero(u['source']!='support'):
            clock=int(u['times'][i]);uid=str(u['ids'][i])
            for name in keys[bisect_left(times,clock-LIFE):bisect_left(times,clock)]:
                d=all_[name]
                assert 0<clock-d['ts']<=LIFE and d['issued']<d['ts']
                yield uid,clock,d,name


if __name__=='__main__':
    ArgumentParser().parse_args()
    convert()
    build(LABEL,dict(**config(),articles=sha(INDEX)),documents())
