"""Build an offline event index. Never confuse a URL path or GDELT coding with the article body."""
from value_dispatchfile import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,
    monotonic,utc,data,lru_cache,Counter,defaultdict,ArgumentParser,DAY,UTC,os,requests,time,re,
    flock,LOCK_EX,LOCK_NB,datetime,sha256,raw,issued,stamp,name,calendar,verify,CHECKED,cuts,TABLE,
    HOME,LABEL,OFFSETS,HOLD,BUCKET,INCEPTION,DOCS)
from value_pagecopy import write,stream,table
from urllib.parse import urlsplit,unquote,parse_qsl
import value_dispatchfile,value_pagecopy,math

READY=LABEL/'articles.json'
PAGES=HOME/'dispatches'
ITEMS=LABEL/'dispatches'
BOOK='https://data.gdeltproject.org/documentation/CAMEO.Manual.1.1b3.pdf'
URLWORDS=re.compile('[a-z]{3,30}')
PLAIN=re.compile(r'(?:[a-z0-9-]+\.)+[a-z]{2,24}')
TRACKING={'fbclid','gclid','ref','mc_cid','source','cmpid','utm'}
OMIT={'www','html','htm','article','articles','index','news','aspx','amp','story','php','com','https','http'}
ACTIONS=('','statement','appeal','intent','consult','diplomatic cooperation','material cooperation',
    'aid','yield','investigate','demand','disapprove','reject','threaten','protest','military posture',
    'reduce relations','coerce','assault','fight','mass violence')


def config():
    return dict(code=sha(Path(__file__)),dep=[sha(Path(v.__file__))for v in (value_dispatchfile,value_pagecopy)],
        documentation=[DOCS,BOOK],seed=SEED,input=sha(CHECKED),days=[0,1],waiting=HOLD)


def address(v):
    if not v.startswith(('http://','https://'))or len(v)>2048:return
    try:
        a=urlsplit(v)
        if a.username or a.password or a.port:return
        hostname=(a.hostname or '').lower().removeprefix('www.')
        if not PLAIN.fullmatch(hostname):return
        p=a.path.rstrip('/')
        if not p and not a.query:return
        tail=sorted((k,val)for k,val in parse_qsl(a.query,max_num_fields=40)
                if not k.lower().startswith('utm_')and k.lower()not in TRACKING)
        key=sha256(repr((hostname,p,tail)).encode()).hexdigest()
        # No tracking IDs, URLs, queries or markup enter the text input.
        w=' '.join(t for t in URLWORDS.findall(unquote(p).lower())if t not in OMIT)
        return key,hostname,w[:400]
    except (ValueError,UnicodeError):return


def convert(x,added,today,prev,bill):
    bill['rows']+=1
    if len(x)!=61 or x[59]!=added:
        bill['bad_batch']+=1
        return
    if x[1]not in (today,prev):
        bill['outside_day']+=1
        if x[1].startswith(b'19'):bill['pre_2000']+=1
        return
    try:
        turn=int(x[28]);quad=int(x[29]);g=float(x[30]);tone=float(x[34])
        if not (1<=turn<=20 and 1<=quad<=4 and -10<=g<=10 and -100<=tone<=100):
            raise ValueError()
        place=x[52].decode('utf-8')[:160]
        origin=(x[6]+b' '+x[7]).decode('utf-8').strip()[:120]
        other=(x[16]+b' '+x[17]).decode('utf-8').strip()[:120]
        roles=b' '.join(v for v in x[12:15]+x[22:25]if v).decode('utf-8')[:64]
        key=address(x[60].decode('utf-8'))
    except (ValueError,UnicodeError):
        bill['bad_data']+=1
        return
    if key is None:
        bill['bad_source']+=1
        return
    bill['valid']+=1
    # Keep each actor pair with its own verb, rather than manufacturing relations across the page.
    return key,(origin,other,place,roles,turn,quad,g,tone,int(x[1]==prev))


def group(lines,b,seen,bill):
    added=stamp(b).encode()
    today=added[:8];prev=stamp(b-DAY)[:8].encode()
    d={}
    for row in lines:
        a=convert(row.split(b'\t'),added,today,prev,bill)
        if not a:continue
        (j,host,w),event=a
        if j in seen:
            bill['prior_rows']+=1
            continue
        if j not in d:d[j]=[host,w,{}]
        d[j][2][event]=None
    seen.update(d)
    for k,(host,w,v)in d.items():
        bill['unique_links']+=1;bill['events']+=len(v);bill['words']+=int(bool(w))
        yield [k,host,w,list(v)]


def names(key):
    return ITEMS/(key+'.json'),PAGES/(key+'.jsonl.gz')


@lru_cache(1)
def calendar_():
    groups=defaultdict(list)
    for b in calendar():groups[stamp(b)[:6]].append(b)
    return dict(groups)


def months(a,schedule,seen,tally):
    for b in schedule:
        k=name(b)
        if k not in a['files']:
            yield dict(time=b,available=0,items=[])
            continue
        m=a['files'][k]
        assert m['modified']and m['modified']<=b+HOLD
        buf=(TABLE/k).read_bytes()
        assert m['digest']==sha256(buf).hexdigest()
        stat=Counter()
        values=list(group(raw(buf,k).splitlines(),b,seen,stat))
        assert stat['valid']+sum(stat[x]for x in ('outside_day','bad_source','bad_batch','bad_data'))==stat['rows']
        tally.update(stat);tally['files']+=1
        yield dict(time=b,available=b+HOLD,items=values,rows=dict(stat))


def assemble():
    tic=monotonic();cfg=config();a=verify()
    if not READY.exists():
        summary=Counter();seen=set();files={};rows=[]
        for month,schedule in calendar_().items():
            f,p=names(month)
            if not f.exists():
                stat=Counter()
                h=write(p,months(a,schedule,seen,stat))
                publish(f,dict(cfg=cfg,digest=h,index=len(seen),summary=dict(stat)))
            else:
                for batch in stream(p):
                    for v in batch['items']:seen.add(v[0])
            d=read(f);assert d['cfg']==cfg and d['digest']==sha(p)and d['index']==len(seen)
            summary.update(d['summary']);files[month]=sha(f)
            rows.append(dict(month=month,**d['summary']))
            print(utc(),month,len(seen),round(monotonic()-tic,1),flush=True)
        assert summary['files']==len(a['files'])and summary['unique_links']==len(seen)
        cols=sorted(summary)
        out=[{'month':r['month'],**{k:r.get(k,0)for k in cols}}for r in rows]
        publish(READY,dict(cfg=cfg,summary=dict(summary),files=files,utc=utc(),seconds=monotonic()-tic,
                        table=table(READY.with_suffix('.csv'),out)))
    print(verified()['summary'])


def verified():
    d=read(READY)
    assert d['cfg']==config()and d['table']==sha(READY.with_suffix('.csv'))
    return d


def batches():
    d=verified()
    for month,plan in calendar_().items():
        f,p=names(month)
        assert sha(f)==d['files'][month]and read(f)['digest']==sha(p)
        for t,g in zip(plan,stream(p),strict=True):
            assert g['time']==t and g['available']in (0,t+HOLD)
            yield g


if __name__=='__main__':assemble()
