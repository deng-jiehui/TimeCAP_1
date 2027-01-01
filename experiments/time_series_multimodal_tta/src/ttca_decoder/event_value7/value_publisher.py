"""Recover original editions from the publisher when the reading-room copy is late or missing."""
from value_economy import (NY,UTC,URLS,ROOT,STORE,LOCKED,SESSION,CACHE,day,DATE,sha,save,publish,
    Path,read,clean,SEED,Counter,re,monotonic,requests,hashkey,digest,utc,table,datetime,
    timedelta,time,flock,LOCK_EX,LOCK_NB,gzip,json,END,HOUR)
from value_calendar import MONTH
from email.utils import parsedate_to_datetime
from unittest.mock import patch
import value_economy

GLOBAL='https://www.bea.gov/sites/default/files/'
HERE=CACHE/'scratch/commerce'
MARK=STORE/'publisher.json'
CATALOG=CACHE/'editions/originals.json.gz'
QUARTERS={'first':1,'second':2,'third':3,'fourth':4,'4th':4}
EDITIONS={'advance':'adv','second':'2nd','third':'3rd'}
SPECIAL={'2019-08-29':'_0'}


def address(entry):
    name=entry['title']
    d=entry['date']
    if name.startswith('Gross Domestic Product'):
        q=re.search(r'(first|second|third|fourth|4th) quarter\b.{0,20}?\b(20\d\d)\b',name,re.I)
        e=re.search(r'\b(advance|second|third) estimate\b',name,re.I)
        if not(q and e):raise ValueError('ambiguous citation')
        quarter=QUARTERS[q[1].lower()]
        key='gdp'+str(quarter)+'q'+q[2][-2:]+'_'+EDITIONS[e[1].lower()]+SPECIAL.get(d,'')
    else:
        m=re.search('('+MONTH+r') (20\d\d)\b',name)
        if not m:raise ValueError('ambiguous citation')
        period=datetime.strptime(m[0],'%B %Y')
        key=('pi'if name.startswith('Personal')else 'trad')+period.strftime('%m%y')
    return GLOBAL+d[:7]+'/'+key+'.pdf'


def embargo(text):
    m=re.search(r'EMBARGOED UNTIL RELEASE AT (8:30|10:00) A\.M\. (E[SD]T), ([A-Z]+), ('+DATE+r')\b',
              clean(text).upper()[:380],re.I)
    if not m:raise ValueError('unknown embargo')
    h,mi=map(int,m[1].split(':'))
    value=day(m[4]).replace(hour=h,minute=mi,tzinfo=NY)
    if value.tzname()!=m[2]or value.strftime('%A').upper()!=m[3]:raise ValueError('offset or weekday conflict')
    return value.astimezone(UTC)


def source(url):
    assert url.startswith(GLOBAL)
    name=HERE/url[len(GLOBAL):].replace('/','_')
    meta=name.with_suffix('.json')
    if not meta.exists():
        for delay in (1.25,5.,15.):
            time.sleep(delay)
            try:
                with SESSION.get(url,timeout=(8,25),allow_redirects=False)as r:
                    if r.status_code in (403,429):raise RuntimeError('publisher declined request')
                    if r.status_code in (404,410)or 300<=r.status_code<400:raise ValueError('missing')
                    if r.status_code!=200:raise requests.RequestException('HTTP '+str(r.status_code))
                    raw=r.content
                    if len(raw)>24*1024**2 or not raw.startswith(b'%PDF'):raise ValueError('unexpected document')
                    save(name,raw)
                    save(meta,dict(source=url,sha=hashkey(raw),modified=r.headers.get('Last-Modified')))
                    break
            except requests.RequestException:
                if delay==15.:raise
    known=read(meta)
    assert known['source']==url and known['sha']==sha(name)
    if not known.get('modified'):raise ValueError('undated retrieval')
    modified=parsedate_to_datetime(known['modified'])
    if modified.tzinfo is None:raise ValueError('undated retrieval')
    return name.read_bytes(),int(modified.timestamp())


def original(entry):
    link=address(entry)
    raw,revision=source(link)
    if revision>int(datetime.fromisoformat(entry['date']).replace(tzinfo=UTC).timestamp())+15*24*HOUR:
        raise ValueError('late HTTP revision')
    with patch.object(value_economy,'fetch',return_value=raw),patch.object(value_economy,'embargo',embargo):
        item=value_economy.bulletin(dict(entry,url=link))
    # Release number and printed date must agree. Two or more releases can occur on the same date.
    number=re.search(r'BEA +\d{2}-\d{2,3}\b',entry['title'])
    if not number or number[0]not in item['body'][:390]:raise ValueError('issue number conflict')
    ts=max(item['ts'],revision+HOUR)
    if ts-item['published']>14*24*HOUR or str(datetime.fromtimestamp(ts,UTC).date())>=END:
        raise ValueError('late version')
    return dict(item,ts=ts,http_revision=revision,spans=[s for s in item['spans'] if s['start']>ts])


def build():
    tic=monotonic()
    cfg=dict(seed=SEED,code=sha(Path(__file__)),parser=sha(Path(value_economy.__file__)),base=sha(LOCKED))
    if MARK.exists():
        assert read(MARK)['spec']==cfg and read(MARK)['sha']==sha(CATALOG)
        return
    assert not(value_economy.OUT/'frozen.json').exists()
    HERE.mkdir(parents=True,exist_ok=True)
    with (HERE/'original.lock').open('a+')as f:
        flock(f,LOCK_EX|LOCK_NB)
        all_=read(URLS)['editions']
        assert sha(URLS)==read(LOCKED)['source']
        results={}
        rows=[]
        for i,x in enumerate(all_):
            record=read(ROOT/'parsed'/cfg['parser']/(x['key']+'.json'))
            if record['state']=='available':continue
            p=HERE/'parsed'/cfg['code']/(x['key']+'.json')
            if not p.exists():
                try:item=dict(state='available',document=original(x))
                except (ValueError,IndexError,KeyError)as e:item=dict(state=str(e))
                save(p,item)
            item=read(p)
            if item['state']=='available':
                result=item['document']
                assert result['url']==address(x)
                results[digest(result)]=result
            rows.append(dict(release=x['date'],item=x['key'],state=item['state']))
            if len(rows)%10==0:print(utc(),'checked',len(rows),'recovered',len(results))
        counts=dict(Counter(x['state']for x in rows))
        save(CATALOG,gzip.compress(json.dumps(results,sort_keys=True).encode(),mtime=0))
        print(utc(),counts,'schedules',sum(len(d['spans'])for d in results.values()))
        publish(MARK,dict(spec=cfg,counts=counts,sha=sha(CATALOG),inventory=table(STORE/'publisher.csv',rows),
                       seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':build()
