"""Trust a dated clinical table only as it was then available, retaining each issuer revision separately."""
from value_clinicarchive import (SEED,SEEDS,SETUP,TASKS,np,OUT,CACHE,Path,read,sha,publish,table,
      utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,data,clock,save,hashkey,
      requests,gzip,clean,BeautifulSoup,date,datetime,timezone,timedelta,parsedate_to_datetime,
      HERE,RAW,NOTE,EXAMPLE,WEEKS,ETC,PREFIX,STEP,period,link,days,path,verify,closed)
import value_clinicarchive
import json,re

BUNDLE=CACHE/'clinical_editions'/'issues.json.gz'
LEDGER=HERE/'issues.json'
HEAD=('Week','Total A','Total B','Percent Positive A','Percent Positive B','Total # Tested','% Positive')
LABEL='Influenza Positive Tests Reported to CDC by U.S. Clinical Laboratories'
TOLERANCE=.02
LAG=36*3600


def code(d):
    y,w=period(d)
    return f'{y}{w:02}'


def stamp(d,modified):
    if not modified:raise ValueError('no_stamp')
    v=parsedate_to_datetime(modified)
    if v is None or v.tzinfo is None:raise ValueError('no_time_zone')
    seconds=int(v.timestamp())
    finish=int(datetime(d.year,d.month,d.day,tzinfo=ETC).timestamp())+DAY
    if not 3*DAY<seconds-finish<=28*DAY:raise ValueError('outside_four_weeks')
    return seconds+LAG


def extract(vals,d):
    if len(vals)!=len(HEAD)or vals[0]!=code(d):raise ValueError('wrong_week')
    if not all(re.fullmatch(r'(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?',s)
               for s in vals[1:]):raise ValueError('format')
    a,b,x,y,n,z=[float(s.replace(',',''))for s in vals[1:]]
    if not (a.is_integer()and b.is_integer()and n.is_integer()and 0<=a+b<=n and n>0):
        raise ValueError('bad_denominator')
    if min(x,y,z)<0 or max(x,y,z)>100:raise ValueError('percent_range')
    # Allow at most two hundredths of a point across separately displayed, rounded percentages.
    err=max(abs(u*100/n-v)for u,v in ((a,x),(b,y),(a+b,z)))
    if err>TOLERANCE+1.e-9:raise ValueError('inconsistent')
    return dict(week=str(d),id=code(d),a=int(a),b=int(b),x=x,y=y,tests=int(n),percent=z,
             discrepancy=err,columns=list(vals))


def document(d,body):
    v=BeautifulSoup(body,'lxml')
    def text(n):return clean(n.get_text(' ',strip=True))if n else ''
    y,w=period(d)
    season=y-int(w<40);label=f'{season}-{season+1}'
    title=text(v.find('title'))
    if not re.fullmatch(r'INFLUENZA Isolates Data Table\s*Week 0?'+str(w)+r', Season '+label,
                       title,re.I):raise ValueError('title')
    tables=v.find_all('table')
    if len(tables)!=1:raise ValueError('table_count')
    t=tables[0]
    if text(t.find('caption'))!=LABEL+' '+label+' Season':raise ValueError('caption')
    rows=t.find_all('tr')
    if not 2<=len(rows)<=54:raise ValueError('row_count')
    if tuple(text(node)for node in rows[0].find_all(['td','th']))!=HEAD:
        raise ValueError('columns')
    # Rows occasionally wrap to the top. Trust only a complete, non-duplicated set of week IDs.
    values=[];rejected=Counter()
    linked={}
    for row in rows[1:]:
        cells=[text(r)for r in row.find_all(['td','th'])]
        if not cells or cells[0]in linked:raise ValueError('ambiguous_week')
        linked[cells[0]]=cells
    for j in range(len(linked)):
        before=d-j*STEP
        lo,n=period(before)
        if lo-int(n<40)!=season:raise ValueError('season')
        raw=linked.get(code(before),[])
        try:entry=extract(raw,before)
        except ValueError as err:
            if j==0 or str(err)=='wrong_week':raise
            rejected[str(err)]+=1
            continue
        values.append(entry)
    assert values[0]['week']==str(d)
    return values,dict(rejected)


def issue(d):
    v=verify(d)
    if v['code']!=200:raise ValueError('status_'+str(v['code']))
    a=stamp(d,v['modified'])
    body=gzip.decompress(path(d).read_bytes())
    assert hashkey(body)==v['content']
    values,miss=document(d,body)
    return dict(day=str(d),available=a,content=v['content'],url=v['url'],values=values,rejected=miss)


def config():
    closed()
    return dict(owner=sha(Path(__file__)),seed=SEED,table=sha(NOTE),schedule=sha(SETUP),
        tolerance=TOLERANCE,delay=LAG,calendar=WEEKS,example=EXAMPLE,columns=list(HEAD))


@lru_cache(1)
def issues():
    a=read(LEDGER);assert a['cfg']==config()and a['bundle']==sha(BUNDLE)
    assert a['table']==sha(LEDGER.with_suffix('.csv'))
    v=json.loads(gzip.decompress(BUNDLE.read_bytes()))
    assert digest(v)==a['key']
    return v


def latest(v,cut,lag=0):
    choices=[d for d in v if d['available']+lag<cut]
    if not choices:return None
    # A corrected old table arriving late must not replace a newer clinical week.
    end=max(d['day']for d in choices)
    z=[d for d in choices if d['day']==end]
    if len(z)!=1:return None
    if cut-z[0]['available']-lag>14*DAY:return None
    return z[0]


def build(preview=False):
    tic=monotonic();rows=[];items=[]
    if not preview:
        cfg=config()
        if LEDGER.exists():print(len(issues()));return
        assert not (OUT/'frozen.json').exists()
    for d in days():
        if preview and not path(d).with_suffix('.json').exists():break
        why='ok';n=0;at=0;bad=0
        try:v=issue(d)
        except ValueError as err:why=str(err)
        else:
            n=len(v['values']);at=v['available'];bad=sum(v['rejected'].values())
            items.append(v)
        rows.append(dict(day=str(d),state=why,available=at,fields=n,rejected=bad))
    counts=Counter(r['state']for r in rows)
    print(utc(),len(rows),counts,'rows',sum(r['fields']for r in rows),'rejected',sum(r['rejected']for r in rows))
    print('excluded',[(r['day'],r['state'])for r in rows if r['state']not in ('ok','status_404')][:10])
    if preview:return
    assert len({v['content']for v in items})==len(items)
    save(BUNDLE,gzip.compress(json.dumps(items,sort_keys=True,allow_nan=False).encode(),mtime=0))
    publish(LEDGER,dict(cfg=cfg,key=digest(items),counts=dict(counts),bundle=sha(BUNDLE),
            table=table(LEDGER.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))
    assert len(items)==len(issues())


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--preview',action='store_true')
    build(**vars(p.parse_args()))
