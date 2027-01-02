"""Local NWS climate statements. Retain the printed local reporting period, including partial days."""
from value_publicationtime import (SEED,SEEDS,TASKS,OUT,CACHE,SETUP,DAY,AIR,H,FMT,UTC,ADDRESS,date,datetime,
    timedelta,ArgumentParser,sha,sha256,read,Path,publish,digest,utc,table,save,np,data,lru_cache,Counter,
    defaultdict,requests,io,re,zipfile,monotonic,sleep,SITES,REGIONS,locations,QUANT,PRODUCTS,CACHE_,
    ARCHIVE,OUTPUT,MARK,BEFORE,MINUTE,file,validated,raw,
    LAG,Issue,seconds,clean,issue,late,receipt,verify,records)
from value_publicationtime import pfm
from value_rainwire import batches,scan
from value_localnotice import district
from value_data import save_npz
import value_rainwire,value_publicationtime,value_localnotice

GUIDE='https://www.weather.gov/lot/weather_observations_faq'
PREFIX=OUTPUT/'local'
SUMMARY=PREFIX/'complete.json'
PRODUCT=tuple(k for k in PRODUCTS if k.startswith('CLI'))
REPORT=re.compile(r'THE (.+?) CLIMATE SUMMARY FOR ([A-Z]+ \d{1,2} \d{4})\b')
AMOUNT=re.compile(r'PRECIPITATION \(IN\)\s+(TODAY|YESTERDAY)\s+(MM|T|\d{0,3}\.\d{1,2})R?(?:\s|$)')
UNTIL=re.compile(r'VALID TODAY AS OF (\d\d?)(\d\d) (AM|PM) LOCAL TIME')
EFFECTS=('recorded rain incl light','recorded rain excluding light','recorded heavy rain','snow or ice',
   'recorded thunderstorm','fog','reported precipitation in inches','trace amount')
MAXAGE=36*H
EXTENDED=H


def measured(token):
    if token=='MM':return None,None
    if token=='T':return None,1
    return float(token),0


def forecast(text,period):
    marker='THE FOLLOWING WEATHER WAS RECORDED '+period+'.'
    if marker not in text:return None
    lines=text.split(marker,1)[1].split('RELATIVE HUMIDITY',1)
    if len(lines)!=2 or not lines[0].strip()or len(lines[0])>512:return None
    codes={' '.join(l.split()) for l in lines[0].strip().splitlines()if l.strip()}
    return [int(bool(codes&{'LIGHT RAIN','RAIN','HEAVY RAIN'})),
           int(bool(codes&{'RAIN','HEAVY RAIN'})),int('HEAVY RAIN'in codes),
           int(any('SNOW'in k or 'FREEZING'in k or 'SLEET'in k or 'ICE PELLET'in k for k in codes)),
           int(any('THUNDER'in k for k in codes)),int(any('FOG'in k for k in codes))]


def statement(r):
    text=r.text
    posted=next(pfm.STAMP.fullmatch(' '.join(l.split()))for l in text.splitlines()[:19]
                if pfm.STAMP.fullmatch(' '.join(l.split())))
    printday=datetime.strptime(posted[5],'%b %d %Y')
    normalized=' '.join(text.split())
    m=REPORT.search(normalized);a=AMOUNT.search(normalized)
    if not m or not a:raise ValueError('missing fields')
    when=datetime.strptime(m[2],'%B %d %Y')
    if when!=printday-timedelta(days=int(a[1]=='YESTERDAY')):raise ValueError('date mismatch')
    u=UNTIL.search(normalized)
    scope=a[1]
    if scope=='TODAY':
        if not u:raise ValueError('time unknown')
        minute=int(u[1])%12*60+int(u[2])+720*int(u[3]=='PM')
        if when+timedelta(minutes=minute)+pfm.ZONE[posted[4]]*timedelta(hours=1)>datetime.fromtimestamp(
             r.posted,UTC).replace(tzinfo=None):raise ValueError('early report')
        local='%02d:%02d'%(minute//60,minute%60)
    else:local='reported day'
    wc=forecast(text,scope)
    if not wc:wc=[None]*6
    readings=[*wc,*measured(a[2])]
    if all(v is None for v in readings):raise ValueError('empty report')
    return receipt(r)|dict(place=m[1],day=when.date().isoformat(),period=scope,until=local,
          observation=a[2],values=readings)


def report(k):
    log=Counter();out=[]
    for r in records(k,log):
        try:d=statement(r)
        except (ValueError,StopIteration)as e:log[str(e)or 'clock']+=1;continue
        out.append(d)
    return sorted(out,key=lambda a:(a['available'],a['sha'])),dict(log)


def keys(rows):
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['place']].append(i)
    return groups


def choose(rows,indices,times,delay):
    t=np.array([rows[i]['available']for i in indices])
    assert len(t)>0 and np.all(np.diff(t)>=0)and delay>=0
    pos=np.searchsorted(t,times-delay,side='left')-1
    use=(pos>=0)&(times-t[pos]<=MAXAGE)
    pair=np.maximum(pos-1,0)
    conflict=(pos>0)&(t[pair]==t[pos])
    choice=np.where(use&~conflict,np.array(indices)[pos],-1)
    for i,v in enumerate(choice):
        if v>=0:assert rows[v]['available']+delay<times[i]
    return choice


def config():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),raw=sha(MARK),source=sha(SETUP),
            rule=GUIDE,columns=list(EFFECTS),ages=[LAG,EXTENDED,MAXAGE],
            dependencies=[sha(Path(m.__file__))for m in (value_publicationtime,value_rainwire,value_localnotice)])


def path(k):return PREFIX/(k+'.json')


def run():
    tic=monotonic();validated();cfg=config()
    if SUMMARY.exists():validate();return
    files={};rows=[]
    for k in PRODUCT:
        f=path(k)
        if not f.exists():
            lines,stats=report(k)
            publish(f,dict(spec=cfg,records=lines,stats=stats,hash=digest(lines)))
        m=read(f)
        assert m['spec']==cfg and m['hash']==digest(m['records'])
        places=keys(m['records'])
        files[k]=sha(f)
        rows.append(dict(product=k,verified=m['stats'].get('verified',0),usable=len(m['records']),
            places='|'.join(f'{p} {len(ix)}'for p,ix in places.items())))
    publish(SUMMARY,dict(spec=cfg,files=files,table=table(SUMMARY.with_suffix('.csv'),rows),
                        utc=utc(),seconds=monotonic()-tic))
    print(utc(),rows)


@lru_cache(1)
def validate():
    m=read(SUMMARY)
    assert m['spec']==config()and m['table']==sha(SUMMARY.with_suffix('.csv'))
    return m


@lru_cache(10)
def catalogue(k):
    p=path(k)
    assert sha(p)==validate()['files'][k]
    return read(p)['records']


if __name__=='__main__':
    ArgumentParser().parse_args();run()
