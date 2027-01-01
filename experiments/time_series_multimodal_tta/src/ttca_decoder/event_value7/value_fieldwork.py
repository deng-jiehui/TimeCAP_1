"""Clock-checked table adapters. Each observation has a public issue, interval, units and a local receipt."""
from value_data import (OUT,CACHE,SETUP,TASKS,DAY,SEED,SEEDS,Path,read,sha,utc,digest,publish,table,
       ArgumentParser,monotonic,defaultdict,Counter,lru_cache,np,data,save_npz)
from value_outlookmap import (AREA,MARK as MAP,FEATURES,library as polygons,active,REGIONS,
                 locations,SITES,H,NAME as OFFICE)
from value_cfe import (LISTING,contracts,parse,get,date,datetime,timezone,timedelta)
from value_bulletin import (manifest,read_for,CYCLES,GROUPS,horizon,parse_num)
from value_arrival import (reports,MARK as EARLIER,SCHEMAS,GUIDANCE,WEATHER,QUOTE,PUBLIC)
from value_askwhen import labels
from value_sources import save,hashkey
from value_discover import file as requests_
from value_casebook import CONTRACT,frequency,select
import value_cfe,value_outlookmap,value_arrival,value_bulletin,value_casebook
import gzip,json
from bisect import bisect_left

VX='futures curve'
SPC='convective outlook'
ROOT=AREA/'supplements'
VAULT=CACHE/'guide'
SERVICES=('exchange','electric','outlook')
SETTLEMENTS=6
SIZE=1500
AGE=5*DAY
WORDS={**SCHEMAS,
    GUIDANCE:SCHEMAS[GUIDANCE]|dict(thunder='earlier two-hour thunderstorm probability',
         lightning='two-hour lightning probability',convection='two-hour convection probability'),
    VX:dict(days='calendar days until expiration',settle='VIX futures settlement',
         change='settlement change in index points',volume='trade volume',
         interest='open interest',high='high price',low='low price'),
    SPC:dict(thunder='city in general thunderstorm or higher outline (0 or 1)',
         area='fraction of nine city and nearby points inside',risk='city categorical level (0 to 6)',
         exposure='mean categorical level across city and nearby points')}
CFE='Cboe monthly VIX futures term structure, daily changes and open interest'
CLAIM='NWS storm prediction center day {} severe thunderstorm risk outlook over {}'
ROW=dict(thunder='TP2',lightning='LP2',convection='CP2')
APPROVED=tuple(SCHEMAS)+(VX,SPC)


def mark(key):return ROOT/(key+'.json')


def cache(key):return VAULT/(key+'.json.gz')


def spec(key):
    if key=='exchange':files=[LISTING]+[f.with_suffix('.meta')for _,f,_ in contracts()]
    elif key=='electric':files=[manifest(CYCLES[0]),EARLIER]
    elif key=='outlook':files=[MAP]
    else:raise KeyError(key)
    return dict(code=sha(Path(__file__)),parents=[sha(Path(m.__file__))for m in
        (value_cfe,value_outlookmap,value_arrival,value_bulletin,value_casebook)],clock=sha(SETUP),
        discovery=sha(requests_('cal')),key=key,seed=SEED,files=[sha(f)for f in files],terms=WORDS,
        ages=AGE,duration=SETTLEMENTS,maximum=SIZE)


def issue(issuer,group,title,when,meta,vals):
    assert set(vals)<=set(WORDS[group])and len({len(g)for g in vals.values()})==1
    def token(v):
        if v is None or not np.isfinite(v):return '-'
        return f'{v:.8g}'
    head=issuer+' '+title+' (available by '+str(datetime.fromtimestamp(int(when),timezone.utc))+')'
    msg='\n'.join([head]+[k+' = '+' '.join(map(token,array))for k,array in vals.items()])
    assert len(msg)<=SIZE
    return dict(issuer=issuer,group=group,title=title,when=int(when),source=meta,body=msg,hash=hashkey(msg.encode()))


def parse_issue(r):
    assert hashkey(r['body'].encode())==r['hash']
    cols={}
    for row in r['body'].splitlines()[1:]:
        key,values=row.split(' = ')
        cols[key]=np.array([float(v)if v!='-'else np.nan for v in values.split()])
    assert len({len(g)for g in cols.values()})==1
    return cols


def days():
    groups=defaultdict(list)
    for expiry,f,url in contracts():
        get(f,url,True)
        for dt,r in parse(f.read_bytes(),expiry).items():
            groups[r['available']].append((dt,expiry,r['price'],url))
    return groups


def curve(rows,cut,clock):
    available=sorted((dt,exp,v,url)for dt,exp,v,url in rows if exp>clock and dt<clock)
    if len(available)<SETTLEMENTS:return None
    section=available[:SETTLEMENTS]
    assert len({a[0]for a in section})==1
    exp=np.array([d.month+d.year*12 for _,d,_,_ in section])
    if not np.all(np.diff(exp)==1):return None
    values=dict(days=[(d-clock).days for a,d,v,u in section])
    for col,k in zip(('settle','change','volume','interest','high','low'),
            ('Settle','Change','Total Volume','Open Interest','High','Low'),strict=True):
        values[col]=[d[k]if k not in ('High','Low')or(d[k]or 0.)>0 else None for _,_,d,_ in section]
    meta=dict(date=section[0][0].isoformat(),url=[q[3]for q in section],
               contracts=[q[1].isoformat()for q in section],order='nearest unexpired to furthest')
    return issue('CFE',VX,CFE,cut,meta,values)


def electrical(doc,clock):
    assert doc['when']<clock and doc['time']==clock-2*H
    d={}
    for field,k in ROW.items():
        a=np.full(24,np.nan)
        for j,raw in enumerate(doc['fields'][k]):
            # Two-hour forecast with valid period wholly within the requested horizon.
            end=doc['time']+(1+j)*H
            if not clock+2*H<=end<=clock+DAY:continue
            a[int((end-clock)//H)-1]=parse_num(raw,'TP2')*.01
        d[field]=a
    return d


def generate(key):
    if key=='exchange':
        by_time=days();calendar=sorted(by_time)
    if key=='outlook':events=polygons()
    for t in TASKS:
        u=data(t);areas=sorted(set(locations(t))&set(REGIONS))
        for ix in np.flatnonzero(u['source']!='support'):
            uid=u['ids'][ix];clock=int(u['times'][ix])
            if key=='exchange':
                j=bisect_left(calendar,clock)-1
                if j<0 or clock-calendar[j]>AGE:continue
                stamp=calendar[j]
                today=datetime.fromtimestamp(clock,timezone.utc).date()
                d=curve(by_time[stamp],stamp,today)
                if d:yield t,uid,clock,d
            if key=='electric':
                for loc in areas:
                    for site in GROUPS[loc]:
                        doc=read_for(site,clock,CYCLES[0])
                        if not doc:continue
                        fields=electrical(doc,clock)
                        if not any(np.isfinite(v).any()for v in fields.values()):continue
                        meta=dict(url=doc['url'],signature=doc['signature'],interval=[clock,clock+DAY])
                        yield t,uid,clock,issue('NWS LAMP '+site,GUIDANCE,'Lightning and thunder rows',
                           doc['when'],meta,fields)
            if key=='outlook':
                for loc in areas:
                    city=REGIONS[loc]
                    for day,d in active(events,clock,clock,clock+DAY).items():
                        meta={k:v for k,v in d.items()if k!='measurements'}
                        coverage=[max(clock,d['start']),min(clock+DAY,d['end'])]
                        assert coverage[1]>coverage[0]
                        meta.update(interval=coverage,city=city)
                        fields={k:[v]for k,v in d['measurements'][city].items()}
                        yield t,uid,clock,issue('SPC day '+str(day),SPC,CLAIM.format(day,city),
                            d['available'],meta,fields)


def build(key):
    if mark(key).is_file():
        archive(key);return
    assert not (OUT/'frozen.json').is_file()
    cfg=spec(key);start=monotonic()
    docs={};views=defaultdict(list);n=Counter()
    for t,uid,clock,r in generate(key):
        assert 0<r['when']<clock
        k=digest(r)
        assert docs.setdefault(k,r)==r and k not in views[uid]
        views[uid].append(k);n[t]+=1
    body=json.dumps(dict(docs=docs,views=views),sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    f=cache(key)
    if f.exists():assert gzip.decompress(f.read_bytes())==body
    else:save(f,gzip.compress(body,compresslevel=4,mtime=0))
    note=dict(issues=len(docs),subjects=len(views),allocations=dict(n))
    publish(mark(key),dict(spec=cfg,hash=sha(f),counts=note,utc=utc(),seconds=monotonic()-start))
    print(utc(),key,note,round(monotonic()-start,2))


@lru_cache(3)
def archive(key):
    d=read(mark(key));f=cache(key)
    assert d['spec']==spec(key)and d['hash']==sha(f)
    return json.loads(gzip.decompress(f.read_bytes()))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('steps',nargs='+',choices=SERVICES)
    for name in p.parse_args().steps:build(name)
