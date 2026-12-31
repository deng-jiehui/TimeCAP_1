"""Ingest hourly station guidance. Never infer a precipitation event from a missing field."""
from value_data import (CACHE,OUT,TASKS,PARTS,DAY,SETUP,np,utc,monotonic,read,sha,digest,publish,
             data,positions,save_npz,lru_cache,ArgumentParser,Path,defaultdict,Counter)
from value_airhour import STORE,MONTHS,CYCLES,verify,path,CLOCK,CATALOG,PRODUCT
from value_mosaic import clocks,REGIONS
from value_archive import locations
from value_sources import save
from datetime import datetime,timezone
import gzip,json,re
import value_airhour

ISSUES=OUT/'archive/guidance'
BOOK=CACHE/'hourly/chapters'
# Station metadata used for geographic searches. The decoder is independent of these identifiers.
GROUPS={'NWS/OKX':('KNYC','KLGA','KJFK','KEWR'),'NWS/MTR':('KSFO','KOAK','KSJC'),
        'NWS/HGX':('KHOU','KIAH','KSGR')}
ALL=tuple(x for a in GROUPS.values()for x in a)
STAMP=re.compile(rb' ('+b'|'.join(s.encode()for s in ALL)+rb') +GFS LAMP GUIDANCE +'
             rb'(\d{1,2}/\d{1,2}/\d{4}) +(\d{2})00 UTC')
BUFFER=90*60
ROWS=('UTC','TMP','DPT','WDR','WSP','WGS','PPO','PCO','P06','TP2','TC2','POZ','POS','TYP',
      'CLD','CIG','CCG','VIS','CVS','OBV')
CHANGES=('LP2','LC2','CP2','CC2')
OPTIONAL=set(CHANGES)|{'TP2','TC2','POZ','POS','TYP'}
NUMERIC=('TMP','DPT','WSP','PPO','P06','TP2','POZ','POS','CIG','VIS')
H=3600
POINTS=25
HISTORY=18
VALID=24


def timekey(day,hour):return int(datetime.strptime(day+' '+hour,'%m/%d/%Y %H').replace(tzinfo=timezone.utc).timestamp())


def fields(lines):
    result={}
    for raw in lines:
        msg=raw.decode('ascii').rstrip('\r')
        key=msg[:5].strip()
        if key in result or key not in ROWS+CHANGES:raise ValueError('row '+key)
        if msg[80:].strip():raise ValueError('long row')
        msg=msg.ljust(80)
        result[key]=[msg[a:a+3].strip() for a in range(5,80,3)]
    if not set(ROWS)-OPTIONAL<=set(result):raise ValueError('incomplete rows')
    for name in OPTIONAL:result.setdefault(name,['']*POINTS)
    return result


def snapshot(lines,source):
    row=fields(lines)
    actual=[int(token)for token in row['UTC']]
    assert len(actual)==POINTS
    if actual!=[(source//3600+j+1)%24 for j in range(POINTS)]:raise ValueError('hour mismatch')
    return row


def metadata(m,h):
    raw=path(m,h)
    return dict(archive=sha(raw.with_suffix('.json')),code=sha(Path(__file__)),cycle=h,month=m,lead=BUFFER,
            agency_clock=CLOCK,legend=PRODUCT,origin=CATALOG,stations=list(ALL))


def target(m,h):return BOOK/f'{m}_{h}.json.gz'


def read_cycle(month,hour,preview=False):
    raw=path(month,hour)
    cfg=metadata(month,hour)
    dest=target(month,hour)
    meta=dest.with_suffix('.meta')
    if meta.exists():
        block=read(meta)
        assert block['spec']==cfg and block['file']==sha(dest)
        return block
    assert not (OUT/'frozen.json').exists()
    upstream=verify(raw)
    totals=Counter()
    events={};unclear=set()
    content=gzip.decompress(raw.read_bytes())
    # A monthly public archive contains every station, including past and future cycle dates.
    # Each individual bulletin gets its own publication time and hash.
    for m in STAMP.finditer(content):
        station,day,hr=[x.decode()for x in m.groups()]
        issued=timekey(day,hr)
        if datetime.fromtimestamp(issued,timezone.utc).strftime('%Y%m')!=month or int(hr)!=hour:
            totals['outside archive']+=1
            continue
        offset=m.start()
        lines=[]
        for raw in content[offset:offset+2600].splitlines():
            if not raw.strip():break
            lines.append(raw)
            if raw[:5].strip()==b'OBV':break
        if not lines or lines[-1][:5].strip()!=b'OBV':
            totals['partial']+=1
            continue
        try:x=snapshot(lines[1:],issued)
        except (ValueError,UnicodeError)as err:
            totals[str(err)[:48]]+=1
            continue
        body='\n'.join(l.decode('ascii').rstrip()for l in lines)
        uid=station+'@'+str(issued)
        if uid in events and events[uid]['signature']!=digest(body):unclear.add(uid)
        events[uid]=dict(station=station,time=issued,when=issued+BUFFER,fields=x,body=body,
                     signature=digest(body),url=upstream['url']+'#byte='+str(offset))
    for uid in unclear:del events[uid]
    totals['conflict']+=len(unclear)
    assert len(events)>0,(month,hour,totals)
    if preview:return dict(count=len(events),errors=dict(totals),sample=next(iter(events.values())))
    payload=json.dumps(events,sort_keys=True,separators=(',',':')).encode()
    save(dest,gzip.compress(payload,mtime=0))
    rec=dict(spec=cfg,count=len(events),errors=dict(totals),file=sha(dest),utc=utc())
    save(meta,rec)
    return rec


def manifest(h):return ISSUES/f'run_{h}.json'


def parse(hour):
    start=monotonic()
    flag=manifest(hour)
    config=dict(parser=sha(Path(__file__)),clocks=sha(SETUP),
               reader=sha(Path(value_airhour.__file__)),months=list(MONTHS),cycle=hour)
    if flag.exists():
        assert read(flag)['spec']==config
        return
    assert not (OUT/'frozen.json').exists()
    total=0;issues=Counter();notes={}
    for m in MONTHS:
        x=read_cycle(m,hour)
        total+=x['count'];issues.update(x['errors'])
        notes[m]=sha(target(m,hour).with_suffix('.meta'))
        print(utc(),hour,m,x['count'],x['errors'],round(monotonic()-start,1),flush=True)
    publish(flag,dict(spec=config,data=notes,entries=total,errors=dict(issues),utc=utc(),seconds=monotonic()-start))


@lru_cache(14)
def block(m,h):
    info=read(manifest(h))
    assert info['spec']['parser']==sha(Path(__file__)) and sha(target(m,h).with_suffix('.meta'))==info['data'][m]
    assert read_cycle(m,h)['file']==sha(target(m,h))
    return json.loads(gzip.decompress(target(m,h).read_bytes()))


def read_for(station,cut,hour):
    assert hour in CYCLES and cut%DAY==0 and station in ALL
    issued=int(cut)-(24-hour)*H
    month=datetime.fromtimestamp(issued,timezone.utc).strftime('%Y%m')
    if month not in MONTHS:return None
    d=block(month,hour).get(station+'@'+str(issued))
    if d is not None:
        assert d['time']==issued and d['when']==issued+BUFFER<cut and d['station']==station
        assert digest(d['body'])==d['signature']
    return d


def parse_num(token,name):
    if name=='PCO':return {'N':0.,'Y':1.}.get(token,np.nan)
    if name=='TYP':return {'R':1.,'S':0.,'Z':0.}.get(token,np.nan)
    if not re.fullmatch(r'-?\d{1,3}',token):return np.nan
    v=int(token)
    if name in ('PPO','P06','TP2','POZ','POS')and not 0<=v<=100:return np.nan
    if v>=900:return np.nan
    return float(v)


def horizon(doc,start,n):
    """Use only stamps in [start,start+n hours). The 6h and 2h fields refer to periods ending at a stamp."""
    width={'P06':6,'TP2':2}
    result={}
    for name in (*NUMERIC,'PCO','TYP'):
        length=width.get(name,0)
        row=np.full(n,np.nan)
        for j,raw in enumerate(doc['fields'][name]):
            when=doc['time']+(1+j)*H
            offset=(when-start)//H
            assert when==start+offset*H
            if length:
                if not length<=offset<=n:continue
                offset-=1
            elif not 0<=offset<n:continue
            row[offset]=parse_num(raw,name)
        result[name]=row
    return result


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--hours',nargs='+',type=int,choices=CYCLES,default=CYCLES)
    for k in p.parse_args().hours:parse(k)
