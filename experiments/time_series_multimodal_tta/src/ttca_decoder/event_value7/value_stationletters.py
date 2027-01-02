"""Read original station reports and settle only external, historical observations.
The held-back periods provide no settlements, even as auxiliary training examples.
"""
from value_stationorigin import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,STORE,DIRECTORY,CATALOG,
    CLOCK,PRODUCT,CYCLES,MONTHS,SECONDS,path,verify,os,gzip,sleep,flock,LOCK_NB,LOCK_EX,SESSION,
    save,hashkey,requests,REGISTRY,streams,receipt_config,GROUPS,BUFFER,ALL,snapshot,parse_num,block,H,
    datetime,timezone,timekey,re,state,WAIT,HEADER,WET,START,STOP,date_clock,REGIONS,locations,
    ORIGIN,LOCAL,MONTH0,CALENDAR,SIGN,STATUS,FORECAST,OBSERVATION,edition)
import value_stationorigin,value_airhour,value_specials,value_bulletin,value_weathercodes,json
from value_incrementbook import write_file

BULLETINS=ORIGIN/'hourlies'
SHELF=LOCAL/'hourlies'
REGISTER=BULLETINS/'catalog.json'
OBSERVED=BULLETINS/'settled.json'
REPORTS=SHELF/'settled.npz'
COLUMNS=('PPO','PCO','TMP','DPT','WDR','WSP','POZ','POS','TYP','CIG','VIS','P06',
         'TP2','LP2','CP2')
OUTCOMES=('moderate or heavy rain','rain at any intensity','only light rain','thunder','snow code',
          'precipitation code')
MINUTE=60
OFFSET=10*MINUTE
HOURS=25


@lru_cache(1)
def districts():
    x=read(REGISTRY)
    assert x['spec']==receipt_config()
    return x['districts']


def codes():return sorted(set(k for g in districts().values()for k in g))


def end():
    # Neither calibration nor review-period observations can become labels in this auxiliary ledger.
    v=[]
    for t in TASKS:
        if set(locations(t))&set(REGIONS):
            z=data(t);v.append(int(z['times'][z['stage']=='cal'].min()))
    return min(v)


def marker(m,h):return BULLETINS/(m+'_'+str(h)+'.json')


def record(m,h):return SHELF/(m+'_'+str(h)+'.json.gz')


def receipt(p):
    return dict(inputs=sha(p.with_suffix('.json')),definition=sha(Path(__file__)),register=sha(REGISTRY),
          station=sha(Path(value_stationorigin.__file__)),parser=sha(Path(value_bulletin.__file__)),
          seed=SEED,hours=HOURS,columns=list(COLUMNS),status=STATUS,clock=BUFFER,reference=sha(SIGN))


def read_file(m,h):
    p=edition(m,h);assert read(SIGN)['sources'][p.name]==sha(p.with_suffix('.json'))
    cfg=receipt(p);note=marker(m,h);target=record(m,h)
    if note.exists():
        d=read(note);assert d['cfg']==cfg and d['file']==sha(target)
        return d
    assert not (OUT/'frozen.json').exists()
    start=monotonic();source=verify(p);raw=gzip.decompress(p.read_bytes())
    shared=block(m,h)if m in MONTHS else {}
    wanted={'K'+k for k in codes()}
    if shared:
        assert set(ALL)<=wanted
        wanted-=set(ALL)
    trial=re.compile(rb' (K[A-Z0-9]{3}) +GFS LAMP GUIDANCE +(\d{1,2}/\d{1,2}/\d{4}) +(\d{2})00 UTC')
    totals=Counter();conflict=set();result={}
    for item in trial.finditer(raw):
        if item[1].decode() not in wanted:continue
        code,day,hour=[x.decode()for x in item.groups()]
        begin=timekey(day,hour)
        if int(hour)!=h or datetime.fromtimestamp(begin,timezone.utc).strftime('%Y%m')!=m:
            totals['misfiled']+=1;continue
        offset=item.start()
        lines=[]
        for b in raw[offset:offset+2600].splitlines():
            if not b.strip():break
            lines.append(b)
            if b[:5].strip()==b'OBV':break
        if not lines or lines[-1][:5].strip()!=b'OBV':
            totals['partial']+=1;continue
        try:
            snapshot(lines[1:],begin)
            body='\n'.join(s.decode('ascii').rstrip()for s in lines)
        except (ValueError,UnicodeError)as exc:
            totals[str(exc)[:42]]+=1;continue
        uid=code+'@'+str(begin)
        if uid in result and digest(body)!=result[uid]['signature']:conflict.add(uid)
        result[uid]=dict(station=code,time=begin,when=begin+BUFFER,body=body,signature=digest(body),
                         url=source['url']+'#byte='+str(offset))
    for uid in conflict:del result[uid]
    totals['conflict']=len(conflict)
    assert not set(shared)&set(result)
    save(target,gzip.compress(as_bytes(result),mtime=0))
    meta=dict(cfg=cfg,file=sha(target),records=len(result),existing=len(shared),added=sorted(set(
                x['station']for x in result.values())),status=dict(totals),seconds=monotonic()-start,utc=utc())
    publish(note,meta)
    return meta


def as_bytes(z):
    return json.dumps(z,separators=(',',':'),sort_keys=True,ensure_ascii=False,allow_nan=False).encode()


def read_blocks(m,h):
    read_file(m,h)
    d=json.loads(gzip.decompress(record(m,h).read_bytes()))
    if m in MONTHS:d.update(block(m,h))
    for code,j in d.items():
        assert code==j['station']+'@'+str(j['time'])and j['when']==j['time']+BUFFER
        assert j['signature']==digest(j['body'])
        yield j


def decode(j):
    source=j['time']
    if 'fields'in j:u=j['fields']
    else:u=snapshot(j['body'].encode().splitlines()[1:],source)
    d=np.full((HOURS,len(COLUMNS)),np.nan,np.float32)
    for i,key in enumerate(COLUMNS):
        if key not in u:continue
        values=np.array([parse_num(t,key)for t in u[key]])
        if key in ('CP2','LP2'):values[(values<0)|(values>100)]=np.nan
        d[:,i]=values
    return d


def build_forecasts():
    tic=monotonic();ref=read(SIGN)
    assert ref['spec']['source']==sha(Path(value_stationorigin.__file__))
    cfg=dict(program=sha(Path(__file__)),archive=sha(SIGN),stations=sha(REGISTRY),
          source=sha(Path(value_bulletin.__file__)),codes=codes(),origin=sha(SETUP),
          months=list(CALENDAR),cycles=list(CYCLES),columns=list(COLUMNS),seed=SEED)
    if REGISTER.exists():
        assert read(REGISTER)['cfg']==cfg
        return
    records={};counts=Counter();extra=set()
    for m in CALENDAR:
        for h in CYCLES:
            attrs=read_file(m,h)
            counts.update({k:attrs[k]for k in ('records','existing')});extra.update(attrs['added'])
            f=marker(m,h);p=SHELF/(f.stem+'.npz')
            seal=f.with_suffix('.values.json');key=sha(f)
            if not seal.exists():
                v=sorted(read_blocks(m,h),key=lambda r:(r['time'],r['station']))
                assert len(v)==attrs['records']+attrs['existing']
                info={k:np.array([j[k]for j in v])for k in ('station','time','when','signature')}
                info['x']=np.stack([decode(j)for j in v])
                write_file(p,info)
                publish(seal,dict(marker=key,file=sha(p)))
            assert read(seal)==dict(marker=key,file=sha(p))
            records[f.stem]=sha(seal)
        print(utc(),m,dict(counts),len(extra),round(monotonic()-tic,1),flush=True)
    publish(REGISTER,dict(cfg=cfg,records=records,counts=dict(counts),stations=sorted(extra),
                seconds=monotonic()-tic,utc=utc()))


def outcome(text):
    v=text.partition(' RMK')[0].split()
    tokens=[w for w in v if WET.fullmatch(w)]
    rain=[w for w in tokens if 'RA'in w]
    strong=any(not w.startswith('-')for w in rain)
    thunder=any(w.strip('+-').startswith(('TS','VCTS'))for w in v)
    return [strong,bool(rain),bool(rain)and not strong,thunder,any('SN'in w for w in tokens),bool(tokens)]


def observed(station,rows,until):
    # One original, nearest to the nominal hour. A tie goes to the earlier time, never the stronger report.
    # Conflicting or duplicate reports at an identical minute are discarded before ranking.
    data={};count=Counter()
    for r,when,text in rows:
        if when in data:
            count['ambiguous']+=1+(data[when]is not None)
            data[when]=None
        else:data[when]=(r,text)
    best={}
    for when,item in data.items():
        if item is None:continue
        idx,txt=item
        reason=state(station,when,txt)
        if reason!='original':count[reason]+=1;continue
        tick=date_clock(when)
        slot=((tick+H//2)//H)*H
        if slot+OFFSET+WAIT>=until:count['late']+=1;continue
        if abs(tick-slot)>OFFSET:count['outside']+=1;continue
        count['valid']+=1
        candidate=(abs(tick-slot),tick,idx,txt)
        if candidate[:2]<best.get(slot,(H,0))[:2]:best[slot]=candidate
    return best,count


def build_actual():
    tic=monotonic();until=end()
    cfg=dict(source=sha(REGISTRY),sort=sha(Path(value_weathercodes.__file__)),
        reader=sha(Path(value_specials.__file__)),time=until,offset=OFFSET,wait=WAIT,reference=OBSERVATION,
        program=sha(Path(__file__)),codes=codes(),classes=list(OUTCOMES),seed=SEED)
    if OBSERVED.exists():
        assert read(OBSERVED)['cfg']==cfg and read(OBSERVED)['file']==sha(REPORTS)
        return
    assert not (OUT/'frozen.json').exists()
    hours=np.arange(date_clock(START),until-OFFSET-WAIT,H)
    stations=codes();shape=(len(stations),len(hours))
    index=np.full(shape,-1,np.int32);tick=np.zeros(shape,np.int64)
    y=np.full((*shape,len(OUTCOMES)),-1,np.int8)
    tally=Counter();logs={}
    stop_date=datetime.fromtimestamp(until,timezone.utc).strftime('%Y-%m-%d')
    assert until%DAY==0
    for group,items in streams():
        queue=defaultdict(list)
        for r,(code,when,text) in enumerate(items):
            if when<stop_date:
                queue[code].append((r,when,text))
        for code in group:
            j=stations.index(code)
            info,stats=observed(code,queue[code],until)
            assert sum(stats.values())==len(queue[code])
            tally.update(stats)
            for slot,(_,s,i,txt)in info.items():
                pos=(slot-hours[0])//H
                assert hours[pos]==slot and index[j,pos]<0
                index[j,pos]=i;tick[j,pos]=s;y[j,pos]=outcome(txt)
            logs[code]=dict(rows=len(info),counts=dict(stats))
        print(utc(),group,int((index>=0).sum()),round(monotonic()-tic,2),flush=True)
    assert np.all((index>=0)==(y>=0).all(2))
    assert np.all(tick[index>=0]+WAIT<until)
    assert np.all(np.abs(tick-hours[None])[index>=0]<=OFFSET)
    write_file(REPORTS,dict(codes=stations,hours=hours,idx=index,report=tick,y=y))
    publish(OBSERVED,dict(cfg=cfg,file=sha(REPORTS),total=int((index>=0).sum()),sites=logs,counts=dict(tally),
        classes=(y>0).sum((0,1)).tolist(),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=('observations','letters'))
    if p.parse_args().stage=='observations':build_actual()
    else:build_forecasts()
