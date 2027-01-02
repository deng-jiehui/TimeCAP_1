"""Recover a precipitation bulletin only when its entire temperature/wind section was not issued."""
from value_gaugestations import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    Counter,ArgumentParser,codes,CALENDAR,CYCLES,SIGN,REGISTER,SHELF,marker,edition,verify,gzip,re,
    observation,DONE,WAIT,ROOT,catalog,stop,AREA,END)
from value_gaugetape import VAULT
from value_stationletters import (digest,write_file,timekey,datetime,timezone,BUFFER,H,decode,COLUMNS,
       save,as_bytes,lru_cache,defaultdict,OBSERVED,REPORTS,HOURS,OFFSET)
from value_bulletin import (ROWS,OPTIONAL,snapshot,POINTS)
import value_stationletters,value_weathercodes,value_gaugestations,value_bulletin
import csv,json

ADD=AREA/'recovery'
LOCAL=VAULT/'extra_guidance'
RECEIPT=ADD/'complete.json'
SECTION=('TMP','DPT','WDR','WSP','WGS')
HEADER=re.compile(rb' (K[A-Z0-9]{3}) +GFS LAMP GUIDANCE +(\d{1,2}/\d{1,2}/\d{4}) +(\d{2})00 UTC')


def adapted(lines,stamp):
    # Validate the original record without changing it. Place blank fixed-width rows into a temporary
    # view solely to reuse the established range/clock checks. Blank or omitted values are always NaN.
    keys=[v[:5].strip().decode('ascii')for v in lines]
    if len(set(keys))!=len(keys):raise ValueError('repeated row')
    if not keys or keys[0]!='UTC'or keys[-1]!='OBV':raise ValueError('missing terminator or hours')
    if (set(ROWS)-OPTIONAL-set(keys))!=set(SECTION):raise ValueError('not a precipitation layout')
    view=snapshot([lines[0]]+[(' '+k).encode()for k in SECTION]+lines[1:],stamp)
    for k in SECTION:
        assert view.pop(k)==['']*POINTS
    x=decode(dict(time=stamp,fields=view))
    assert x.shape==(POINTS,len(COLUMNS))
    for k in SECTION:
        if k in COLUMNS:assert np.isnan(x[:,COLUMNS.index(k)]).all()
    if not np.isfinite(x[:,COLUMNS.index('PPO')]).any():raise ValueError('no precipitation probability')
    return x


def text_record(raw,offset):
    lines=[]
    for row in raw[offset:offset+2600].splitlines():
        if not row.strip():break
        lines.append(row)
        if row[:5].strip()==b'OBV':break
    if not lines or lines[-1][:5].strip()!=b'OBV':raise ValueError('incomplete body')
    return lines


def unpack(raw,m,h,missing,src):
    found={};seen=Counter();bad=set();reasons=Counter()
    for head in HEADER.finditer(raw):
        code=head[1].decode()
        if code not in missing:continue
        seen[code]+=1
        ts=timekey(head[2].decode(),head[3].decode())
        if int(head[3])!=h or datetime.fromtimestamp(ts,timezone.utc).strftime('%Y%m')!=m:
            reasons['wrong issue']+=1;continue
        try:
            lines=text_record(raw,head.start());adapted(lines[1:],ts)
            text='\n'.join(v.decode('ascii').rstrip()for v in lines)
        except (UnicodeError,ValueError)as exc:
            reasons[str(exc)[:55]]+=1;continue
        uid=code+'@'+str(ts)
        if uid in found and found[uid]['body']!=text:bad.add(uid)
        found[uid]=dict(station=code,time=ts,when=ts+BUFFER,body=text,signature=digest(text),
                        url=src+'#byte='+str(head.start()))
    for uid in bad:del found[uid]
    reasons['conflict']=len(bad)
    return found,seen,reasons


def spec():
    return dict(code=sha(Path(__file__)),inventory=sha(END),origin=sha(SIGN),station=sha(REGISTER),
           parents=[sha(Path(m.__file__))for m in (value_bulletin,value_stationletters,value_gaugestations)],
           layout=list(SECTION),clock=BUFFER,seed=SEED,seeds=list(SEEDS))


def part(m,h):return ADD/(m+'_'+str(h)+'.json')
def article(m,h):return LOCAL/(m+'_'+str(h)+'.json.gz')


def scan(m,h,missing):
    tic=monotonic();f=part(m,h);p=article(m,h)
    source=edition(m,h)
    assert sha(source.with_suffix('.json'))==read(SIGN)['sources'][source.name]
    cfg=spec()|dict(month=m,cycle=h,scope=sorted(missing))
    if not f.exists():
        src=verify(source)
        entries,seen,bad=unpack(gzip.decompress(source.read_bytes()),m,h,missing,src['url'])
        bag=sorted(entries.values(),key=lambda v:(v['time'],v['station']))
        if not bag:raise ValueError('missing monthly bulletin set')
        for v in bag:assert v['when']<v['time']+(24-h)*H
        v=dict(**{k:np.array([v[k]for v in bag])for k in ('time','when','signature','station')},
               x=np.stack([adapted(v['body'].encode().splitlines()[1:],v['time'])for v in bag]))
        write_file(p.with_suffix('.npz'),v)
        save(p,gzip.compress(as_bytes(entries),mtime=0))
        publish(f,dict(cfg=cfg,articles=sha(p),values=sha(p.with_suffix('.npz')),seen=dict(seen),
               counts=dict(Counter(v['station']for v in bag)),bad=dict(bad),n=len(bag),
               seconds=monotonic()-tic,utc=utc()))
    a=read(f)
    assert a['cfg']==cfg and a['articles']==sha(p)and a['values']==sha(p.with_suffix('.npz'))
    return a


def build():
    tic=monotonic();settings=spec()
    if not RECEIPT.exists():
        LOCAL.mkdir(parents=True,exist_ok=True,mode=0o700)
        assert read(END)['summary']==sha(END.with_suffix('.csv'))
        with END.with_suffix('.csv').open()as f:rows=list(csv.DictReader(f))
        absent={v['id']for v in rows if int(v['header'])>0 and int(v['kept'])==0}
        assert absent
        counts=Counter();issued=Counter();cases={};errors=Counter()
        for j,m in enumerate(CALENDAR):
            for h in CYCLES:
                a=scan(m,h,absent)
                cases[part(m,h).stem]=sha(part(m,h))
                counts.update(a['counts']);issued.update(a['seen']);errors.update(a['bad'])
            if (j+1)%6==0:print(utc(),j+1,len(CALENDAR),sum(counts.values()),round(monotonic()-tic,2),flush=True)
        for r in rows:
            if r['id']in absent:assert int(r['header'])==issued[r['id']]
        publish(RECEIPT,dict(cfg=settings,cases=cases,seen=dict(issued),errors=dict(errors),kept=dict(counts),
               n=sum(counts.values()),utc=utc(),seconds=monotonic()-tic))
    h=read(RECEIPT)
    assert h['cfg']==settings
    return h


@lru_cache(2)
def extra(h):
    evidence=build();values=defaultdict(list)
    for m in CALENDAR:
        f,p=part(m,h),article(m,h)
        assert evidence['cases'][f.stem]==sha(f)
        a=read(f)
        assert a['articles']==sha(p)and a['values']==sha(p.with_suffix('.npz'))
        with np.load(p.with_suffix('.npz'),allow_pickle=False)as d:
            for k,v in d.items():values[k].append(v)
    return {k:np.concatenate(v)for k,v in values.items()}


if __name__=='__main__':
    ArgumentParser().parse_args()
    d=build()
    print(utc(),d['kept'],d['errors'],d['seconds'])
