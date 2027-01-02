"""Independent station inventory: original headers, retained forecasts, and separate past observation reports."""
from value_stationletters import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    Counter,ArgumentParser,codes,CALENDAR,CYCLES,SIGN,REGISTER,SHELF,marker,edition,verify,gzip,re)
from value_weathercodes import observation,DONE,WAIT
from value_gaugetape import ROOT,catalog,stop
import value_stationletters,value_weathercodes

AREA=ROOT/'coverage'
END=AREA/'complete.json'


def headers(raw,keys):
    # Deliberately use neither the production LAMP pattern nor its date, field or terminator checks.
    count=Counter();abbr=Counter();total=0;position=0
    while True:
        pos=raw.find(b'LAMP',position)
        if pos<0:break
        position=pos+4
        line=raw[raw.rfind(b'\n',max(0,pos-40),pos)+1:pos]if pos<40 or b'\n'in raw[pos-40:pos]else b''
        pieces=line.split()
        if not pieces:continue
        code=pieces[0].decode('ascii','ignore')
        total+=1
        if code in keys:count[code]+=1
        if 'K'+code in keys:abbr['K'+code]+=1
    absent=sorted(keys-set(count))
    if absent:
        token=rb'(?:'+b'|'.join(v.encode()for v in absent)+rb')'
        anywhere=Counter(v.decode()for v in re.findall(token,raw))
    else:anywhere=Counter()
    return dict(count),dict(abbr),dict(anywhere),total


def scan(m,h,keys,cfg):
    f=AREA/'calendar'/(m+'_'+str(h)+'.json')
    source=edition(m,h);note=marker(m,h)
    saved=SHELF/(note.stem+'.npz');check=note.with_suffix('.values.json')
    assert sha(source.with_suffix('.json'))==read(SIGN)['sources'][source.name]
    assert sha(check)==read(REGISTER)['records'][note.stem]and read(check)['file']==sha(saved)
    spec=dict(cfg=cfg,month=m,hour=h,inputs=sha(check))
    if not f.exists():
        tic=monotonic();verify(source)
        count,b,seen,n=headers(gzip.decompress(source.read_bytes()),keys)
        with np.load(saved,allow_pickle=False)as a:parsed=Counter(a['station'].tolist())
        assert n>=sum(parsed.values())
        rows=[dict(station=k,month=m,hour=h,header=count.get(k,0),short=b.get(k,0),
            other=seen.get(k,0),kept=parsed[k])for k in sorted(keys)]
        publish(f,dict(spec=spec,rows=rows,total=n,seconds=monotonic()-tic,utc=utc()))
    a=read(f);assert a['spec']==spec
    return a['rows'],f


def run():
    tic=monotonic()
    cfg=dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),index=sha(SIGN),headers=sha(REGISTER),
           reports=sha(DONE),modules=[sha(Path(m.__file__))for m in (value_stationletters,value_weathercodes)])
    if not END.exists():
        keys={'K'+c for c in codes()}
        entries=[];refs={}
        for j,m in enumerate(CALENDAR):
            for h in CYCLES:
                q,f=scan(m,h,keys,cfg);refs[f.stem]=sha(f);entries+=q
            if (j+1)%6==0:print(utc(),j+1,len(CALENDAR),round(monotonic()-tic,2),flush=True)
        z=catalog('C1');rows=[]
        for i,code in enumerate(z['entities']):
            group=[u for u in entries if u['station']==code]
            measures={k:int(sum(v[k]for v in group))for k in ('header','short','other','kept')}
            reports=observation(code[1:])
            tick=reports['clock'];s=reports['stamp']
            ok=s>0
            assert np.all((s+WAIT<tick[:,None])|~ok)
            use=tick<stop('C1')
            rows.append(dict(id=code,region=z['region'][i],**measures,asof=int((z['when'][:,i]>0).sum()),
                before=int(use.sum()),active=int(ok[use].any(1).sum()),recent=int(ok[use,0].sum()),
                reports=int(ok[use].sum())))
        publish(END,dict(cfg=cfg,files=refs,summary=table(END.with_suffix('.csv'),rows),
            month=table(AREA/'monthly.csv',entries),sites=len(rows),utc=utc(),seconds=monotonic()-tic))
    z=read(END)
    assert z['cfg']==cfg and z['summary']==sha(END.with_suffix('.csv'))and z['month']==sha(AREA/'monthly.csv')
    print(utc(),z['sites'],len(z['files']),round(z['seconds'],2))


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
