"""Single-report search over authentic terminal texts.

Annotate the printed future period, distinct from any benchmark offset. Preserve explicit limits
on the amendment service. No artificial continuity after the end of a report.
"""
from value_aerodrome import (PORTS,FILES,ROOT,MARK,FMT,UTC,H,batches,name,members,validate,
       AIR,OUT,SEED,SEEDS,TASKS,SETUP,Path,CACHE,DAY,read,sha,digest,publish,table,lru_cache,monotonic,
       ArgumentParser,Counter,defaultdict,data,np,utc,save,datetime,date,timezone,timedelta,sha256,re,
       taf_token,bisect_left,gzip,json,BASE,VAULT,DONE,LAG,MAXAGE,MARGIN,edition,choose,load as strictview)
from value_sources import hashkey
from value_data import save_npz
import value_aerodrome

NOTES=ROOT/'clock'
BULLETINS=VAULT.parent/'clock'
NOTE=NOTES/'complete.json'
FOOT=re.compile(rb'\s+AMD\s+NOT\s+SKED(?=(?:\s+AFT\s+\d{6})?\s*=(?:\s*)$)(?:\s+AFT\s+\d{6})?')


def coverage(port):
    # Revisit only the missing request slots. A source that misses today's printed window is
    # explicitly marked as adjacent. A new feature must never depend on the time of its next edit.
    t,=[task for task in TASKS if port in AIR.get(task,())]
    u=data(t);base=strictview(port)
    result=list(base);holes=[i for i,v in enumerate(base)if v is None and u['source'][i]!='support']
    slots={int(u['times'][i])for i in holes};times=np.array(sorted(slots))
    used=Counter();rows=[]
    for item in read(MARK)['items']:
        if item['port']!=port:continue
        path=FILES/item['file']
        for f,nom,raw in members(path.read_bytes(),port,date.fromisoformat(item['from_']),date.fromisoformat(item['to'])):
            j=times.searchsorted(nom+LAG,side="right")
            if j==len(times)or times[j]-nom>MAXAGE+MARGIN+LAG:continue
            stripped=FOOT.sub(b'',raw)
            row=edition(port,f,nom,stripped)
            if stripped!=raw:
                row.update(foot=True,sha=sha256(raw).hexdigest(),raw=' '.join(raw.decode('latin1').split()))
            rows.append(dict(archive=path.name,**row))
    rows.sort(key=lambda r:(r['ts'],r['file']))
    stamps=[r['ts']for r in rows]
    for i in holes:
        cut=int(u['times'][i])
        row,why=choose(rows,stamps,cut,cut,cut+DAY)
        used[why]+=1
        result[i]=row
        if row is not None and row.get('foot'):used['restored']+=1
    return t,result,dict(used)


def fields(text):
    # Public vocabulary only. Preserve exact intensity, vicinity and mixed precipitation codes.
    explicit=[]
    for w in text.split():
        s=taf_token(w)
        if s:explicit.append((w,s))
        if re.fullmatch(r'(?:FEW|SCT|BKN|OVC)\d{3}CB',w):explicit.append(('CB','cumulonimbus'))
    return explicit


def hours(r,start,end):
    for g in r['groups']:
        a,b=max(start,g['a']),min(end,g['b'])
        if not a<b:continue
        yield a,b,'primary'if g['kind']in ('initial','from')else g['kind'],fields(g['body'])


def paths(port):return NOTES/(port+'.json'),BULLETINS/(port+'.json.gz')


def cfg():return dict(code=sha(Path(__file__)),editions=sha(DONE),clock=sha(SETUP),
        lag=LAG,seed=SEED,parser=sha(Path(value_aerodrome.__file__)))


def run():
    tic=monotonic();params=cfg()
    if NOTE.exists():
        for p in PORTS:load(p)
        return
    assert not (OUT/'frozen.json').exists()
    files={};summary=[]
    for p in PORTS:
        note,file=paths(p)
        if not note.exists():
            t,records,added=coverage(p);u=data(t)
            spans=Counter()
            for i,r in enumerate(records):
                if not r:continue
                cut=int(u['times'][i])
                assert r['ts']<cut and cut-r['ts']<=MAXAGE
                use=tuple(hours(r,cut,cut+DAY))
                if use:spans['has']+=1
                if r['a']<=cut and r['b']>=cut+DAY:spans['full']+=1
                if r['b']<=u['start'][i]:spans['adjacent']+=1
            save(file,gzip.compress(json.dumps(records,sort_keys=True).encode(),mtime=0))
            publish(note,dict(cfg=params,task=t,extra=added,all_windows=dict(spans),hash=sha(file)))
        x=read(note);assert x['cfg']==params and x['hash']==sha(file)
        files[p]=sha(note)
        summary.append(dict(port=p,task=x['task'],**x['all_windows']))
        print(utc(),p,x['extra'],x['all_windows'])
    publish(NOTE,dict(cfg=params,files=files,seconds=monotonic()-tic,utc=utc(),table=table(NOTE.with_suffix('.csv'),summary)))


@lru_cache(10)
def load(port):
    note,f=paths(port)
    m=read(NOTE);q=read(note)
    assert m['cfg']==q['cfg']==cfg()and sha(f)==q['hash']and sha(note)==m['files'][port]
    return json.loads(gzip.decompress(f.read_bytes()))


if __name__=='__main__':ArgumentParser().parse_args();run()
