"""Restore the initial condition, changes and expiry directly from each NWS publication.

No target outcomes. Supersession is evaluated on available editions, never the last edit of a day.
"""
from value_terminals import (PORTS,FILES,ROOT,MARK,FMT,UTC,H,batches,name,members,validate,
       AIR,OUT,SEED,SEEDS,TASKS,SETUP,Path,CACHE,DAY,read,sha,digest,publish,table,lru_cache,monotonic,
       ArgumentParser,Counter,defaultdict,data,np,utc,save,datetime,date,timezone,timedelta,sha256,re)
from value_brief import taf_token
from bisect import bisect_left
import value_terminals,value_brief,gzip,json

BASE=ROOT/'editions'
VAULT=CACHE/'terminals/editions'
DONE=BASE/'complete.json'
LAG=H//2
MAXAGE=12*H
MARGIN=2*H
TOKEN=re.compile(r'\b(FM\d{6}|(?:PROB(?:30|40)(?:\s+TEMPO)?|TEMPO)\s+\d{4}/\d{4})\b')
SPAN=re.compile(r'(\d{4})/(\d{4})')
HEAD=re.compile(r'\b(K[A-Z0-9]{3})\s+(\d{6})Z\s+(\d{4})/(\d{4})\s+')


def instant(word,ref):
    """An issue, validity endpoint or change relative to a known publication date."""
    if len(word)not in (4,6)or not word.isdigit():raise ValueError('clock')
    day,hour,minute=int(word[:2]),int(word[2:4]),int(word[4:]or 0)
    if hour>24 or minute>=60 or (hour==24 and minute):raise ValueError('clock')
    base=datetime.fromtimestamp(ref,UTC).date()
    for shift in (-1,0,1,2,3):
        d=base+timedelta(days=shift)
        if d.day==day:
            return int(datetime(d.year,d.month,d.day,tzinfo=UTC).timestamp())+hour*H+minute*60
    raise ValueError('day')


def spans(text,a,b):
    # A new FM group replaces the previous prevailing forecast. TEMPO and PROB are overlays.
    words=list(TOKEN.finditer(text));breaks=[str(w[0])for w in words]
    pieces=[text[i:j].strip()for i,j in zip([0]+[w.end()for w in words],
                                          [w.start()for w in words]+[len(text)],strict=True)]
    if breaks and breaks[0].startswith('FM')and instant(breaks[0][2:],a)==a:
        pieces=pieces[1:];breaks=breaks[1:]
    if not all(pieces):raise ValueError('empty')
    rows=[];j=0
    for code,part in zip(['initial']+breaks,pieces,strict=True):
        if re.search(r'\b(?:NIL|AMD|CNL|BECMG|TEMPO|FM\d{4,}|PROB\d+)\b',part):
            raise ValueError('unrecognized')
        if code=='initial':kind,lo,hi='initial',a,b
        elif code.startswith('FM'):
            kind,lo,hi='from',instant(code[2:],a),b
            if lo<=rows[j]['a']:raise ValueError('order')
            rows[j]['b']=lo;j=len(rows)
        else:
            kind=code.split()[0].lower()
            m=SPAN.search(code);lo,hi=[instant(w,a)for w in m.groups()]
        if not a<=lo<hi<=b:raise ValueError('outside')
        rows.append(dict(kind=kind,a=lo,b=hi,body=part))
    return rows


def parse(port,t,payload):
    text=' '.join(payload.decode('latin1').split())
    hit=HEAD.search(text)
    if hit is None or hit[1]!=port:raise ValueError('header')
    issue=instant(hit[2],t)
    if abs(issue-t)>MARGIN:raise ValueError('edition')
    a,b=instant(hit[3],t),instant(hit[4],t)
    if not (0<b-a<=30*H and abs(a-issue)<=6*H and issue<b):raise ValueError('duration')
    body=text[hit.end():].split('=',1)[0].split(' RMK ')[0]
    groups=spans(body,a,b)
    return dict(issued=issue,ts=max(t,issue)+LAG,a=a,b=b,amended=' AMD 'in text[:hit.end()],
            groups=groups,raw=text)


def edition(port,f,t,payload):
    try:
        row=parse(port,t,payload)
    except ValueError as e:
        # With no reliable issue clock suppress rather than resurrect a possibly superseded report.
        hit=HEAD.search(' '.join(payload.decode('latin1').split()))
        try:ts=max(t,instant(hit[2],t))if hit else t
        except ValueError:ts=t
        row=dict(ts=ts+LAG,error=str(e))
    return dict(file=f,nominal=t,sha=sha256(payload).hexdigest(),**row)


def choose(rows,times,cut,start,end):
    j=bisect_left(times,cut)-1
    if j<0 or cut-times[j]>MAXAGE:return None,'missing'
    latest=rows[j]
    if j>0 and times[j-1]==times[j]and rows[j-1]['sha']!=latest['sha']:return None,'tied'
    if 'error'in latest:return None,'invalid'
    if latest['a']>=end or latest['b']<=start:return None,'disjoint'
    assert latest['issued']<=latest['ts']-LAG<cut-LAG and latest['nominal']<=latest['ts']-LAG
    return latest,'ok'


def extract(port,task,items):
    rows=[];counts=Counter()
    for item in items:
        if item['port']!=port:continue
        path=FILES/item['file']
        for f,t,buf in members(path.read_bytes(),port,date.fromisoformat(item['from_']),date.fromisoformat(item['to'])):
            row=edition(port,f,t,buf);row['archive']=path.name
            rows.append(row);counts[row.get('error','parsed')]+=1
    rows.sort(key=lambda r:(r['ts'],r['file']))
    times=[r['ts']for r in rows]
    info=data(task)
    observations=[];result=Counter()
    for i,cut in enumerate(info['times']):
        if info['source'][i]=='support':observations.append(None);continue
        x,why=choose(rows,times,int(cut),int(info['start'][i]),int(info['end'][i]))
        result[why]+=1;observations.append(x)
    return observations,dict(task=task,port=port,n=len(rows),parse=dict(counts),coverage=dict(result))


def spec():
    return dict(input=sha(MARK),data=sha(SETUP),code=sha(Path(__file__)),lag=LAG,age=MAXAGE,
          modules=[sha(Path(v.__file__))for v in (value_terminals,value_brief)],seed=SEED)


def paths(port):return BASE/(port+'.json'),VAULT/(port+'.json.gz')


def build():
    tic=monotonic();validate();cfg=spec()
    if DONE.exists():
        for port in PORTS:load(port)
        return
    assert not (OUT/'frozen.json').exists()
    summary={};records=read(MARK)['items']
    for port in PORTS:
        task,=[k for k in TASKS if port in AIR.get(k,())]
        note,f=paths(port)
        if not note.exists():
            archive,info=extract(port,task,records)
            save(f,gzip.compress(json.dumps(archive,sort_keys=True).encode(),mtime=0))
            publish(note,dict(cfg=cfg,details=info,bytes=sha(f)))
        x=read(note);assert x['cfg']==cfg and x['bytes']==sha(f)
        summary[port]=sha(note)
        print(utc(),port,x['details'])
    publish(DONE,dict(cfg=cfg,files=summary,seconds=monotonic()-tic,utc=utc()))


@lru_cache(10)
def load(port):
    note,f=paths(port)
    m=read(DONE);q=read(note)
    assert m['cfg']==q['cfg']==spec()and sha(f)==q['bytes']and sha(note)==m['files'][port]
    return json.loads(gzip.decompress(f.read_bytes()))


if __name__=='__main__':ArgumentParser().parse_args();build()
