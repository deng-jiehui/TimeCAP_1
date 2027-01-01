"""Earlier versions are a record of what changed. Never substitute a superseded product for a current one."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,CACHE,np,sha,Path,read,publish,digest,DAY,
              ArgumentParser,table,utc,monotonic,lru_cache,Counter,defaultdict,save_npz,data)
from value_archive import (MARK as RELEASE,archive,admit,locations,signature,local,LATEST,save)
from value_liveissue import SERIAL
from value_brief import taf_token,clean
from value_articlecontrast import EARLY,TRAIN,CLOSE,PHASES,FITSTAGES,informative
from value_assimilate import state
from bisect import bisect_left
import value_archive,value_brief,value_liveissue
import gzip,json,re

HOME=OUT/'edition_changes'
STASH=CACHE/'verbatim'/'changed'
OBSERVED=FITSTAGES+PHASES
BOUND=36*3600
SHINGLE=5
CONTEXT=4
TOKEN=re.compile(r"[A-Za-z0-9]+(?:[-:./][A-Za-z0-9]+)*[%]?|[+-][A-Za-z]+")
MARKUP=re.compile(r'^(?:FM|TEMPO|BECMG)\d{6}$',re.I)


def words(txt):
    return [m.group(0).lower()for m in TOKEN.finditer(txt)]


def phrase_diff(left,right,n=SHINGLE,context=CONTEXT):
    # Preserve left-to-right order and context, never insert an inferred reversal.
    other=set(zip(*(left[i:]for i in range(n))))
    if right==left:return ''
    if len(right)<n:return ' '.join(right)
    spans=[]
    for i,key in enumerate(zip(*(right[k:]for k in range(n)))):
        if key in other:continue
        a,b=max(0,i-context),min(i+n+context,len(right))
        if spans and spans[-1][1]>=a:spans[-1]=(spans[-1][0],b)
        else:spans.append((a,b))
    return '\n'.join(' '.join(right[a:b])for a,b in spans)


def points(doc,start,end):
    parts=sorted(doc['spans'],key=lambda r:r['start']);seen=set()
    for q in parts:
        a=q['start'];b=q['end'];kind=q.get('kind','')
        if b is None and kind=='Forecast':
            b=next((v['start']for v in parts if v['start']>a and v.get('kind')==kind),None)
        if b is None:continue
        x=max(a,start);y=min(b,end)
        if x>=y:continue
        with_codes=clean(q['text']).split()
        if kind:
            with_codes=[u for u in with_codes if not MARKUP.match(u)]
            info=[s for word in with_codes if (s:=taf_token(word))]
            with_codes=[kind]+with_codes+info
        level=(x,y,clean(' '.join(with_codes)))
        if level[2]and level not in seen:yield level
        seen.add(level)


def align(left,right,start,end):
    # Compare exactly coincident portions. A gap in either publication cannot create an edit.
    a=list(points(left,start,end));b=list(points(right,start,end))
    bounds=sorted({t for lo,hi,v in a+b for t in (lo,hi)})
    def at(rows,lo,hi):
        return ' '.join(sorted({v for x,y,v in rows if x<=lo<hi<=y}))
    runs=[]
    for lo,hi in zip(bounds,bounds[1:]):
        old=at(a,lo,hi);new=at(b,lo,hi)
        if not old or not new:continue
        if runs and runs[-1][1]==lo and runs[-1][2:]==(old,new):runs[-1]=(runs[-1][0],hi,old,new)
        else:runs.append((lo,hi,old,new))
    return runs


def contrast(a,b,first,last):
    assert a['issuer']==b['issuer'] and a['stream']==b['stream']and a['ts']<b['ts']<=first
    if b['stream']in LATEST:
        assert a['region']==b['region']
        pairs=align(a,b,first,last)
        if not pairs:return None
    else:
        # Other periodic publications are summaries of different moments, not necessarily revisions.
        pairs=[(None,None,a['body'],b['body'])]
    blocks=[]
    for lo,hi,lhs,rhs in pairs:
        x=words(lhs);y=words(rhs)
        if not x or not y:continue
        blocks.append(dict(start=lo,end=hi,before=lhs,after=rhs,added=phrase_diff(x,y),removed=phrase_diff(y,x)))
    if not blocks:return None
    return dict(issuer=b['issuer'],source=b['stream'],previous=a['ts'],time=b['ts'],
          old=a['content'],new=b['content'],old_url=a.get('url',''),url=b.get('url',''),
          heading=b['title'],items=blocks,validity='aligned'if b['stream']in LATEST else 'consecutive')


def local_documents(t,s):
    # Restore reports that were correctly invisible as stand-alone evidence after their replacement.
    source=defaultdict(lambda:defaultdict(dict));skips=Counter();files={}
    if locations(t):
        z=state(t,s);begin=int(min(z['times']))-BOUND;last=int(max(z['times']))
        for parser in (local.district,local.aviation):
            for row in parser(t,begin,last,skips,files):
                row=dict(row,content=signature(row['body']))
                source[(row['issuer'],row['stream'])][row['ts']][row['content']]=row
    return {k:(sorted(v),dict(v))for k,v in source.items()},dict(skips),files


def former(group,b,cut):
    if group is None:return
    ts,documents=group
    if b['ts']not in documents or b['content']not in documents[b['ts']]:return
    i=bisect_left(ts,b['ts'])-1
    if i<0 or ts[i]<cut-BOUND:return
    old=documents[ts[i]]
    if len(old)!=1 or len(documents[b['ts']])!=1:return
    a=next(iter(old.values()))
    if a['issued']>=b['issued']or a['region']!=b['region']:return
    return a


def proposals(r,d,pool,meter):
    sources=defaultdict(lambda:defaultdict(dict))
    cut=r['cut']
    for key in r['items']:
        doc=d['docs'][key]
        if doc['stream']not in SERIAL:continue
        assert doc['content']==signature(doc['body'])and admit(r,doc)
        sources[(doc['issuer'],doc['stream'])][doc['ts']][doc['content']]=doc
    for key,by_date in sorted(sources.items()):
        stamps=sorted(by_date)
        meter['current']+=1
        if len(by_date[stamps[-1]])!=1:meter['tie']+=1;continue
        b=next(iter(by_date[stamps[-1]].values()))
        if b['stream']in LATEST:a=former(pool.get(key),b,cut)
        elif len(stamps)>1 and len(by_date[stamps[-2]])==1:
            a=next(iter(by_date[stamps[-2]].values()))
        else:a=None
        if not a:meter['no earlier']+=1;continue
        assert a['ts']<b['ts']<cut<=r['start']<r['end']
        u=contrast(a,b,r['start'],r['end'])
        if not u:meter['disjoint']+=1;continue
        if not any(v['added']or v['removed']for v in u['items']):meter['same']+=1
        meter['paired']+=1
        yield u


def scan(t,s):
    z=state(t,s);meter=Counter();entries=[];ptr=[0]
    pool,skips,files=local_documents(t,s) if t in informative()else ({},{},{})
    d=archive()
    for j,uid in enumerate(z['ids']):
        r=d['views'][str(uid)]
        assert (r['task'],r['cut'],r['start'],r['end'])==(t,z['times'][j],z['start'][j],z['end'][j])
        if t in informative():
            for u in proposals(r,d,pool,meter):entries.append(dict(u,slot=j,cut=int(z['times'][j])))
        ptr.append(len(entries))
    assert sum(meter[k]for k in ('tie','no earlier','disjoint','paired'))==meter['current']
    return dict(rows=entries,ptr=ptr,ids=digest(z['ids'].tolist()),ledger=dict(meter),
                skipped=skips,archive=files)


def summary(t,s,d):
    for group in sorted({q['source']for q in d['rows']}):
        subset=[q for q in d['rows']if q['source']==group]
        def has(q,key):return any(item[key]for item in q['items'])
        changed=[q for q in subset if has(q,'added')or has(q,'removed')]
        yield dict(task=t,stage=s,channel=group,kind=subset[0]['validity'],windows=len(d['ptr'])-1,
              paired=len({q['slot']for q in subset}),pairs=len(subset),edits=len(changed),
              dates=len({q['slot']for q in changed}),shared=sum(len(q['items'])for q in subset),
              unique=len({q['old']for q in subset}),min_lag=min(q['cut']-q['time']for q in subset))


def note(s):return HOME/s/'complete.json'


def docfile(t,s):return STASH/s/(t+'.json.gz')


def setup(s):
    return dict(stage=s,seed=SEED,seeds=list(SEEDS),code=sha(Path(__file__)),original=sha(RELEASE),
        setup=sha(SETUP),sources=sha(local.MARK),age=BOUND,windows=SHINGLE,padding=CONTEXT,
        scope=list(SERIAL),dependencies=[sha(Path(m.__file__))for m in
                        (value_archive,value_brief,value_liveissue,local)])


@lru_cache(14)
def book(t,s):
    f=note(s);g=f.parent/(t+'.json')
    x=read(f);assert x['spec']==setup(s) and x['keys'][t]==sha(g)
    r=read(g);dest=docfile(t,s)
    assert r['spec']==x['spec']and r['hash']==sha(dest)
    d=json.loads(gzip.decompress(dest.read_bytes()))
    assert d['ids']==digest(state(t,s)['ids'].tolist()) and d['archive']==r['archive']
    return d


def run(s):
    tic=monotonic();f=note(s);cfg=setup(s)
    if f.exists():
        for t in TASKS:book(t,s)
        return
    keys={};stats=[]
    for t in TASKS:
        path=f.parent/(t+'.json');store=docfile(t,s)
        if not path.exists():
            b=scan(t,s)
            save(store,gzip.compress(json.dumps(b,sort_keys=True).encode(),compresslevel=3,mtime=0))
            publish(path,dict(spec=cfg,archive=b['archive'],hash=sha(store),summary=list(summary(t,s,b)),
                              meter=b['ledger'],skips=b['skipped']))
        rec=read(path)
        assert rec['spec']==cfg and rec['hash']==sha(store)
        keys[t]=sha(path);stats+=rec['summary']
        print(utc(),t,s,rec['meter'],round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,keys=keys,sheet=table(f.with_suffix('.csv'),stats),utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=OBSERVED);run(p.parse_args().stage)
