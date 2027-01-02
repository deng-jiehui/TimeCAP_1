"""Learn to explore relevant source matches before a separate paid retrieval decision."""
from value_crosssearch import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,digest,lru_cache,WORK,BANK,PANEL,scope,calendar,archive,credit,eligible,SCHEME,
    SPEC,PAID,TOPIC,TEXT,LEVELS,FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,
    query,question,fixed,MOTIVE,signature,storage,vi,META,plan,clean,write,request,REVISION,SYSTEM,LIMIT,
    prepare,jobs_path,done_path,code,cleanse,display,order,phrases,chosen,ASKED,CLOSED,EXTRA,LIVE,
    DEPTH,HIDDEN,MOVED,offered)
from value_crossbind import catalogue
from value_funnelaudit import ROOT,PROOF
import value_crosssearch,value_crossbind,value_funnelaudit

DRAFT=ROOT/'draft'
GEN=DRAFT/'queries.json'
CATALOG=DRAFT/'offers.json'
TAG='inventory_cross_reports'
ASK=('Generate a new search string for indexing reports in an offline study. This draft has no price. '
     'A later policy can skip all searches and decline returned reports. The query describes the current '
     'evidence you would look for to anticipate the event. Indexed reports are proxies, not observations '
     'of the future event. Look beyond the event location or instrument if useful. Prefer a type of '
     'report with a record of informative answers. No summary or assertion about a particular day. '
     'Return a free English search (2 to 16 words). A code is optional. Return STOP if indefensible.')


def group(t,v):
    kind=v['kind']
    lines=[]
    for key in dict.fromkeys(kind):
        name,fields=catalogue(calendar(t),key)
        lines.append('Report type '+key+' means '+name+'. Available fields: '+', '.join(fields)+'.')
    return lines


def prompt(r):
    t=r['t'];j=r['who'];k=r['event']
    assert j>=0 and k>=0
    d=archive(t);h=credit(t);ok=h['usable'][:,j,k]
    numbers=display(h['mean'][:,j,k]*1000.,ok,r['feedback'])
    lines=[question(t),MOTIVE[r['aim']],'Current background: '+', '.join(fixed(t))+'.',
        'Independent event: '+d['meaning'][j]+' / '+d['events'][k]+'.',
        'First source search: '+(r['phrase']or 'declined')+'.',*group(t,d)]
    if r['offered']:
        prev=', '.join(d['keys'][i]for i in r['offered'])
        lines.append('Search returned the following identifiers: '+prev+'.')
    lines.extend(['Earlier report sources in the inventory, with data type and reduction in squared '
        'error per 1000 dates for this event relative to historical frequency. Positive is useful. '
        'A question mark withholds a value. Only reports with adequate earlier coverage are listed.'])
    for i in np.flatnonzero(ok):
        lines.append(f"{d['label'][i]} | {d['kind'][i]} | {numbers[i]}")
    return '\n'.join([*lines,ASK])


def jobs():
    batch={t:{}for t in TASKS}
    for r in offered():
        if r['arm']not in SCHEME:continue
        d=batch[r['t']].setdefault(str(r['slot']),{})
        if r['event']>=0:d[r['arm']]=prompt(r)
    return batch


def spec():
    return dict(code=sha(Path(__file__)),prior=sha(value_crosssearch.RESOLVED),goal=sha(CLOSED),
         round_one=sha(ASKED),seed=SEED,seeds=list(SEEDS),model=REVISION,temperature=0.,top_p=1.,
         limit=LIMIT,system=digest(SYSTEM),vector=vi.EMB.name,neighbors=DEPTH,arms=list(SCHEME),
         modules=[sha(Path(m.__file__))for m in (value_crosssearch,value_crossbind)])


@lru_cache(2)
def launch(physical=None,only=False):
    path=jobs_path(DRAFT,TEXT);cfg=spec();d=prepare(DRAFT,TEXT,cfg,jobs)
    h=read(path)
    print(utc(),h['size'],h['distinct'],h['longest'],flush=True)
    if not only:return write(done_path(DRAFT,TEXT),path,d,cfg,physical)


@lru_cache(1)
def drafted():
    cfg=spec()|dict(replies=sha(done_path(DRAFT,TEXT)))
    if not GEN.exists():
        answers=launch();out=[]
        for r in offered():
            if r['arm']not in SCHEME:continue
            raw=answers[r['t']][str(r['slot'])].get(r['arm'],'')
            status,v=clean(raw)if raw else ('na','')
            out.append(r|dict(response=raw,status=status,terms=v))
        publish(GEN,dict(spec=cfg,rows=out,key=digest(out),table=table(GEN.with_suffix('.csv'),out)))
    q=read(GEN)
    assert q['spec']==cfg and q['key']==digest(q['rows'])
    return q['rows']


@lru_cache(6)
def descriptions(t):
    d=archive(t)
    lines=[]
    for key,label in zip(d['kind'],d['label']):
        name,fields=catalogue(calendar(t),key)
        lines.append('Source: '+label+'. '+name+'. '+', '.join(fields)+'.')
    return lines


def alternatives(r):
    d=archive(r['t']);j=r['who'];e=r['event']
    if min(j,e)<0:return {}
    return dict(generated=r['terms'],words=cleanse(r['terms'],d['keys']),first=r['phrase'],
         title=d['entities'][j]+' '+d['events'][e],meaning=d['meaning'][j]+' '+d['events'][e])


def strings():
    docs=set()
    for x in drafted():
        docs.update(descriptions(x['t']))
        docs.update(query(s,0)for s in alternatives(x).values()if s)
    return sorted(docs)


def setup():return spec()|dict(input=sha(GEN),data=digest(strings()))


def embed(device):
    assert device in (0,1)
    # Physical RTX 3090 0/1 map to logical 2/3. The shared loader verifies device name and UUID.
    with storage():vi.ingest(TAG,strings(),device,setup())


def search(row,text,vec):
    if not text:return []
    t=row['t'];d=archive(t);j,e=row['who'],row['event']
    valid=credit(t)['usable'][:,j,e]
    score=np.stack([vec[signature(x)]for x in descriptions(t)])@vec[signature(query(text,0))].astype(float)
    assert np.isfinite(score).all()
    targets={i for i,key in enumerate(d['keys'])if code(text,[key])==0}
    return order(score,np.flatnonzero(valid),targets)[:DEPTH].tolist()


@lru_cache(1)
def ready():
    path=META/(TAG+'.json');cfg=setup()|dict(index=sha(path))
    if not CATALOG.exists():
        assert read(path)['spec']['training']==setup()
        with storage():vec=vi.check_vectors(strings(),path)
        rows=[v|dict(menu={k:search(v,s,vec)for k,s in alternatives(v).items()})for v in drafted()]
        publish(CATALOG,dict(cfg=cfg,rows=rows,key=digest(rows),table=table(CATALOG.with_suffix('.csv'),rows)))
    q=read(CATALOG)
    assert q['cfg']==cfg and q['key']==digest(q['rows'])
    return q['rows']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('prepare','write','check','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage in ('write','embed'):
        assert a.physical is not None
        if a.stage=='write':launch(a.physical)
        else:embed(a.physical)
    elif a.stage=='prepare':launch(only=True)
    elif a.stage=='check':print(utc(),Counter((r['arm'],r['status'])for r in drafted()))
    else:print(utc(),len(ready()),len(strings()))
