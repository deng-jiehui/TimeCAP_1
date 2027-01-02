"""Compile a free text request to its nearest documented, auditable proxy.
Approximate links are never presented as verbatim answers to the request.
"""
from value_casequestions import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address,
    combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,possible,pay,amounts,price,accepted,MAXIMUM,
    RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,LATE,starting,strict,mark,freeze,metadata,
    review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,storage,vi,META,
    signature,permutations,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,ROUND,RANGE,MOTIVE,plan,jobs_path,
    done_path,clean,intro,compose,prepare,report)
import value_caseweather
import value_casebooks,value_casequestions,value_incrementask,value_singletest

OUTPUT=ROUND/'link.json'
INDEX='external_consequence_request'
AUTO='direct'
ECHO='subject_only'
ATTRS=('descriptions','consequences','observables')
QUERY=('Retrieve a relevant reporting location or instrument.',
       'Find a comparable subsequent outcome that was actually recorded.',
       'Find a measurement of the earlier conditions described below.')
TYPES=('Source','Recorded outcome','Observable condition')


def auto(t,r):
    spec=SPEC[t];text=spec['question']+' '+spec['classes'][r['b']]
    return text


def questions(r):
    t=r['t'];text=auto(t,r)
    for k,a,b in ((r['arm'],r['topic'],r['phrase']),(ECHO,r['topic'],r['topic']),(AUTO,text,text)):
        if a and b:yield k,(b,a,b)


def statements(z,i):
    return [TYPES[i]+': '+s for s in z[ATTRS[i]]]


def query(text,i):
    return 'Instruct: '+QUERY[i]+'\nQuery: '+text


def strings(entries):
    u=set()
    for r in entries:
        z=catalog(calendar(r['t']))
        for i in range(len(ATTRS)):u.update(statements(z,i))
        for _,terms in questions(r):
            for i,d in enumerate(terms):u.add(query(d,i))
    return sorted(u)


def spec(entries):
    return dict(source=sha(Path(__file__)),model=vi.EMB.name,seed=SEED,seeds=list(SEEDS),
        columns=RANGE,requests=digest(entries),parents=[sha(Path(m.__file__))for m in
             (value_casebooks,value_casequestions,value_incrementask,vi)])


def embed(tag,entries,physical):
    assert physical in (0,1)
    # The vector loader verifies RTX 3090 UUID and physical 0/1 mapped to visible logical 2/3.
    with storage():vi.ingest(tag,strings(entries),physical,spec(entries))


def order(similarity,ix,exact):
    eligible=np.asarray(ix,int)
    ranked=eligible[np.argsort(-similarity[eligible],kind='stable')]
    return np.asarray([j for j in ranked if j in exact]+[j for j in ranked if j not in exact])


def rank(t,terms,vec):
    z=catalog(calendar(t))
    out=[]
    for i,term in enumerate(terms):
        q=vec[signature(query(term,i))].astype(float)
        values=np.stack([vec[signature(k)]for k in statements(z,i)])
        s=values@q
        assert np.isfinite(s).all()
        ix=scope(t)if i==0 else np.arange(len(s))
        match=set()
        if i==0:
            exact=set(re.findall(r'\b[A-Z0-9]{2,}\b',term))
            match={j for j in ix if z['entities'][j]in exact}
        sequence=order(s,ix,match)[:RANGE if i==2 else 1]
        out.append((sequence.tolist(),s[sequence].tolist()))
    (e,f),(v,g),(k,h)=out
    return dict(entity=e[0],outcome=v[0],features=k,near=z['descriptions'][e[0]],
             event=z['consequences'][v[0]],observed=z['observables'][k].tolist(),
             by_key=z['entities'][e[0]],relevance=f+g+h)


def resolve(tag,entries,output):
    tic=monotonic();vector=META/(tag+'.json')
    cfg=spec(entries)|dict(vector=sha(vector))
    if not output.exists():
        assert read(vector)['spec']['training']==spec(entries)
        with storage():vec=vi.check_vectors(strings(entries),vector)
        records=[];cache={}
        for row in entries:
            t=row['t'];m={}
            for mode,terms in questions(row):
                if (t,terms)not in cache:cache[t,terms]=rank(t,terms,vec)
                m[mode]=cache[t,terms]
            records.append(row|dict(found=m))
        publish(output,dict(cfg=cfg,items=records,digest=digest(records),count=len(cache),
             table=table(output.with_suffix('.csv'),records),seconds=monotonic()-tic,utc=utc()))
    b=read(output)
    assert b['cfg']==cfg and b['digest']==digest(b['items']) and b['table']==sha(output.with_suffix('.csv'))
    return b['items']


@lru_cache(1)
def links():return resolve(INDEX,report(),OUTPUT)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('operation',choices=('embed','read'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.operation=='embed':embed(INDEX,report(),a.physical)
    if a.operation=='read':
        r=links()
        print(utc(),len(r),read(OUTPUT)['count'])
