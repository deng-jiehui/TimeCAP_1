"""Where did a request fail? Only use observed opportunities. Never infer uptake from the answer rate."""
from value_releasegain import (SEED,SEEDS,TASKS,digest,sha,Path,read,publish,table,utc,monotonic,
         np,lru_cache,ArgumentParser,DAY,Counter,defaultdict,ROOT,LOCK,TRAIN,CLOSE,prior,combine,pay,
         samples,rewards,feedback,enabled,possible,inventory,ISSUED,ASSET,SERIES,MATCH,HYBRID)
from value_replymatch import resolve,read_query,folders,FINAL,RETRY,WORDS,READY,tokens,STATS
from value_actionmarket import MARKET,catalog
import value_releasegain,value_replymatch

RESULT=ROOT/'requests_clock.json'
DRAFT='topic'
TERM='query'
MISSING=-1
REVISED='different_quantity'
GAP='not_in_registry'
NEXT='incompatible_horizon'
TAG='wrong_product_window'
AMBIG='ambiguous_quantity'
UNIT='wrong_units'
INTRADAY='intraday_not_daily'
PAIR='published_daily_pair'
BOUNDARY='forecasts_both'
ORIGINAL='earlier_single'
PAYOFF=('gain','delta','active','seen','changed')


def classify(x,lead):
    if 'wpc'in x:
        if (lead!=0 and {'next','within'}&x)or ('hour'in x and '24'not in x):return NEXT
        if 'probability'in x:return UNIT
        if 'km'in x and 'distance'not in x:return AMBIG
    if any(k.startswith('cli')for k in x):
        if {'past','last','hour'}&x:return TAG
        if {'recorded','excluding','inch'}<=x:return UNIT
    if 'next'in x and 'wpc'not in x:return NEXT
    if 'sgx'in x and {'hour','minute','intraday'}&x:return INTRADAY
    if {'minute','volume','correlation'}<=x and 'log1p'not in x:return AMBIG


@lru_cache(7)
def extensions(t):
    out={}
    for j,r in enumerate(inventory(t)):
        if r['kind']==MATCH:
            key=tokens('SGX Nikkei futures open interest change versus settlement')
            for suffix in (set(),{'price'}):out[key|suffix]=(j,PAIR)
        if r['kind']==HYBRID:out[tokens(r['request'])]=(j,BOUNDARY)
        if r['kind']==ISSUED and r['column'].endswith(' inch distance km'):
            out[tokens(r['request'])|{'threshold'}]=(j,'forecast_distance')
        if r['kind']==ISSUED and r['column'].endswith('threshold reached'):
            out[tokens(r['request']+' within 24 hours')]=(j,'same_window')
    return out


def match(rules,topic,word,old,lead):
    if topic['status']!=READY:return MISSING,topic['status']
    terms=tokens(topic['query']);query=tokens(word['query'])
    for term in (terms,query):
        reason=classify(term,lead)
        if reason:return MISSING,reason
    if terms in rules or query in rules:
        x=rules.get(terms);y=rules.get(query)
        return x if x==y else (MISSING,REVISED)
    if old>=0:return old,ORIGINAL
    return MISSING,GAP


def assess(t,z,h,d,questions,in_menu):
    assert set(questions)==set(map(str,np.flatnonzero(possible(z))))
    for k,r in questions.items():
        i=int(k);topic=r[RETRY]
        for name,b in ((DRAFT,topic),(TERM,r[RETRY+WORDS])):
            old,_=resolve(t,topic,b if name==TERM else None)
            j,reason=match(extensions(t),topic,b,old,int(z['start'][i]-z['times'][i]))
            if j>=0:
                v=inventory(t)[j];assert j==old or v['kind']in (MATCH,HYBRID,ISSUED)
            vals={f:float(d[f][i,j])if j>=0 else 0. for f in PAYOFF}
            yield dict(t=t,i=i,id=str(z['ids'][i]),menu=int(str(z['ids'][i])in in_menu),
                 arm=name,topic=topic['query'],terms=b['query'],old=int(old>=0),j=j,reason=reason,
                 answer=inventory(t)[j]['request']if j>=0 else '',**vals,
                 raw_gain=float(h['brier'][i,j])if j>=0 else 0.,raw_delta=float(h['net'][i,j])if j>=0 else 0.)


def config():
    return dict(source=sha(Path(__file__)),gains=sha(LOCK),old=sha(STATS),orders=sha(MARKET),
             draft=sha(folders(TRAIN,FINAL)),seeds=list(SEEDS),seed=SEED,
             scripts=[sha(Path(m.__file__))for m in (value_releasegain,value_replymatch)])


def run():
    cfg=config();tic=monotonic()
    if RESULT.exists():
        q=read(RESULT)
        assert q['spec']==cfg and q['summary']==sha(RESULT.with_suffix('.csv'))
        return
    prev=read_query(TRAIN);menu={r['id']for r in catalog(TRAIN)}
    rows=[]
    for t in TASKS:
        if not enabled(t):continue
        z,h,w,d=feedback(combine(t),rewards(t))
        np.testing.assert_array_equal(z['ids'],prior(t,TRAIN)['ids'])
        rows.extend(assess(t,z,h,d,prev[t],menu))
    assert len(rows)==2*len({v['id']for v in rows})
    for name in (DRAFT,TERM):
        g=[v for v in rows if v['arm']==name]
        print(name,len(g),sum(v['menu']for v in g),dict(Counter(v['reason']for v in g)))
        print({k:sum(v[k]for v in g)for k in ('old',*PAYOFF,'raw_gain','raw_delta')},flush=True)
    publish(RESULT,dict(spec=cfg,summary=table(RESULT.with_suffix('.csv'),rows),
             utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
