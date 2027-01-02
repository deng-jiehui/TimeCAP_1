"""Bind one pre-search choice per forecast with explicit availability and schedule-preserving swaps."""
from value_issuecredit import (SEED,SEEDS,TASKS,np,sha,Path,read,publish,digest,ArgumentParser,table,
    utc,monotonic,lru_cache,Counter,PRIOR,PRIMARY,CLOUD,ROUTES,base,metadata,PHASES,CLOSE,TRAIN,
    CURRENT,CHANGE,CLOCK,NOW,DELAYED,DELAYS,LOTS,ISSUER,LANGUAGE,ALGORITHMS,AUTO,LOCK,MAIN,READY,
    SELECTABLE,ADMIT,OPEN,CONFIRM,ORIGINAL,RULES,FACT,HIDE,FLIP,UPDATED,BLIND,REVERSE,CUE,plan,prior,
    ASK,NEWEST,DENSE,CONDITIONAL,bids,PURCHASE,FIX,possible)
from value_bodypolicy import assign
from value_pairorders import (PORTFOLIO,SPECIALIST,STANDARD,MATCH,SAME,FORCED,BEGIN,REVISED,TRY,
                           AUTOMATED,ASSIGNED,SHARED)
import value_issuecredit,value_bodypolicy,value_pairorders

ROOT=LOTS/'orders'
REFERENCE=PRIMARY+'_'+PORTFOLIO
LANGUAGE_ONLY=PRIMARY+'_'+SPECIALIST
UNMATCHED='without_binding'
CONSENSUS='unanimous'
REMOVED='without_expansion'
ABLATED={UNMATCHED:OPEN,CONSENSUS:CONFIRM,REMOVED:ORIGINAL}
PLAIN='without_direct'
ANALYSIS=(FACT,FACT+CUE,UPDATED,MAIN,BLIND,REVERSE,HIDE,FLIP)
OWNER='robot'


def best(indices,score,backup):
    assert len(indices)
    a=score[indices]
    return indices[int(np.argmax(a if a.max()>0. else backup[indices]))]


def baseline(rows,request,scores,raw,require_section=False):
    # The same publication can be retrieved by issuer directly, even if a phrase never mentions it.
    eligible={}
    for i,row in enumerate(rows):
        if row['arm']in ALGORITHMS and (not require_section or row['section']>=0):
            eligible.setdefault(row['view'],[]).append(i)
    result=np.full(len(request),-1,int)
    for j in np.flatnonzero(request>=0):
        key=rows[request[j]]['view']
        result[j]=best(eligible[key],scores[j],raw[j])
    return result


def fixed(rows,calendar,arm=None,rule=ADMIT):
    # Keep the same question group including the target class. A STOP has zero cost.
    by_key={(r['section'],r['arm']):j for j,r in enumerate(rows)if r['rule']==rule}
    result=np.full(len(calendar),-1,int)
    for i in np.flatnonzero(calendar>=0):
        r=rows[calendar[i]]
        assert r['section']>=0
        k=by_key[r['section'],arm if arm is not None else r['arm']]
        if rows[k]['ready']:result[i]=k
    return result


def sell(rows,allowed,score,raw):
    def compete(arms):
        ids=[i for i,r in enumerate(rows)if r['arm']in arms and r['ready']and r['rule']in ('',ADMIT)]
        return assign(ids,allowed,score,raw)
    auto,always_auto=compete(ALGORITHMS)
    own,forced=compete(SELECTABLE)
    joint,always=compete(ALGORITHMS+SELECTABLE)
    matched=baseline(rows,joint,score,raw)
    same=baseline(rows,own,score,raw)
    assert np.all((joint==auto)|(joint==own))
    # A tie with automatic has to prefer automatic, including across different question groups.
    for i in np.flatnonzero((joint!=auto)&(auto>=0)):
        assert score[i,joint[i]]>score[i,auto[i]]
    out=dict(zip((PORTFOLIO,STANDARD,SPECIALIST,MATCH,SAME,FORCED,TRY,AUTOMATED),
                 (joint,auto,own,matched,same,always,forced,always_auto)))
    out[BEGIN]=compete(ALGORITHMS+SELECTABLE[:2])[0]
    out[REVISED]=compete(ALGORITHMS+SELECTABLE[2:])[0]
    out[PLAIN]=compete(AUTO)[0]
    for key,rule in ABLATED.items():out[key]=fixed(rows,own,rule=rule)
    for a,b in ((joint,matched),(own,same),*((own,out[k])for k in ABLATED)):
        np.testing.assert_array_equal(a>=0,b>=0)
        assert all(rows[x]['view']==rows[y]['view']for x,y in zip(a,b)if x>=0)
    # Automatic purchase dates and reader type. Resolve an issuer-only decision to the highest
    # scoring automatic query section of that type, BEFORE the search. No post-hit restriction.
    sections=baseline(rows,auto,score,raw,True)
    carry={k:fixed(rows,sections,k)for k in ANALYSIS}
    all4=np.logical_and.reduce([carry[k]>=0 for k in SELECTABLE])
    for k,ix in carry.items():
        out[OWNER+'_'+ASSIGNED+'_'+k]=ix
        if k in SELECTABLE:out[OWNER+'_'+SHARED+'_'+k]=np.where(all4,ix,-1)
    return out


def menu(t):
    m,h=prior(t)
    def prepare(r):
        if r['arm']in ALGORITHMS:return dict(r,ready=True,status='automatic')
        query=plan()[t][r['key']][r['arm']]
        return dict(r,ready=query['status']==READY,status=query['status'])
    return [prepare(r)for r in m['rows']],m,h


def reserve(t,s):
    rows,_,h=menu(t);z=base(t,s,PRIMARY);p=z['p'].mean(0)
    if h:assert max(base(t,TRAIN,PRIOR)['end'][h['ix']])<min(z['times'])
    score,raw=bids(h,p,PURCHASE),bids(h,p,FIX)
    assert score.shape==raw.shape==(len(p),len(rows))
    # Preserve original table indices for the receipts, but prioritize all automatic bids on ties.
    perm=np.asarray(sorted(range(len(rows)),key=lambda i:rows[i]['arm']not in ALGORITHMS),int)
    ops=sell([rows[i]for i in perm],possible(z),score[:,perm],raw[:,perm])
    return {k:np.r_[perm,-1][q]for k,q in ops.items()}


def note(s):return ROOT/s/'complete.json'


def spec(s):
    return dict(stage=s,training=sha(LOCK),script=sha(Path(__file__)),preexisting=metadata(s),seed=SEED,
        seeds=list(SEEDS),treatment=REFERENCE,arms=list(SELECTABLE),factors=list(ANALYSIS),
        algorithms=[sha(Path(m.__file__))for m in (value_issuecredit,value_bodypolicy,value_pairorders)])


def run(s):
    tic=monotonic();f=note(s);cfg=spec(s)
    if f.exists():checked(s);return
    ledger={};summary=[]
    for t in TASKS:
        rows,_,_=menu(t);z=base(t,s,PRIMARY)
        ops=reserve(t,s)
        ledger[t]=dict(ids=digest(z['ids'].tolist()),choices={k:v.tolist()for k,v in ops.items()})
        for k,v in ops.items():
            active=Counter(rows[j]['arm']for j in v if j>=0)
            summary.append(dict(task=t,arm=k,n=len(v),requested=int((v>=0).sum()),
                 authored=sum(n for key,n in active.items()if key in LANGUAGE),
                 new=sum(active[x]for x in (UPDATED,MAIN)),direct=active[ISSUER],
                 algorithm=sum(active[x]for x in ALGORITHMS)))
        print(utc(),s,t,len(rows),round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,orders=ledger,table=table(f.with_suffix('.csv'),summary),
           utc=utc(),seconds=monotonic()-tic))


@lru_cache(2)
def checked(s):
    f=note(s);x=read(f)
    assert x['spec']==spec(s)and x['table']==sha(f.with_suffix('.csv'))
    return x['orders']


def orders(t,s):
    x=checked(s)[t];z=base(t,s,PRIMARY)
    assert x['ids']==digest(z['ids'].tolist())
    return {k:np.asarray(v,int)for k,v in x['choices'].items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES);run(p.parse_args().phase)
