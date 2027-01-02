"""Can refusal decisions transfer across lead times? Freeze the prompts, reader and answer changes."""
from value_releasegain import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
     ArgumentParser,DAY,Counter,defaultdict,ROOT,LOCK,TRAIN,CLOSE,prior,combine,possible,samples,
     rewards,feedback,enabled,inventory,ISSUED,ASSET,SERIES,MATCH,HYBRID,amounts,subset_,evaluate_actions)
from value_releaseauditseq import RESULT,TERM,PAYOFF
from value_replyorder import price,choose
from value_purchases import value
import value_releasegain,value_releaseauditseq,value_purchases,csv

TEST=ROOT/'leads.json'
MERGED='all'
MATCHED='same'
GENERATED='proposed'
PRICED='automatic'
TRANSFER='shared_choice'
GROUPS=(GENERATED,PRICED,TRANSFER)
VERSIONS=(MERGED,MATCHED)


def subset(d,i):return {k:v[i]for k,v in d.items()}


def pooled(a,b,old,late):
    gamma=amounts(a)
    models=evaluate_actions(old,a,np.ones_like(gamma))
    return gamma,choose(price(models,b['p'],a['p']))


def experience(a,b,old,late,version):
    # Match by exact lag to the first minute of the prediction interval, never by eventual outcomes.
    s=old['start']-old['times'];e=late['start']-late['times']
    assert min(s)>=0 and min(e)>=0
    n,w=b['active'].shape
    out={k:np.zeros((n,w))for k in PAYOFF}
    auto=np.full(n,-1,int)
    names=np.array([len(s)if version==MERGED else sum(s==x)for x in e],int)
    for dt in np.unique(e):
        ok=s==dt if version==MATCHED else np.ones(len(s),bool)
        use=e==dt
        if not ok.any():continue
        scale,q=pooled(subset(a,ok),subset(b,use),subset_(old,ok),subset_(late,use))
        d=evaluate_actions(subset_(late,use),subset(b,use),scale)
        auto[use]=q
        for k in out:out[k][use]=d[k]
    out['seen']=b['hit']
    return names,auto,out


def summarize(t,jobs):
    z=combine(t);history=rewards(t);a=samples(history,0);b=samples(history,1)
    first=subset_(z,a['index']);last=subset_(z,b['index'])
    assert max(first['end'])<min(last['times'])
    np.testing.assert_array_equal(last['ids'],prior(t,TRAIN)['ids'])
    u=possible(last);n=len(last['ids'])
    asked=np.full(n,-1,int)
    for r in jobs:
        i=int(r['i'])
        assert last['ids'][i]==r['id']and u[i]
        asked[i]=int(r['j'])
    assert len(jobs)==sum(u)
    numbers=[];paid=[]
    methods={v:experience(a,b,first,last,v)for v in VERSIONS}
    for k,x in feedback(z,history)[-1].items():
        if k in PAYOFF:np.testing.assert_array_equal(methods[MERGED][-1][k],x)
    for version,(sample,cost,d)in methods.items():
        for query,q in zip(GROUPS,(asked,cost,methods[MERGED][1]),strict=True):
            j=np.where(u,q,-1)
            i=np.flatnonzero(j>=0);l=j[i]
            fields={k:float(d[k][i,l].sum())for k in PAYOFF}
            change=(last['start']-last['times'])/3600
            x=(first['start']-first['times'])/3600
            numbers.append(dict(t=t,version=version,question=query,n=n,prior=len(x),old_lagged=int(sum(x>0)),
               later_lagged=int(sum(change>0)),min_history=int(min(sample)),max_history=int(max(sample)),
               opportunities=int(u.sum()),calls=int(sum(u)if query==GENERATED else len(i)),
               resolved=len(i),**fields))
            for f in np.flatnonzero(u):
                m=j[f]
                p={k:float(d[k][f,m])if m>=0 else 0. for k in PAYOFF}
                paid.append(dict(t=t,i=int(f),id=str(last['ids'][f]),version=version,question=query,
                       lead=change[f],n=int(sample[f]),j=m,label=inventory(t)[m]['request']if m>=0 else '',**p))
    return numbers,paid


def config():
    return dict(source=sha(Path(__file__)),questions=sha(RESULT),aligned=sha(LOCK),seed=SEED,seeds=list(SEEDS),
           components=[sha(Path(m.__file__))for m in (value_releasegain,value_releaseauditseq,value_purchases)])


def run():
    cfg=config();tic=monotonic();dest=TEST.with_suffix('.csv');details=ROOT/'lead_transactions.csv'
    if TEST.exists():
        r=read(TEST)
        assert cfg==r['spec']and sha(dest)==r['summary']and sha(details)==r['receipts']
        return
    assert read(RESULT)['summary']==sha(RESULT.with_suffix('.csv'))
    with RESULT.with_suffix('.csv').open()as f:jobs=[r for r in csv.DictReader(f)if r['arm']==TERM]
    records=[];traces=[]
    for t in TASKS:
        if not enabled(t):continue
        numbers,paid=summarize(t,[r for r in jobs if r['t']==t])
        records+=numbers;traces+=paid
        print(utc(),t,numbers[0]['old_lagged'],numbers[3]['min_history'],round(monotonic()-tic,1),flush=True)
    publish(TEST,dict(spec=cfg,summary=table(dest,records),receipts=table(details,traces),utc=utc(),
                       seconds=monotonic()-tic))


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
