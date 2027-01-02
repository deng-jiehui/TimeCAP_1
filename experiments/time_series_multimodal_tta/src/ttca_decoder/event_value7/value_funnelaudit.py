"""Report sources lost to each of the successive screening steps using only the training ledger."""
from value_crossoptions import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,PANEL,scope,calendar,TRAINED,MISPAIRED,AVERAGE,
    AXES,UNIT,K,RIDGE,eligible,aligned,archive,estimates,regions,SPEC,combine,prior,TRAIN,EARLY,CLOSE,
    batches,subset_,possible,pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,control,normal,shift,fit_step,
    SUMMARY,credit,witnesses,weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,infer,unique_int,
    BRIDGE,DIRECT,FALSE,REVERSE,FALLBACK,PLANS,indices,claims,forecast,ledger,flag,complete,
    LIVE,OUTCOMES,EXTRA,TITLE,TERMS,chosen,STATS,PAID,LEVELS,SCHEME,plan,interpreted,ISSUED,orders,
    TRIAL,PROPOSALS,AUTO,TARGET,QUERY,FULL,SIMPLE,GROUP,DAY,EVENT,SOURCE,BUDGET,CLASS,SINGLE,
    ONLY,DO,OPEN,FAVORITE,QUOTE,PRIOR_MAP,APPROVED,SEARCH_ONLY,LETTERS,LITERAL,DIRECT_READ,
    ALL_DIRECT,ACTED,primary,further,candidates,notice,freeze_orders,booked,mechanical,limited,matched,costs,bids)
import value_crossoptions,value_crossledger,value_crosssearch,value_crossconfirm,value_crossdecode

ROOT=WORK/'inventory'
PROOF=ROOT/'support.json'
STAGES=('all','interpreted','confirmed','written','returned','approved','maximum_past')


def columns(menu,r,stage,h):
    s,j,k=menu.T
    if stage=='all':return np.ones(len(s),bool)
    if min(r['event'],r['who'])<0:return np.zeros(len(s),bool)
    subset=(r['event']==k)&(r['who']==j)
    if stage=='written'and not r['phrase']:return np.zeros(len(s),bool)
    if stage=='returned':return subset&np.isin(s,r['offered'])
    if stage=='approved':return subset&(s==r['source'])
    if stage=='maximum_past':return subset&(s==mechanical(h,r['who'],r['event']))
    return subset


def summarize(t):
    f=ledger(t);q=f['book']
    a=credit(t)
    n=len(q)
    items=[v for v in orders()if v['t']==t and v['arm']==BOTH]
    earlier=[r for r in interpreted()if r['t']==t and r['arm']==PAID]
    assert len(earlier)==len(items)==len(plan(t))
    stable=(f['active'].sum(0)>=ENOUGH)&(f['gain'].sum(0)>PREMIUM)&(f['delta'].sum(0)>=-1.e-9)
    scores=limited(f,len(q));rank=np.argsort(scores)
    out=[];cover={}
    for stage in STAGES:
        rows=earlier if stage=='interpreted'else items
        b=np.stack([columns(q,r,stage,a)for r in rows])
        mask=b.any(0);cover[stage]=mask
        qualified=mask&stable
        out.append(dict(task=t,stage=stage,slots=len(b),filled=int(b.any(1).sum()),
                   covered=int(mask.sum()),qualified=int(qualified.sum()),available=n,
                   best=int(rank[qualified].min())+1 if qualified.any()else -1))
    for k,v in zip(('confirmed','written','returned'),('written','returned','approved')):
        assert np.all(cover[k]|~cover[v])
    np.testing.assert_equal(np.flatnonzero(cover['approved']),sorted(candidates()[t]['options'][BOTH]))
    return out


def calculate():
    tic=monotonic()
    cfg=dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),minimum=ENOUGH,premium=PREMIUM,
        table=sha(flag(BRIDGE)),proposals=sha(PROPOSALS),arms=sha(ISSUED),
        steps=list(STAGES),ancestors=[sha(Path(m.__file__))for m in (value_crossoptions,value_crossdecode)])
    if not PROOF.exists():
        rows=[r for t in TASKS if t in eligible()for r in summarize(t)]
        publish(PROOF,dict(cfg=cfg,rows=rows,table=table(PROOF.with_suffix('.csv'),rows),
                 utc=utc(),seconds=monotonic()-tic))
    d=read(PROOF)
    assert d['cfg']==cfg and d['table']==sha(PROOF.with_suffix('.csv'))
    for stage in STAGES:
        a=[r for r in d['rows']if r['stage']==stage]
        print(stage,*(sum(r[k]for r in a)for k in ('slots','filled','covered','qualified')))


if __name__=='__main__':
    ArgumentParser().parse_args()
    calculate()
