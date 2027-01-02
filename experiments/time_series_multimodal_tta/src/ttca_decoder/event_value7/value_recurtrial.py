"""Allow body nonmention in the reader, retaining identical subscription and masking controls."""
from value_recurask import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,SETUP,
    ArgumentParser,digest,lru_cache,Counter,defaultdict,ROOT,BANK,TRACES,EARLY,TRAIN,CLOSE,MODES,FRESH,
    tag,inbox,match,title,spans,ref,FIRST_ID,eligible,combine,prior,
    batches,subset_,possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,FAKE_WORD,FACTOR,LEVELS,TOP,PREMIUM,probe,seen,
    AUTO,QUERY,TARGET,FULL,WILD,DIRECTION,LEARNED,TYPES,estimate,all_receipts,read_all,value,weights,
    bids,reserve_force,unique_int,measurement,replay,qualify,updated,WILD_NONE,index_,optimize,cue,
    SPANS,EVERY,EVERYTHING,PLAIN,FIXED,SAME_CUE,POSITIVE,WRONG,FIRST,LEVEL_A,CONTROL,ADAPTED,
    STAT,SCHEME,PAID,SPEC,plan,learn,LESSONS,AUTHORED,ROOM,DIR,outputs,headings)
from value_issuelexicon import WORD_LIMIT
from value_data import OUT
from value_issueread import write_file
import value_recurask,value_issueread,value_issuemenu,value_issuemissing,value_issuelexicon
from value_recurmenu import MENU,STOCK,METHOD,SLOTS,INCLUSIVE,menus
import value_recurmenu
from value_recurread import PREPARED,training_data,ledger
import value_recurread,value_soloarchive,value_crossoptions,value_singletest,value_topicvalue
from value_recurcost import (TRIAL,FOLDER,DAY_AUTO,FIX,SIMPLE,FREE,FORCE,FORCE_ALL,LEARNED_DAY,
     CAP,CAP_AUTO,PLAIN_READ,NO_PAY,INDEPENDENT,ASSIGN,REPLAY,ARMS,primary,further,method,price,OMIT,
     assign,note,orders,paid,exact,fixed as booked,union)
import value_recurcost,value_trials,value_countertest,value_issuetrial
from value_issuetrial import query_cost

RUN=STOCK/'responses'
EVIDENCE=DIR/'return'


def previous(t,s):
    f=value_issuetrial.RUN/s/(t+'_text.json');p=value_issuetrial.return_file(t,s)
    if not f.exists():return None
    meta=read(f)
    assert meta['cfg']['program']==sha(value_issuemenu.MENU)and meta['cfg']['inbox']==sha(tag(s))
    assert sha(p)==meta['sha']
    with np.load(p,allow_pickle=False)as data:return dict(data)


def copy_mask(take,old,m):
    copied=np.zeros_like(take)
    if old is not None:
        assert old['taken'].shape==(len(take),m)
        copied[:,:m]=take[:,:m]&old['taken']
    return copied


def receive(t,s,m,take,old,k):
    copied=copy_mask(take,old,k)
    q=read_all(t,s,m,allow=take&~copied)
    if old is not None:
        np.testing.assert_equal(q['ix'],old['ix'])
        rows,cols=np.where(copied)
        for name in q:
            if name!='ix':q[name][rows,cols]=old[name][rows,cols]
    np.testing.assert_equal(q['taken'],take)
    assert np.all(np.isnan(q['signal'][~take]))and np.all(q['receipt'][~take]==-1)
    return q,int(copied.sum())


def return_file(t,s):return EVIDENCE/s/(t+'.npz')


def orders_read(t,s,d):
    f=RUN/s/(t+'_text.json');p=return_file(t,s)
    m=menus()[t]['form'];take=union(d,len(m))
    cfg=dict(code=sha(Path(__file__)),program=sha(MENU),order=sha(note(s)),
             inbox=sha(tag(s)),access=digest(take.astype(int).tolist()),reader=sha(Path(value_issueread.__file__)))
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        q,ncopy=receive(t,s,m,take,previous(t,s),menus()[t]['offset'])
        p.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        write_file(p,q)
        publish(f,dict(cfg=cfg,sha=sha(p),reused=ncopy,n=int(take.sum()),distinct=len(np.unique(q['receipt'][q['receipt']>=0]))))
    v=read(f);assert v['cfg']==cfg and v['sha']==sha(p)
    with np.load(p,allow_pickle=False)as x:g=dict(x)
    np.testing.assert_equal(g['taken'],take)
    return g


def news(t,z,d,s):
    if t not in eligible():
        n=np.empty((len(z['ix']),0),int);m=n.astype(bool)
        u=dict(x=np.empty((*n.shape,z['p'].shape[-1])),seen=m,bill=n,known=n,latest=n,ready=m,
            receipt=n,count=n,a=np.empty((0,2)))
        return {k:u for k in TYPES},[]
    program=menus()[t]['form']
    r=orders_read(t,s,d)
    np.testing.assert_equal(z['ix'],r['ix'])
    a=combine(t)
    train=training_data(t)
    assert a['end'].max()<z['times'].min()
    visible=r['receipt']>=0
    inputs=dict(seen=visible,bill=r['volume'],known=visible.astype(int),receipt=r['receipt'],
            count=r['count'],latest=np.where(visible,np.maximum(r['when'],a['end'].max()),0))
    assert (inputs['latest']<z['times'][:,None]).all()
    updates={}
    for method_ in TYPES:
        x=np.zeros((*visible.shape,z['p'].shape[-1]))
        valid=np.zeros_like(visible)
        use=visible.any(0)
        if use.any():
            sub=[op for op,j in zip(program,use)if j]
            x[:,use],valid[:,use]=estimate(a,z,train['signal'][:,use],measurement(r)[:,use],sub,method_)
        assert np.all(~valid|visible)and not np.any(x[~valid])
        updates[method_]=inputs|dict(x=x,ready=valid,a=ledger(t,method_)['scale'])
    return updates,program


def serve(t,z,d,g,arm,program):
    method_=method(arm)
    q=d[method_];mode=arm if arm in (REDACT,ALWAYS)else ALWAYS if arm==NO_PAY else BOTH
    clip=None
    if arm in (CAP,CAP_AUTO):
        clip=seen(d[BOTH],g,'seen')&seen(d[DAY_AUTO],g,'seen')
    if arm==OMIT:clip=seen(q,g,'count')>0
    v,c,h=probe(z,q,g,g['a'],TOP,mode,limit=clip)
    strict(z,v)
    doc=np.where(q>=0,seen(q,g,'receipt'),-1)
    counts=seen(q,g,'count')
    opened=(doc>=0)
    h.update(receipt=doc,mentions=counts,keywords=query_cost(program,q),same_cost_available=d['matched'])
    assert np.all(opened==(h['hits']>0))and not np.any(h['modified']&~opened)
    if arm==OMIT:assert not np.any(h['modified']&(counts==0))
    assert np.all(h['latest']<z['times'])
    c.update(task=t,arm=arm,words=int(h['keywords'].sum()),support=int(np.sum(counts>0)),
            usable=int(np.sum((counts>0)&h['seen'])),unmentioned=int(np.sum(h['modified']&(counts==0))),minutes=int((doc>=FIRST_ID).sum()),
            distinct=len(np.unique(doc[opened])),substitution=int(d['matched'].sum())if arm==FIX else 0,
            raw_shown=0 if mode==REDACT else int(h['seen'].sum()))
    return v,c,h


def setting(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),method=TRIAL,stage=s,
            menu=sha(MENU),archive=sha(tag(s)),requests=sha(note(s)),hypotheses=primary(),
            secondary=further(),arms=list(ARMS),previous=sha(PREPARED),modules=[sha(Path(m.__file__))for m in
            (value_recurcost,value_recurread,value_issuetrial,value_issueread,value_countertest,value_trials)])


def suite(t,s):
    z=prior(t,s);d=booked(t,s);scores=starting(t,s)
    assert set(scores).isdisjoint(ARMS)
    g,program=news(t,z,d,s);rows=[];traces={}
    for k in ARMS:
        kind=LEARNED if k in (SIMPLE,FREE,LEARNED_DAY,PLAIN_READ)else DIRECTION
        v,c,h=serve(t,z,d,g[kind],k,program)
        scores[k]=v;rows.append(c);traces[k]=h
    for name in ('pred','p'):np.testing.assert_equal(scores[REDACT][name],z[name])
    for k in (FIX,REDACT,ALWAYS,PLAIN_READ,WRONG,FIRST,OMIT):
        for label in ('cost','hits','untaken'):
            np.testing.assert_equal(traces[k][label],traces[BOTH][label])
    for k in (FIXED,POSITIVE,WRONG,FIRST,LEVEL_A):
        mask=d[k]>=0
        np.testing.assert_equal(traces[k]['receipt'][mask],traces[BOTH]['receipt'][mask])
    np.testing.assert_equal(traces[CAP]['seen'],traces[CAP_AUTO]['seen'])
    for k in (CAP,CAP_AUTO,DAY_AUTO,LEARNED_DAY):
        np.testing.assert_equal(traces[k]['untaken'],traces[BOTH]['untaken'])
    f=RUN/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),
             **{k:np.stack([v[k]for v in traces.values()])for k in traces[BOTH]}))
        publish(f,dict(cfg=setting(s),rows=rows,raw=sha(return_file(t,s))if t in eligible()else '',file=sha(p)))
    v=read(f)
    assert v['cfg']==setting(s)and v['file']==sha(p)and rows==v['rows']
    return scores


def run(s):
    if s=='details':evaluate(TRIAL,'secondary',further());return
    tic=monotonic();orders(s);cfg=setting(s)
    freeze(TRIAL,s,cfg,suite,False)
    f=RUN/s/'complete.json';rows=[];files={}
    for t in TASKS:
        path=f.parent/(t+'.json');m=read(path)
        assert m['cfg']==cfg and m['file']==sha(path.with_suffix('.npz'))
        if t in eligible():assert m['raw']==sha(return_file(t,s))
        files[t]=sha(path);rows+=m['rows']
    if not f.exists():
        publish(f,dict(cfg=cfg,files=files,trial=sha(mark(TRIAL,s)),table=table(f.with_suffix('.csv'),rows),
                 seconds=monotonic()-tic,utc=utc()))
    v=read(f)
    assert v['cfg']==cfg and files==v['files']and sha(mark(TRIAL,s))==v['trial']
    assert sha(f.with_suffix('.csv'))==v['table']
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review','details'))
    run(p.parse_args().stage)
