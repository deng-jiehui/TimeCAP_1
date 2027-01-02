"""Retrieve a single observed value. All alternatives retain both abstention rights and the original logits."""
from value_singleorders import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,
    PAPER,CLOCKS,ZONE,KEEP,fields,folder,eligible,prior,combine,TRAIN,CLOSE,EARLY,ORDER,PUBLIC,SPEC,digest,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,MIN,HOME,PREVIOUS,POLICIES,STANDARD,items,EXTEND,
    batches,subset_,pay,evaluate_actions,amounts,price,MAXIMUM,RIDGE,TOL,ENOUGH,accepted,
    combinations,normal,control,orientation,split_times,evidence,linked,VIEW,PLAN,AREA,SUMMARY,
    pairs,components,held,STOCK,IDEA,QUERIES,EFFORT,HIDE,HIDDEN,COLD,MIXED,FLIP,VOID,OLD,LABEL,
    BARE,FREE,AGENDA,answers,shortlist,PAIRWISE,TOP,EXTRA,BOARD,PRICES,LEDGER,PILOT,STABLE,WIDE,
    CHOICE,OBJECT,REVERSE,WORD,NEAR,PASSED,RANK,COVER,SKIP,FIRST,CROSS,POOL,profile,training,
    measures,predictions,PRIMARY,PRIOR,CLOUD,BENCH,AUTOREPORT,COMP,ALWAYS,REDACT,DELAY,
    starting,state,possible,strict,absent,mark,freeze,metadata,review_calibration,evaluate,reserve,
    probe,seen,result,pick,TRIAL,DIR,REQUIRED,EARLYRULE,BEST,CONSERVE,FIXED,ASK,ADJUST,ACTUAL,
    ACTUAL_PEER,EQUIVALENT,CONTROL,primary,mechanism,manifest,prebook,paid)
import value_singleorders,value_singlefield,value_countertest,value_trials

BOOK=AREA/'results'


def supply(t,s,lag):
    z=prior(t,s);n=len(z['ids'])
    if t not in eligible():
        a=np.empty((n,0),int)
        return dict(seen=a.astype(bool),ready=a.astype(bool),aligned=a.astype(bool),latest=a,known=a,bill=a,
                   x=np.zeros((*a.shape,z['p'].shape[-1])))
    old=combine(t);ix=z['ix']
    names,y=measures(t,lag)
    data=profile()[t]
    assert digest(names)==data['names']
    assert np.max(old['end'])<np.min(z['times'])
    info=predictions(old['p'].mean(0),old['y'],measures(t)[1][old['ix']],
           z['p'].mean(0),y[ix],data['ids'])
    ids,r=fields(t,lag)
    np.testing.assert_equal(r['times'][ix],z['times'])
    w=next(i for i,v in enumerate(ids)if v['kind']==PAPER)
    j=[v['idx'] if v['idx']<len(ids)else w for v in data['ids']]
    assert all(v['kind']==ids[i]['kind']for v,i in zip(data['ids'],j))
    at=r['at'][ix][:,j];bill=r['bill'][ix][:,j]
    assert np.all(at<z['times'][:,None])and (at[info['known']]>0).all()
    assert (bill[info['known']]>0).all()
    return dict(x=info['shift'],ready=info['hit'],seen=info['known'],known=info['known'].astype(int),
             latest=at,bill=bill,aligned=info['aligned'])


def suite(t,s):
    z=prior(t,s);q=paid(t,s)
    g={i:supply(t,s,i)for i in CLOCKS}
    paired=seen(q[EFFORT],g[0],'seen')&seen(q[BEST],g[0],'seen')
    forecasts=starting(t,s);traces={};stats=[]
    for k in CONTROL:
        r=q[k]if k in ASK else (q[BEST]if k==ACTUAL_PEER else q[EFFORT])
        h=g[HOUR if k==DELAY else 0]
        view=ALWAYS if k==EARLYRULE else REDACT if k==REDACT else k
        d,b,c=probe(z,r,h,q['a'],PAIRWISE,view,paired if k in (ACTUAL,ACTUAL_PEER)else None)
        # The shared receipt code prices two fields in its original application. Here there is exactly one.
        b['words']=b['paid']
        c['opposed']=seen(r,h,'ready')&~seen(r,h,'aligned')&c['seen']
        b['opposed']=int(c['opposed'].sum())
        assert b['got']<=b['paid']and b['opposed']<=b['no_signal']
        stats.append(dict(task=t,arm=k,**b))
        forecasts[k]=d;traces[k]=c
    for k in EQUIVALENT:
        for g_ in ('untaken','cost'):
            np.testing.assert_array_equal(traces[k][g_],traces[EFFORT][g_])
    for key in ('untaken','cost','seen'):
        np.testing.assert_array_equal(traces[ACTUAL][key],traces[ACTUAL_PEER][key])
    np.testing.assert_array_equal(forecasts[REDACT]['p'],z['p'])
    np.testing.assert_array_equal(forecasts[REDACT]['pred'],z['pred'])
    f=BOOK/s/(t+'.json');a=f.with_suffix('.npz')
    if not f.exists():
        write_file(a,dict(arms=list(traces),ids=z['ids'],
             **{m:np.stack([u[m]for u in traces.values()])for m in traces[EFFORT]}))
        publish(f,dict(spec=cfg(s),rows=stats,file=sha(a)))
    assert read(f)['rows']==stats and read(f)['file']==sha(a)
    return forecasts


def cfg(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=s,trial=TRIAL,
        plan=sha(manifest(s)),measurements=[sha(EXTRA/str(k)/'complete.json')for k in CLOCKS],
        parents=[sha(Path(m.__file__))for m in (value_singleorders,value_singlefield,
           value_countertest,value_trials)],main=primary(),mechanisms=mechanism())


def run(s):
    if s=='contrast':evaluate(TRIAL,'primary',primary());return
    if s=='details':evaluate(TRIAL,'secondary',mechanism());return
    tic=monotonic();prebook(s);p=cfg(s)
    freeze(TRIAL,s,p,suite,False)
    f=BOOK/s/'complete.json'
    files={};rows=[]
    for t in TASKS:
        r=f.parent/(t+'.json')
        h=read(r)
        assert h['spec']==p and h['file']==sha(r.with_suffix('.npz'))
        files[t]=sha(r);rows+=h['rows']
    if not f.exists():
        publish(f,dict(files=files,table=table(f.with_suffix('.csv'),rows),predictions=sha(mark(TRIAL,s)),
              seconds=monotonic()-tic,utc=utc()))
    u=read(f)
    assert u['predictions']==sha(mark(TRIAL,s))and u['files']==files and u['table']==sha(f.with_suffix('.csv'))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('job',choices=(CLOSE,'review','contrast','details'))
    run(p.parse_args().job)
