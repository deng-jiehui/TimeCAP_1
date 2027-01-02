"""Counterfactual substitution on previously purchased requests, without requiring an extra search."""
from value_reuse import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,DEPOT,NEW,archive,Counter,memory,base,original,resolved,
    text,SUPPORT,DATA,LOW,BOTH,WIDE,SINGLE,AUTO,TARGET,QUERY,ORIGINAL,NO_FURTHER,ALL,
    offer,buy,fitted,service,report,material,CLOSE,TRAIN,eligible,prior,combine,indices,FORCED,UNFILTERED)
from value_wirelearn import (NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,PRIMARY,PRIOR,ALWAYS,REDACT,
      mark,freeze,result,pick,review_calibration,evaluate)
from value_wireaccess import (FULL,ONCE,FIX,DAY_AUTO,IDENT,SAFE,ABSENT,LAGGED,DELAY,DELTA,CONTROL)
from value_expanded import Options,follow
import value_reuse as reuse

from value_booked import experiment
import value_wiremenu as first_menu
import value_trials,value_countertest

SWAP='same_old_queries'
PEER='old_exact'
ONE='old_first'
AUTO_SWAP='swap_peer'
CHECKS=(SWAP,AUTO_SWAP)
LAB='rematch'


def history(t,s,z):
    assert s==CLOSE
    f=report.RUN/s/(t+'.json');p=f.with_suffix('.npz')
    assert read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as a:
        np.testing.assert_equal(a['ids'],z['ids'])
        k=list(a['arms']).index(BOTH)
        return a['arm_index'][k],a['order'][k],a['paid'][k]


def map_queries(t,m,old,expanded):
    rows=[r for r in resolved()if r['t']==t and r['arm']==BOTH]
    out=np.full_like(old,-1)
    for i in np.unique(old[old>=0]):
        x,y=m['forms'][i]
        current={(v['proposed'],v['proposed_next']if y>=0 else -1)
             for v in rows if v['first']==x and (y<0 or y==v['second'])}
        # Identical old receipts may have multiple phrasings. Do not cherry-pick a new phrase.
        if len(current)!=1:raise ValueError('cannot uniquely restore the purchased request')
        pair=next(iter(current))
        if (pair[0]<0)or (y>=0 and pair[1]<0):raise ValueError('cannot restore the original number of readings')
        out[old==i]=expanded['forms'].index(list(pair))
    return out


def mapped(exp,t,z,s,d,m,idx):
    previous,fields,bought=history(t,s,z)
    old=first_menu.menus()[t]
    np.testing.assert_equal(service.requests(previous,np.asarray(old['forms'])),fields)
    out=map_queries(t,old,previous,m)
    forms=np.asarray(m['forms'])
    fixed=service.requests(out,forms)
    np.testing.assert_equal(fixed[:,0],fields[:,0])
    np.testing.assert_equal(fixed>=0,bought)
    other,selected=service.alternatives(archive(t),idx,forms,d,m,out)
    return {SWAP:out,AUTO_SWAP:other[FIX]},selected[:,0]


def previous(exp,s):
    refs=exp.previous()
    if exp.TRIAL==LAB and s==CLOSE:refs=refs|{ONE:('reading',ONCE),PEER:('reading',FIX)}
    return refs


def extra(exp,s):
    return CHECKS if exp.TRIAL==LAB and s==CLOSE else ()


def primary(exp):
    direct=exp.primary()
    if exp.TRIAL==LAB:direct+=[','.join([SWAP,exp.PRECEDENT,ONE,PEER,AUTO_SWAP,BOTH])]
    return direct


def receipt(exp,t,s,z,d,m,idx):
    a=archive(t)
    if not m:
        q={k:np.full(len(idx),-1,int)for k in (*exp.FAMILY,*extra(exp,s))}
        return q,np.zeros((len(idx),3),bool),0
    old=combine(t);link=np.asarray(m['single'])
    first=[service.singles(d[k],link)for k in exp.PLANS]
    x,ok,count=service.read_orders(a,indices(t,old),idx,z,old,m,first)
    q={k:service.release(d[k],link,d,x,ok,z)for k in exp.PLANS}
    main=q[BOTH]
    alt,matched=service.alternatives(a,idx,np.asarray(m['forms']),d,m,main)
    q.update(alt)
    q[FULL]=d[BOTH];q[ONCE]=service.singles(main,link);q[SAFE]=q[DAY_AUTO]
    for k in (REDACT,ALWAYS,ABSENT,LAGGED,DELAY):q[k]=main
    match=np.zeros(len(idx),bool)
    if extra(exp,s):
        additions,match=mapped(exp,t,z,s,d,m,idx);q.update(additions)
    assert set(q)==set(exp.FAMILY)|set(extra(exp,s))
    return q,np.column_stack([matched,match]),count


def serve(exp,t,z,s,d):
    idx=indices(t,z);a=archive(t)
    np.testing.assert_equal(d['ids'],z['ids'])
    m=exp.menus().get(t)
    q,matched,first=receipt(exp,t,s,z,d,m,idx)
    if m:
        old=combine(t);past=indices(t,old)
        retention=reuse.ledger(exp,t)['fitted']
    else:
        old=past=None
        m=dict(forms=[[0,-1]],single=[0])
        retention=np.zeros((1,2));d=d|dict(primary=np.zeros((len(idx),1)))
    forms=np.asarray(m['forms'],int)
    stats=[];scores={};traces={};cost={}
    for version in report.VERSIONS:
        arms=[u for u in q if report.section(u)==version]
        ask=report.requirement([q[u]for u in arms],np.asarray(m['single'],int))
        res=service.read_orders(a,past,idx,z,old,m,ask,version)
        cost[version]=res[-1]
        for u in arms:
            fields=service.requests(q[u],forms)
            proof=service.load(a,idx,fields,REDACT if u==REDACT else version)
            scores[u],h=report.respond(z,q[u],u,proof,m,d,retention,res)
            h['new_source']=h['paid']&a['inserted'][fields]
            traces[u]=h
            row=report.count(t,u,h,matched)
            row.update(added=int(h['new_source'].sum()),delivered_new=int((h['new_source']&h['seen']).sum()))
            if u==AUTO_SWAP:row['matched']=int(matched[:,2].sum())
            stats.append(row)
    for k in (REDACT,ALWAYS,FIX,IDENT,SAFE,ABSENT,DELAY,LAGGED,DAY_AUTO):
        np.testing.assert_equal(traces[k]['paid'],traces[BOTH]['paid'])
    for k in (REDACT,ALWAYS,FIX,ABSENT):
        for label in ('seen','bill'):np.testing.assert_equal(traces[k][label],traces[BOTH][label])
    if SWAP in traces:
        for k in ('paid','seen','bill'):np.testing.assert_equal(traces[SWAP][k],traces[AUTO_SWAP][k])
    for k in ('p','pred'):
        np.testing.assert_equal(scores[REDACT][k],z[k])
        keep=~traces[BOTH]['prices'].any(1)
        for u in (ABSENT,LAGGED):
            np.testing.assert_allclose(scores[BOTH][k][:,keep],scores[u][k][:,keep],atol=1.e-10,rtol=1.e-10)
    return scores,stats,traces,matched,dict(first=first,merged=cost)


def setting(exp,s):
    old=previous(exp,s)if s==CLOSE else {}
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),trial=exp.TRIAL,stage=s,
         pricing=sha(exp.TRAINED),orders=sha(reuse.booking(exp,s)),additional=list(extra(exp,s)),
         arms=list(exp.FAMILY),questions=primary(exp),secondary=exp.further(),spec=sha(Path(exp.__file__)),
         references={k:[t,arm,sha(mark(t,s))]for k,(t,arm)in old.items()},
         parents=[sha(Path(m.__file__))for m in (reuse,service,report,value_countertest,value_trials)])


def suite(exp,t,s):
    z=prior(t,s);d=reuse.issued(exp,t,s);scores=report.older(t,z,s)
    if s==CLOSE:
        for k,(trial,arm)in previous(exp,s).items():
            target=result(trial,t,s)
            np.testing.assert_equal(target['ids'],z['ids'])
            assert k not in scores
            scores[k]=pick(target,arm)
    values,rows,traces,matched,billing=serve(exp,t,z,s,d)
    assert set(scores).isdisjoint(values)
    f=exp.RUN/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),matched=matched,
             **{k:np.stack([v[k]for v in traces.values()])for k in traces[BOTH]}))
        publish(f,dict(cfg=setting(exp,s),rows=rows,purchases=billing,file=sha(p)))
    v=read(f)
    assert v['cfg']==setting(exp,s)and v['file']==sha(p)and rows==v['rows']
    return scores|values


def run(exp,s):
    if s=='details':evaluate(exp.TRIAL,'secondary',exp.further());return
    tic=monotonic();reuse.reserve_all(exp,s);cfg=setting(exp,s)
    freeze(exp.TRIAL,s,cfg,lambda t,k:suite(exp,t,k),False)
    f=exp.RUN/s/'complete.json';rows=[];files={}
    for t in TASKS:
        path=f.parent/(t+'.json');m=read(path)
        assert m['cfg']==cfg and m['file']==sha(path.with_suffix('.npz'))
        files[t]=sha(path);rows+=m['rows']
    if not f.exists():
        publish(f,dict(cfg=cfg,files=files,trial=sha(mark(exp.TRIAL,s)),table=table(f.with_suffix('.csv'),rows),
                 seconds=monotonic()-tic,utc=utc()))
    v=read(f)
    assert v['cfg']==cfg and files==v['files']and sha(mark(exp.TRIAL,s))==v['trial']
    assert sha(f.with_suffix('.csv'))==v['table']
    if s==CLOSE:review_calibration(exp.TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('study')
    p.add_argument('stage',choices=(CLOSE,'review','details'))
    a=p.parse_args()
    run(experiment(a.study),a.stage)
