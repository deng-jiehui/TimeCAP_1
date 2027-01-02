"""Score one delivered report, with retrieval and acceptance decisions kept separate."""
from value_soloorders import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,ArgumentParser,
    DESK,BASE,EXPANDED,PANELS,TRAINING,map_,lookup,learned,prepare_,booked,notice,STUDY,main,secondary,
    DAY,EVENT,ONLY,DATE,AGENT,BENCH,AUTO_DAY,AUTO_EVENT,AUTO_ISSUER,ORIG,STAY,CLOCK,ALL,
    DRAFT_,FIXED,EARLY_ONLY,NO_REF,PRUNED,ACTIONS,PROBES,ARMS,EXACT,FOCUS,
    SHUFFLED,FLIPPED,BOTH,NO_TOPIC,NO_WORD,NEITHER,TRIAL,CLOSE,PRIMARY,PRIOR,REDACT,ALWAYS,
    starting,strict,mark,freeze,review_calibration,evaluate,result,pick,write_file,
    combine,prior,eligible,infer,probe,seen,TOP)
import value_soloarchive,value_soloorders,value_trials,value_gaugetrial,value_countertest

RUN=DESK/'outcomes'


def cfg(s):
    return dict(code=sha(Path(__file__)),trial=STUDY,stage=s,seed=SEED,seeds=list(SEEDS),
         orders=sha(notice(s)),panels=list(PANELS),fit=sha(TRAINING),arms=list(ARMS),
         tests=main(),more=secondary(),modules=[sha(Path(m.__file__))for m in
             (value_soloarchive,value_soloorders,value_gaugetrial,value_countertest,value_trials)])


def layout(q):
    used=np.unique(np.concatenate([q[k][q[k]>=0]for k in ACTIONS]))
    out={}
    for k in ACTIONS:
        v=q[k]
        x=np.where(v>=0,np.searchsorted(used,v),-1)
        np.testing.assert_equal(used[x[x>=0]],v[v>=0])
        out[k]=x
    return used,out


def supply(t,z,used):
    if not len(used):
        n=len(z['ids']);k=z['p'].shape[-1]
        a=np.zeros((n,0),int);f=a.astype(bool)
        g=dict(x=np.zeros((n,0,k)),seen=f,ready=f,a=np.zeros((0,2)),exact=f,
             who=a,bill=a,latest=a,known=a)
        return dict.fromkeys(PANELS,g)
    assert t in eligible()
    menu=[map_(t)[0][i]for i in used];b=combine(t)
    assert b['end'].max()<z['times'].min()
    d=learned(t)
    pairs={}
    for v in PANELS:
        past=lookup(t,menu,b['ix'],v);now=lookup(t,menu,z['ix'],v)
        hit=now['ready'];a=d[v+'_scale'][used]
        if v==EXPANDED and all(np.array_equal(old[k],now[k],equal_nan=True)for k in now)and np.array_equal(
                then,past['x'],equal_nan=True)and np.array_equal(a,pairs[BASE]['a']):
            pairs[v]=pairs[BASE];continue
        x,ready=infer(b['p'].mean(0),b['y'],past['x'],z['p'].mean(0),now['x'])
        assert np.all(~ready|hit)and not np.any(x[~hit])
        pairs[v]=dict(x=x,seen=hit,ready=ready,a=a,exact=now['exact'],who=now['who'],
              bill=now['bill'],latest=now['latest'],known=hit.astype(int))
        old=now;then=past['x']
    return pairs


def inspect_(z,g,q,full,mode):
    exact=seen(q,g,'exact')
    option=mode if mode in (ALWAYS,REDACT)else BOTH
    u,c,d=probe(z,q,g,g['a'],TOP,option,exact if mode==EXACT else None)
    u['request']=np.broadcast_to(full,u['pred'].shape).copy()
    np.testing.assert_equal(q>=0,full>=0)
    strict(z,u)
    d['q']=full
    d['who']=np.where(q>=0,seen(q,g,'who'),-1)
    success=d['hits']>0
    np.testing.assert_equal(success,d['who']>=0)
    assert not np.any(exact&~success)and (d['latest']<z['times']).all()
    c.update(words=0,exact=int(exact.sum()),substituted=int((success&~exact).sum()),
             reader=int(d['seen'].sum())if mode!=REDACT else 0)
    d.update(exact=exact,exposed=success)
    return u,c,d


def suite(t,s):
    z=prior(t,s);original=booked(t,s);ids,local=layout(original)
    panels=supply(t,z,ids)
    scores=starting(t,s);rows=[];traces={};cache={}
    assert set(scores).isdisjoint(ARMS)
    for name in ARMS:
        order=name if name in ACTIONS else DATE
        q=local[order]
        g=panels[BASE if name.startswith(ORIG)else EXPANDED]
        mode=name if name in PROBES else BOTH
        key=id(g),mode,q.tobytes()
        if key not in cache:cache[key]=inspect_(z,g,q,original[order],mode)
        u,c,d=cache[key]
        scores[name]=u;rows.append(dict(task=t,arm=name,**c));traces[name]=d
    for ref,others in ((DATE,(DAY,EVENT,ONLY,CLOCK,*PROBES)),(AGENT,(AUTO_DAY,AUTO_EVENT,AUTO_ISSUER))):
        for name in others:
            for attr in ('cost','untaken','hits'):
                np.testing.assert_equal(traces[name][attr],traces[ref][attr])
    for attr in ('p','pred'):np.testing.assert_equal(scores[REDACT][attr],z[attr])
    focal=pick(result(TRIAL,t,s),FOCUS)
    np.testing.assert_allclose(scores[ORIG+DATE]['p'],focal['p'],rtol=0,atol=1e-12)
    np.testing.assert_equal(scores[ORIG+DATE]['pred'],focal['pred'])
    f=RUN/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),evaluated=ids,
               **{k:np.stack([v[k]for v in traces.values()])for k in traces[AGENT]}))
        publish(f,dict(spec=cfg(s),rows=rows,trace=sha(p)))
    m=read(f);assert m['rows']==rows and m['spec']==cfg(s)and m['trace']==sha(p)
    return scores


def run(s):
    if s=='details':
        evaluate(STUDY,'secondary',secondary());return
    tick=monotonic()
    prepare_(s);spec=cfg(s)
    freeze(STUDY,s,spec,suite,False)
    end=RUN/s/'complete.json';log=[];files={}
    for t in TASKS:
        f=end.parent/(t+'.json');m=read(f)
        assert m['spec']==spec and m['trace']==sha(f.with_suffix('.npz'))
        log+=m['rows'];files[t]=sha(f)
    if not end.exists():
        publish(end,dict(files=files,spec=spec,table=table(end.with_suffix('.csv'),log),
                 trial=sha(mark(STUDY,s)),seconds=monotonic()-tick,utc=utc()))
    b=read(end)
    assert b['files']==files and b['spec']==spec and b['trial']==sha(mark(STUDY,s))
    assert b['table']==sha(end.with_suffix('.csv'))
    if s==CLOSE:review_calibration(STUDY)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review','details'))
    run(p.parse_args().stage)
