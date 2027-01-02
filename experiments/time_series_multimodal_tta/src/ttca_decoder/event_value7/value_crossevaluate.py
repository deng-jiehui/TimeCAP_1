"""One live report maximum, with exact clocks, recovery paths and retrieval-bill checks."""
from value_crossoptions import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,PANEL,scope,calendar,TRAINED,MISPAIRED,AVERAGE,
    AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,estimates,inputs,regions,SPEC,combine,prior,
    TRAIN,EARLY,CLOSE,batches,subset_,possible,pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,control,normal,shift,fit_step,
    SUMMARY,run,credit,witnesses)
from value_soloarchive import (weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,
    evaluate_actions,infer,unique_int)
import value_crosscredit,value_crossforecast,value_actionloss,value_assimilate,value_casereturn
import value_topicvalue,value_replyorder,value_purchases
from value_crossreader import (BRIDGE,DIRECT,FALSE,REVERSE,FALLBACK,PLANS,TICKET,STORE,TERMS,SIZE,
     indices,claims,slide,foundation,update,test_pair,matrix,forecast,spec as rules)
import value_crossreader
from value_crossledger import (ledger,flag,complete,PRESERVE)
from value_crosssearch import (LIVE,OUTCOMES,EXTRA,TITLE,TERMS,chosen,STATS,PAID,FINAL,executed,
      LEVELS,SCHEME,plan,OBSERVED,interpreted)
from value_crossdecode import ISSUED,decoded as orders
import value_crossdecode
import value_crossledger,value_crosssearch,value_crossproposal,value_crossconfirm,value_crossbind
from value_crossoptions import (TRIAL,SHELF,PROPOSALS,AUTO,TARGET,QUERY,FULL,SIMPLE,GROUP,DAY,EVENT,SOURCE,
    BUDGET,CLASS,DIRECT_DAY,SINGLE,ONLY,DO,OPEN,FAVORITE,QUOTE,PRIOR_MAP,APPROVED,SEARCH_ONLY,LETTERS,
    LITERAL,DIRECT_READ,ALL_DIRECT,ACTED,SLOTS,OWN,MATCH,BUY,SCANS,ARMS,primary,further,
    candidates,notice,freeze_orders,booked)
import value_crossoptions,value_trials,value_countertest

RUN=WORK/'responses'


def cfg(s):
    return dict(code=sha(Path(__file__)),trial=TRIAL,stage=s,seed=SEED,seeds=list(SEEDS),
        orders=sha(notice(s)),library=sha(PROPOSALS),arms=list(ARMS),main=primary(),other=further(),
        parents=[sha(Path(m.__file__))for m in (value_crossoptions,value_crossledger,value_crossreader,
                          value_countertest,value_trials)])


def policy(name):
    order=name if name in BUY else DO if name==ACTED else BOTH
    reader=(DIRECT if name in (SIMPLE,ALL_DIRECT,DIRECT_DAY,DIRECT_READ)else
            name if name in (FALSE,REVERSE,FALLBACK)else BRIDGE)
    gate=REDACT if name==REDACT else ALWAYS if name in (ALWAYS,ACTED)else BOTH
    return order,reader,gate


def instructions(q):
    by={k:[]for k in PLANS}
    for name in ARMS:
        order,reader,_=policy(name);a=q[order]
        by[reader].append(a[a>=0])
    return {key:np.unique(np.concatenate(v))for key,v in by.items()}


def supply(t,z,used,reader):
    n=len(z['ids']);k=z['p'].shape[-1]
    if not len(used):
        i=np.zeros((n,0),int);a=i.astype(bool)
        return dict(x=np.zeros((n,0,k)),a=np.zeros((0,2)),seen=a,ready=a,bill=i,latest=i,known=i,
            valid=a,regress=i.astype(float),src=i,who=i,kind=i,topic=i,match=a)
    assert t in eligible()
    rows=indices(t)[used]
    g=forecast(t,rows,z,reader)
    calibration=ledger(t,DIRECT if reader==DIRECT else BRIDGE)
    f=archive(t);i,j,e=rows.T
    spread=lambda x:np.broadcast_to(x,(n,len(rows)))
    g.update(a=calibration['scale'][used],src=spread(i),who=spread(j),topic=spread(e),
             kind=spread((f['kind'][i]==LIVE).astype(int)),match=spread(f['on'][i]==j))
    return g


def serve(z,query,used,g,mode):
    q=np.where(query>=0,np.searchsorted(used,query),-1)
    np.testing.assert_equal(used[q[q>=0]],query[query>=0])
    u,c,d=probe(z,q,g,g['a'],TOP,mode)
    u['request']=np.broadcast_to(query,u['pred'].shape).copy()
    strict(z,u);d['q']=query
    for key in ('src','who','topic','kind'):d[key]=np.where(q>=0,seen(q,g,key),-1)
    present=d['hits']>0
    for key in ('match','valid','ready','regress'):d[key]=seen(q,g,key)
    np.testing.assert_equal(present,d['seen'])
    assert np.all(d['latest']<z['times'])and np.all(present|~d['valid'])
    assert not np.any(d['ready']&~d['valid'])
    c.update(words=0,observation=int((present&(d['kind']==1)).sum()),
             same=int((present&d['match']).sum()),distinct=int((present&~d['match']).sum()),
             eligible=int(d['valid'].sum()),correctable=int(d['ready'].sum()),
             shown=int(present.sum())if mode!=REDACT else 0)
    return u,c,d


def suite(t,s):
    z=prior(t,s);q=booked(t,s);scores=starting(t,s)
    assert set(scores).isdisjoint(ARMS)
    keys=instructions(q)
    services={k:supply(t,z,used,k)for k,used in keys.items()}
    cache={};traces={};rows=[]
    for name in ARMS:
        question,reader,mode=policy(name)
        ask=q[question];key=(reader,mode,ask.tobytes())
        if key not in cache:cache[key]=serve(z,ask,keys[reader],services[reader],mode)
        u,c,d=cache[key]
        scores[name]=u;traces[name]=d;rows.append(dict(task=t,arm=name,**c))
    for name in (REDACT,FALLBACK):
        for field in ('p','pred'):np.testing.assert_equal(scores[name][field],z[field])
    for name in (BUDGET,CLASS,EVENT,SOURCE,DIRECT_DAY,REDACT,FALSE,REVERSE,FALLBACK,ALWAYS,DIRECT_READ):
        for attr in ('cost','hits','untaken'):
            np.testing.assert_equal(traces[name][attr],traces[BOTH][attr])
    for name,cols in ((CLASS,('kind',)),(EVENT,('who','topic')),(SOURCE,('src',))):
        for key in cols:np.testing.assert_equal(traces[name][key],traces[BOTH][key])
    f=RUN/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),**{'tested_'+k:v for k,v in keys.items()},
               **{k:np.stack([v[k]for v in traces.values()])for k in traces[BOTH]}))
        publish(f,dict(spec=cfg(s),rows=rows,trace=sha(p)))
    m=read(f);assert m['rows']==rows and m['spec']==cfg(s)and m['trace']==sha(p)
    return scores


def run(s):
    if s=='details':
        evaluate(TRIAL,'secondary',further());return
    tick=monotonic()
    freeze_orders(s);spec=cfg(s)
    freeze(TRIAL,s,spec,suite,False)
    end=RUN/s/'complete.json';log=[];files={}
    for t in TASKS:
        f=end.parent/(t+'.json');m=read(f)
        assert m['spec']==spec and m['trace']==sha(f.with_suffix('.npz'))
        log+=m['rows'];files[t]=sha(f)
    if not end.exists():
        publish(end,dict(files=files,spec=spec,table=table(end.with_suffix('.csv'),log),
                 trial=sha(mark(TRIAL,s)),seconds=monotonic()-tick,utc=utc()))
    b=read(end)
    assert b['files']==files and b['spec']==spec and b['trial']==sha(mark(TRIAL,s))
    assert b['table']==sha(end.with_suffix('.csv'))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review','details'))
    run(p.parse_args().stage)
