"""Apply fixed requests with one common reader and log failures, abstentions and matched delivery counts."""
from value_caseorders import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address,
    combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,possible,pay,amounts,price,accepted,MAXIMUM,
    RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,LATE,starting,strict,mark,freeze,metadata,
    review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,storage,vi,META,
    signature,permutations,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,ROUND,RANGE,MOTIVE,plan,jobs_path,
    done_path,clean,intro,compose,prepare,report,OUTPUT,INDEX,AUTO,ECHO,embed,resolve,links,UNIT,K,
    SMART,MEASURED,CURRENT,LATEST,WRONG,KEYS,identify,key,machine,metadata_,specification,handle,response,
    flatten,store,PROFILES,JOIN,EARLIER,RATE,COMMON,pack,trial_readings,
    external,candidates,earlier,archive,records,BOX,GOAL,SET,ROUTED,SUBJECT,NO_TOPIC,NO_WORD,
    NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,selected,saved,proposals,PLAIN,SLOT,LOCKED,MATCH,MATURE,POOL,
    FORCED,COSTS,PROTOCOL,FIT,SPECIFIC,NEWEST,HINT,lists,programs,ledger,earned,performance,TRIAL,DIR,EARLY_REWARD,AUTOMATIC,DAY_ONLY,
    FREE,FACT_ONLY,DEMAND,INSPECT,REFERENCE,OUTPUT_COST,PEER,VERSIONS,COPIES,LABELS,main,additional,
    meta,register,commands)
import value_caseweather
import value_casebooks,value_casequestions,value_incrementask,value_singletest
from value_actionloss import infer,UNIT
import value_caseindex,scipy.stats
from value_replyorder import evaluate_actions,price
from value_purchases import weights,value
import value_casehistory,value_actionloss,value_replyorder
import value_casereturn
import value_caserevise
import value_casegrade
from value_countertest import TOP,probe,seen
import value_caseorders,value_countertest,value_trials

BOOK=DESK/'tests'


def supply(t,s,delay):
    z=prior(t,s);n=len(z['ids']);k=z['p'].shape[-1]
    if t not in eligible():
        empty=np.zeros((n,0),int)
        g=dict(x=np.zeros((n,0,k)),seen=empty.astype(bool),ready=empty.astype(bool),
            latest=empty,bill=empty,known=empty,current_record=empty.astype(bool),a=np.zeros((0,2)))
        return {version:g for version in KEYS}
    before=combine(t);menu=programs(t)
    assert np.max(before['end'])<np.min(z['times'])
    current=pack(t,menu,z['ix'],delay);past=pack(t,menu,before['ix'])
    seen_=current['exposure']==K
    clock=np.maximum(current['clock'],current['through'])
    assert np.all(clock<z['times'][:,None])
    result_={}
    for key_ in (KEYS if not delay else (MEASURED,)):
        x,ready=infer(before['p'].mean(0),before['y'],past[key_],z['p'].mean(0),current[key_])
        assert np.all(~ready|seen_) and not np.any(x[~seen_])
        result_[key_]=dict(x=x,ready=ready,seen=seen_,latest=clock,
             current_record=current['requested'],bill=current['charge'],known=current['exposure'],
             a=earned(t)[key_+'_scales'])
    return result_


def cfg(s):
    return dict(code=sha(Path(__file__)),trial=TRIAL,seed=SEED,seeds=list(SEEDS),stage=s,
          reserved=sha(meta(s)),results=[sha(BOX/('inventory_'+str(h)+'.json'))for h in DELAY],
          reference=sha(FIT),primary=main(),secondary=additional(),interventions=list(LABELS),
          parents=[sha(Path(p.__file__))for p in (value_caseorders,value_countertest,value_trials,value_casegrade)])


def audit(z,x,g,stage,pair):
    option=stage if stage in (ALWAYS,REDACT)else SUBJECT
    u,counts,d=probe(z,x,g,g['a'],TOP,option,pair)
    purchase=x>=0
    received=seen(x,g,'current_record')
    assert np.all(~received|purchase)
    gap=purchase&~received
    no_history=d['failed']&received
    assert np.all(gap|no_history|~d['failed'])
    counts.update(missing=int(gap.sum()),incomplete=int(no_history.sum()),
        received=int(received.sum()),available_history=int(d['hits'].sum()),
        exposed_history=int(d['seen'].sum()*K)if option!=REDACT and stage!=CURRENT else 0)
    counts['words']=RANGE*counts['received']
    assert counts['exposed_history']<=counts['available_history']
    assert counts['failed']==counts['missing']+counts['incomplete']
    assert counts['received']==counts['paid']-counts['missing']
    d.update(no_record=gap,short_history=no_history)
    return u,counts,d


def suite(t,s):
    z=prior(t,s);query=commands(t,s)
    current=supply(t,s,0);lagged=supply(t,s,H)
    live=current[MEASURED]
    pair=seen(query[SUBJECT],live,'seen')&seen(query[MATCH],live,'seen')
    # Missing, skipped and mismatched dates remain in all score denominators.
    scores=starting(t,s);records=[];traces={};cache={}
    for k in LABELS:
        x=query[k]if k in VERSIONS else (query[MATCH]if k==PEER else query[SUBJECT])
        version=k if k in KEYS else MEASURED
        g=(lagged if k==LATE else current)[version]
        common=pair if k in (OUTPUT_COST,PEER)else None
        key_=(k if k in COPIES else SUBJECT,x.tobytes(),common is not None)
        if key_ not in cache:cache[key_]=audit(z,x,g,k,common)
        u,counts,d=cache[key_]
        records.append(dict(task=t,arm=k,**counts));scores[k]=u;traces[k]=d
    for a in (OUTPUT_COST,PEER):
        np.testing.assert_equal(traces[a]['seen'],pair)
        np.testing.assert_equal(traces[a]['cost'],traces[SUBJECT]['cost'])
    for a in (*COPIES,MATCH,REFERENCE):
        np.testing.assert_equal(traces[a]['untaken'],traces[SUBJECT]['untaken'])
    for k in ('p','pred'):np.testing.assert_equal(scores[REDACT][k],z[k])
    f=BOOK/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),
                   **{k:np.stack([v[k]for v in traces.values()])for k in traces[SUBJECT]}))
        publish(f,dict(spec=cfg(s),rows=records,trace=sha(p)))
    m=read(f);assert m['rows']==records and m['spec']==cfg(s)and m['trace']==sha(p)
    return scores


def run(s):
    if s=='details':
        evaluate(TRIAL,'secondary',additional());return
    tick=monotonic()
    register(s);spec=cfg(s)
    freeze(TRIAL,s,spec,suite,False)
    end=BOOK/s/'complete.json';log=[];files={}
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
