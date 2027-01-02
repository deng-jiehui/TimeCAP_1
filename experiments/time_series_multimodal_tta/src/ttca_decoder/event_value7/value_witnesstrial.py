"""Apply prior search plans exactly once, retaining all failed, withheld and rejected deliveries."""
from value_witnessorders import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,price,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,
    ROOT,VAULT,BEFORE,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,EVENT_MIN,CLOSE_BY,DECLARED,aligned,note,model)
import value_witnessmodel,value_casebooks,value_casehistory,value_pairedask
from value_caseindex import query,statements,order
from value_casequestions import TOKEN
from itertools import combinations,permutations
import value_caseindex,value_casequestions,value_countertopic,value_incrementask
from value_witnessask import (DRAFT,IDEAS,WORDS,FIRST_MAP,MAX_SOURCES,SUBJECT,SOURCE,MATCH,TASK,SEARCH,
     ACTUAL,pair,context,terms,corpus,encode,index,first)
from value_actionloss import infer
from value_casereturn import trial_readings
from value_replyorder import evaluate_actions,price as ask_price
from value_purchases import weights,value
import value_witnessask,value_actionloss,value_casereturn,value_replyorder,value_purchases
from value_witnessread import (SINGLE,RIVAL,SOLO,CLOCKS,CONTROLS,KEYS,TRAIL,PROFILES,program,canonical,
    read_order,collect,auxiliary,records)
import value_witnessread
from value_caserevise import (NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,SUBJECT as BOTH)
import value_caserevise
from value_witnessrevise import (REVISED,FEEDBACK,RECORDS,ROUTED,after,saved,updated)
import value_witnessrevise
from value_witnessledger import (RANK,FIXED,CLEVER,REFER,BARE,OLD,EQUAL,UNLEARN,BASEWORD,ORIGINAL,
    COMPARE,POOL,STAGE,PROTOCOL,FIT,forms,automatics,lists,programs,ledger,earned,performance)
from value_caseorders import reserve_force
import value_witnessledger,value_caseorders
from value_witnessorders import (TRIAL,DIR,OPEN,ALLOWED,CHEAP,AUTO_RAW,IGNORE,MATCHED,OPTIONAL,
    BY_SOURCE,BY_EVENT,FIXED_DAY,EQUAL_AGENT,EQUAL_AUTO,LAGGED,MORE,VERSIONS,COPIES,LABELS,
    main,additional,meta,register,commands)
from value_countertest import TOP,probe,seen
import value_witnessorders,value_trials,value_countertest

RUN=ROOT/'predictions'


def supply(t,s):
    z=prior(t,s);n=len(z['ids']);k=z['p'].shape[-1]
    if t not in eligible():
        empty=np.zeros((n,0),int)
        g=dict(x=np.zeros((n,0,k)),seen=empty.astype(bool),ready=empty.astype(bool),
            latest=empty,bill=empty,known=empty,records=empty,a=np.zeros((0,2)))
        return {name:g for name in (*KEYS,LAGGED)}
    before=combine(t);menu=programs(t)
    assert np.max(before['end'])<np.min(z['times'])
    past=collect(t,menu,before['ix'])
    fresh=collect(t,menu,z['ix'])
    late=collect(t,menu,z['ix'],H,views=(TRAINED,))
    response={}
    for name in (*KEYS,LAGGED):
        d=late if name==LAGGED else fresh
        key=TRAINED if name==LAGGED else name
        x,ready=infer(before['p'].mean(0),before['y'],past[key],z['p'].mean(0),d[key])
        available=np.isfinite(d[key])
        assert np.all(~ready|available)and not np.any(x[~available])
        response[name]=dict(x=x,ready=ready,seen=available,latest=d['latest'],bill=d['charge'],
                   known=d['count'],records=d['records'],a=earned(t)[key+'_scales'])
    return response


def cfg(s):
    return dict(code=sha(Path(__file__)),trial=TRIAL,seed=SEED,seeds=list(SEEDS),stage=s,
          reserved=sha(meta(s)),results={c+str(h):sha(note(c,h))for h in DELAY for c in PANEL},
          reference=sha(FIT),primary=main(),secondary=additional(),interventions=list(LABELS),
          parents=[sha(Path(p.__file__))for p in (value_witnessorders,value_countertest,value_trials,value_witnessledger)])


def audit(z,x,g,stage,limit):
    mode=stage if stage in (ALWAYS,REDACT)else BOTH
    u,counts,d=probe(z,x,g,g['a'],TOP,mode,limit)
    purchase=x>=0;num=seen(x,g,'records')
    received=num>0;gap=purchase&~received
    lack=d['failed']&received
    assert np.all(~received|purchase)
    assert np.all(d['latest']<z['times'])
    assert counts['failed']==int(gap.sum()+lack.sum())
    # Differing numbers of reports may be acquired. Equal-delivery arms censor both if any count differs.
    counts.update(missing=int(gap.sum()),incomplete=int(lack.sum()),received=int(received.sum()),
            reports=int(num.sum()),readings=int(d['hits'].sum()),
            usable=int(d['hits'][d['seen']].sum())if stage!=REDACT else 0,
            visible_cost=int(d['cost'][d['seen']].sum())if stage!=REDACT else 0)
    counts['words']=0
    d.update(no_record=gap,incomplete=lack,documents=num)
    return u,counts,d


def balanced(q,r,g):
    mask=seen(q,g,'seen')&seen(r,g,'seen')
    for k in ('bill','known','records'):
        mask&=seen(q,g,k)==seen(r,g,k)
    return mask


def suite(t,s):
    z=prior(t,s);query=commands(t,s);records_=supply(t,s)
    pair_=balanced(query[BOTH],query[MATCHED],records_[TRAINED])
    scores=starting(t,s);rows=[];traces={};cache={}
    assert set(scores).isdisjoint(LABELS)
    for k in LABELS:
        x=query[k]if k in VERSIONS else (query[MATCHED]if k==EQUAL_AUTO else query[BOTH])
        g=records_[k if k in records_ else TRAINED]
        common=pair_ if k in (EQUAL_AGENT,EQUAL_AUTO)else None
        key_=(k if k in COPIES else BOTH,x.tobytes(),common is not None)
        if key_ not in cache:cache[key_]=audit(z,x,g,k,common)
        u,counts,d=cache[key_]
        rows.append(dict(task=t,arm=k,**counts));scores[k]=u;traces[k]=d
    for k in (EQUAL_AGENT,EQUAL_AUTO):np.testing.assert_equal(traces[k]['seen'],pair_)
    for attr in ('cost','hits','documents'):
        np.testing.assert_equal(traces[EQUAL_AGENT][attr][pair_],traces[EQUAL_AUTO][attr][pair_])
    for k in (*COPIES,BARE,MATCHED,BY_SOURCE,BY_EVENT,EQUAL_AGENT,EQUAL_AUTO):
        np.testing.assert_equal(traces[k]['untaken'],traces[BOTH]['untaken'])
    for key in ('p','pred'):np.testing.assert_equal(scores[REDACT][key],z[key])
    for attr in ('cost','documents'):np.testing.assert_equal(traces[BY_SOURCE][attr],traces[BOTH][attr])
    f=RUN/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),
                   **{k:np.stack([v[k]for v in traces.values()])for k in traces[BOTH]}))
        publish(f,dict(spec=cfg(s),rows=rows,trace=sha(p)))
    m=read(f);assert m['rows']==rows and m['spec']==cfg(s)and m['trace']==sha(p)
    return scores


def run(s):
    if s=='details':
        evaluate(TRIAL,'secondary',additional());return
    tick=monotonic()
    register(s);spec=cfg(s)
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
