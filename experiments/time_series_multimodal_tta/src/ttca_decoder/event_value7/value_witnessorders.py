"""Learn search and retention separately. A purchase plan cannot use reports returned on the new dates."""
from value_witnessledger import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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

TRIAL='witnesspairs'
DIR=ROOT/'orders'
OPEN='query_all'
ALLOWED='query_possible'
CHEAP='unverified'
AUTO_RAW='auto_unverified'
IGNORE='ignore_retention'
MATCHED='same_day'
OPTIONAL='same_day_free'
BY_SOURCE='same_sources'
BY_EVENT='same_events'
FIXED_DAY='same_pool'
EQUAL_AGENT='equal_agent'
EQUAL_AUTO='equal_auto'
LAGGED='late_release'
MORE=(OPEN,ALLOWED,CHEAP,AUTO_RAW,IGNORE,MATCHED,OPTIONAL,BY_SOURCE,BY_EVENT,FIXED_DAY)
VERSIONS=(*POOL,*COMPARE,*MORE)
COPIES=(REDACT,ALWAYS,LAGGED,*CONTROLS)
LABELS=(*VERSIONS,*COPIES,EQUAL_AGENT,EQUAL_AUTO)
assert len(LABELS)==len(set(LABELS))


def main():
    return [','.join([BOTH,PRIOR,PRIMARY,RANK,MATCHED,BY_EVENT,BY_SOURCE,BARE,FIRST,
             NO_TOPIC,NO_WORD,NEITHER,SINGLE,CLOCKS,MISPAIRED,AVERAGE]),
             EQUAL_AGENT+','+EQUAL_AUTO,NO_TOPIC+','+NEITHER,NO_WORD+','+NEITHER]


def additional():
    return [','.join([BOTH,SHUFFLED,FLIPPED,CLEVER,REFER,FIXED,SEARCH,MATCH,TASK,OLD,EQUAL,UNLEARN,
             BASEWORD,ORIGINAL,OPEN,ALLOWED,CHEAP,AUTO_RAW,IGNORE,OPTIONAL,FIXED_DAY,RIVAL,SOLO,
             REDACT,ALWAYS,LAGGED]),RANK+','+PRIMARY,CLEVER+','+PRIMARY]


def same_day(plan_,score,backup,tags,query):
    result_=np.full(len(query),-1,int)
    for index in np.unique(query[query>=0]):
        options=plan_[tags][str(index)]
        selected=reserve_force(score,backup,options,query==index)
        result_[query==index]=selected[query==index]
    assert np.array_equal(result_>=0,query>=0)
    return result_


def assign(frame,allowed,raw,certified,backup,direct):
    # The external forecasting service must improve against past event frequency. In every menu
    # the target score and non-negative net decisions still have to justify the purchase.
    score=raw*certified[None]
    choices=frame['options']
    orders={k:reserve(score,choices[k],allowed)for k in POOL}
    query=orders[BOTH];requested=query>=0
    for k,by in frame['paired'].items():
        orders[k]=np.asarray([by[str(idx)]if idx>=0 else -1 for idx in query],int)
    orders[CHEAP]=reserve(raw,choices[BOTH],allowed)
    orders[AUTO_RAW]=reserve(raw,choices[RANK],allowed)
    orders[IGNORE]=reserve(direct*certified[None],choices[BOTH],allowed)
    orders[OPEN]=reserve_force(score,backup,choices[BOTH],np.ones_like(allowed))
    orders[ALLOWED]=reserve_force(score,backup,choices[BOTH],allowed)
    orders[MATCHED]=reserve_force(score,backup,choices[RANK],requested)
    orders[OPTIONAL]=reserve(score,choices[RANK],requested)
    orders[FIXED_DAY]=reserve_force(score,backup,choices[FIXED],requested)
    orders[BY_SOURCE]=same_day(frame,score,backup,'same_sources',query)
    orders[BY_EVENT]=same_day(frame,score,backup,'same_event',query)
    assert set(orders)==set(VERSIONS)and not np.any(requested&~allowed)
    for key in (BARE,MATCHED,BY_SOURCE,BY_EVENT,FIXED_DAY):np.testing.assert_equal(orders[key]>=0,requested)
    menu=frame['program']
    for i in np.flatnonzero(requested):
        src,a,b=menu[query[i]]
        assert menu[orders[BY_SOURCE][i]][0]==src
        for key in (BY_EVENT,BARE):
            assert sorted(menu[orders[key][i]][1:])==sorted((a,b))
        assert len(src)==len(menu[orders[MATCHED][i]][0])
    return orders


def choose(t,s):
    z=prior(t,s);allowed=possible(z)
    if t not in eligible():
        return {k:np.full(len(allowed),-1,int)for k in VERSIONS}|dict(ids=z['ids'],allowed=allowed)
    d=earned(t);assert (d['end']<min(z['times'])).all()
    curr=performance(d,TRAINED);p=z['p'].mean(0)
    raw=ask_price(curr,p,d['p'])
    direct=ask_price({k:d['raw_'+k]for k in ('gain','active','delta')},p,d['p'])
    _,fallback=value(curr['gain'],curr['delta'],curr['active'],weights(p,d['p']))
    fallback=np.where(curr['active'].sum(0)[None]>=ENOUGH,fallback,-np.inf)
    certified=d['external']>0.
    q=assign(lists()[t],allowed,raw,certified,fallback,direct)
    return q|dict(ids=z['ids'],allowed=allowed,price=raw,certified=certified)


def meta(s):return DIR/s/'complete.json'


def config(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),study=TRIAL,s=s,prices=sha(FIT),
            contract=sha(PROTOCOL),models=metadata(s),forecasts=sha(mark(COMP,s)),questions=main(),
            additional=additional(),arms=list(LABELS),parents=[sha(Path(m.__file__))for m in
               (value_witnessledger,value_caseorders,value_replyorder,value_witnessread)])


@lru_cache(2)
def register(s):
    tic=monotonic();f=meta(s);ledger()
    cfg=config(s)
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        files={};counts=[]
        for t in TASKS:
            g=f.parent/(t+'.json');path=g.with_suffix('.npz')
            if not g.exists():
                choices=choose(t,s);write_file(path,choices)
                rows=[dict(task=t,arm=k,assigned=len(choices[k]),allowed=int(choices['allowed'].sum()),
                    requested=int((choices[k]>=0).sum()),queries=len(np.unique(choices[k][choices[k]>=0])))
                     for k in VERSIONS]
                publish(g,dict(cfg=cfg,rows=rows,file=sha(path)))
            m=read(g);assert m['cfg']==cfg and m['file']==sha(path)
            files[t]=sha(g);counts.extend(m['rows'])
            print(utc(),s,t,[(r['arm'],r['requested'])for r in m['rows']if r['arm']in(BOTH,RANK)],flush=True)
        publish(f,dict(cfg=cfg,files=files,stats=table(f.with_suffix('.csv'),counts),
             seconds=monotonic()-tic,utc=utc()))
    d=read(f)
    assert d['cfg']==cfg and d['stats']==sha(f.with_suffix('.csv'))
    return d


@lru_cache(14)
def commands(t,s):
    path=meta(s).parent/(t+'.json')
    assert sha(path)==register(s)['files'][t]and sha(path.with_suffix('.npz'))==read(path)['file']
    with np.load(path.with_suffix('.npz'),allow_pickle=False)as z:q=dict(z)
    np.testing.assert_equal(q['ids'],prior(t,s)['ids'])
    return q


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review'))
    print(utc(),register(p.parse_args().stage)['seconds'])
