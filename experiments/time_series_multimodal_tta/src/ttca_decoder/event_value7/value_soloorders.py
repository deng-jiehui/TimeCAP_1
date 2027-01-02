"""Lock sole-report queries on the original and recovered archives. No current measurements are visible."""
from value_soloarchive import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,Counter,defaultdict,data,digest,save_npz,SETUP,H,MINUTE,write_file,
    SPEC,WEATHER,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,aligned,stop,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,
    note,model,query,statements,order,combinations,permutations,pair,infer,trial_readings,evaluate_actions,ask_price,
    weights,value,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,BOTH,reserve_force,TOP,probe,seen,
    history,features,path,feed,numeric,sync,expit)
from value_casebook import CONTRACT,frequency
import value_witnessmodel,value_witnesssync,value_witnessask,value_actionloss,value_casereturn
import value_casebooks,value_casequestions,value_incrementask,value_casebook,value_countertest,value_trials
from value_gaugetape import ROOT,VAULT,MONITORS,PAIRS,marker,asset,monitor
import value_gaugetape
from value_gaugeask import (DRAFT,SENT,ROUTES,TAG,OBSERVED,BASIC,PLAIN,TASK,EXACT,question,
      compose,queries,strings,encode,canon,ranking,resolve,index,initial)
import value_gaugeask
from value_actionloss import control,normal,shift,fit_step
import value_assimilate
from value_gaugeread import (RESIDUAL,FOCUS,REFERENCE,AVERAGED,SUBTRACT,MOVES,CHUNK,key,case,ranked,canonical,
    executable,slice_rows,match_support,readings,forecast,split,batches_)
import value_gaugeread
from value_gaugescore import (OLDER,CHECK,COLS,universe,unique,draft,previous,ordered)
import value_gaugescore
from value_gaugeupdate import UPDATE,CHECKED,RESULTS,INDEX,topics,saved,updated
import value_gaugeupdate
from value_gaugefit import (ARCHIVE,MEMORY,PROGRAMS,TRAINED_ON,AUTO,HISTORY,EQUAL_SIZE,
       ABSENT,RESET,NO_FEEDBACK,NO_QUESTION,NO_PHRASE,TITLE,CLASS,FLIP,TOOLS,COUPLED,PRICE,
       lists,programs,ledger,earned,reward)
import value_gaugefit,value_caseorders
from value_gaugeorders import (TRIAL,DIR,MANDATORY,POSSIBLE,EXCESS,UNCENSORED,SAME,OPTIONAL,TOP_MATCH,
    FOCAL_MATCH,OBJECT_MATCH,SIMPLE,SIMPLE_DAY,LIMITED,STRICT,PINNED,VERSIONS,COPIES,LABELS,
    main,additional,meta,register,commands)
import value_gaugeorders
from value_gaugetrial import RUN
import value_topicunion as joint
import value_gaugetrial
from value_gaugepatch import repaired,f as appended,SERVICE
from value_gaugeread import first_valid
import value_gaugepatch
from value_purchases import PREMIUM
from value_soloarchive import (DESK,RAW,BASE,EXPANDED,PANELS,KINDS,PARTS,TRAINING,unique_int,map_,lookup,
    changed,grade,learned)
import value_soloarchive

STUDY='soloreport'
AGENT='trained'
DAY='matched'
EVENT='auto_source'
ONLY='auto_topic'
DRAFT_='first'
FIXED='title'
DATE='read_one'
BENCH='auto'
PRUNED='stable'
NO_REF='ignore_peer'
AUTO_DAY='auto_date'
AUTO_EVENT='auto_query'
AUTO_ISSUER='auto_entity'
EARLY_ONLY='first_words'
REPLAY='fixed_same'
EXACT='named'
CLOCK='automatic_replay'
ALL='possible'
OPEN='read_all'
ORIG='prior_'
STAY='stationary_'
PROMPTS=(BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED)
RAW_TAGS=(*PROMPTS,FIRST,TASK,BASIC,PLAIN,AUTO,HISTORY,EQUAL_SIZE)
ROUTED=(DATE,AGENT,DAY,EVENT,ONLY,DRAFT_,FIXED,BENCH,PRUNED,AUTO_DAY,AUTO_EVENT,AUTO_ISSUER,EARLY_ONLY,
        NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,NO_REF,CLOCK,ALL,OPEN,EQUAL_SIZE)
HELD=(AGENT,BENCH,ALL,AUTO_DAY,DATE,CLOCK)
ACTIONS=(*ROUTED,*(ORIG+k for k in HELD),*(STAY+k for k in (BENCH,ALL)))
PROBES=(ALWAYS,REDACT,EXACT)
ARMS=(*ACTIONS,*PROBES)
assert len(set(ARMS))==len(ARMS)
BOOK=DESK/'intentions'


def main():
    return [','.join([DATE,PRIOR,PRIMARY,AGENT,DAY,EVENT,ONLY,BENCH,FIXED,EARLY_ONLY,REDACT]),
        ','.join([AGENT,PRIOR,PRIMARY,BENCH,AUTO_DAY,AUTO_EVENT,AUTO_ISSUER,FIXED,
                DRAFT_,NO_TOPIC,NO_WORD,NEITHER]),NO_TOPIC+','+NEITHER,NO_WORD+','+NEITHER]


def secondary():
    return [','.join([AGENT,PRUNED,EQUAL_SIZE,SHUFFLED,FLIPPED,ORIG+AGENT,ALL,OPEN,NO_REF]),
             ','.join([DATE,ORIG+DATE,EXACT,ALWAYS]),BENCH+','+ORIG+BENCH,CLOCK+','+ORIG+CLOCK,
             STAY+BENCH+','+ORIG+BENCH,STAY+ALL+','+ORIG+ALL]


def pin(menu,choices,q,score,backup,field):
    out=np.full_like(q,-1)
    def group(j):
        topic,order=menu[j]
        return topic if field==EVENT else order[0]
    for j in np.unique(q[q>=0]):
        subset=[k for k in choices if group(k)==group(j)]
        mask=q==j
        assert subset
        out[mask]=reserve_force(score,backup,subset,mask)[mask]
    np.testing.assert_equal(q>=0,out>=0)
    return out


def choose(t,s):
    z=prior(t,s);allow=possible(z);original=commands(t,s)
    if t not in eligible():
        return {v:np.full(len(allow),-1,int)for v in ACTIONS}|dict(ids=z['ids'],allowed=allow)
    d=learned(t);assert d['end'].max()<z['times'].min()
    menu,mapping,idx=map_(t)
    options=lists()[t]['options']
    pool={k:unique_int(mapping[options[k]])for k in RAW_TAGS}
    def convert(q):
        return np.where(q>=0,mapping[q],-1)
    q=convert(original[BOTH])
    p=z['p'].mean(0)
    def bids(which):
        x=reward(d,which)
        raw=ask_price(x,p,d['p'])
        _,fallback=value(x['gain'],x['delta'],x['active'],weights(p,d['p']))
        fallback=np.where(x['active'].sum(0)[None]>=ENOUGH,fallback,-np.inf)
        return raw,fallback
    def plan_(which):
        score,weak=bids(which)
        auto=pool[AUTO];a=pool[BOTH]
        pick_=lambda k:reserve(score,pool[k],allow)
        ordinary=pick_(BOTH)
        match=lambda r:reserve_force(score,weak,auto,r>=0)
        forced=lambda r,k:pin(menu,auto,r,score,weak,k)
        out={AGENT:ordinary,DATE:q,DAY:match(q),EVENT:forced(q,EVENT),ONLY:forced(q,ONLY),
             BENCH:pick_(AUTO),PRUNED:pick_(HISTORY),AUTO_DAY:match(ordinary),
             AUTO_EVENT:forced(ordinary,EVENT),AUTO_ISSUER:forced(ordinary,ONLY),DRAFT_:pick_(FIRST),
             FIXED:pick_(BASIC),NO_REF:pick_(PLAIN),CLOCK:convert(original[SAME]),
             ALL:reserve_force(score,weak,a,allow),OPEN:reserve_force(score,weak,a,np.ones_like(allow)),
             EARLY_ONLY:convert(original[TITLE])}
        for k in (NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,EQUAL_SIZE):out[k]=pick_(k)
        assert set(out)==set(ROUTED)
        return out
    expanded=plan_(EXPANDED);base=plan_(BASE)
    out=expanded|{ORIG+k:base[k]for k in HELD}|{STAY+k:base[k]for k in (BENCH,ALL)}
    for k in (DAY,EVENT,ONLY,CLOCK):np.testing.assert_equal(out[k]>=0,q>=0)
    for k in (AUTO_DAY,AUTO_EVENT,AUTO_ISSUER):np.testing.assert_equal(out[k]>=0,out[AGENT]>=0)
    return out|dict(ids=z['ids'],allowed=allow)


def notice(s):return BOOK/s/'complete.json'


def config(s):
    return dict(code=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),source=sha(TRAINING),
            queries=sha(meta(s)),base=sha(mark(TRIAL,s)),panels=list(PANELS),
            main=main(),secondary=secondary(),arms=list(ARMS),layers=[sha(Path(m.__file__))for m in
               (value_soloarchive,value_gaugeorders,value_gaugefit,value_caseorders)])


@lru_cache(2)
def prepare_(s):
    tic=monotonic();f=notice(s);grade()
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
                     for k in ACTIONS]
                publish(g,dict(cfg=cfg,rows=rows,file=sha(path)))
            m=read(g);assert m['cfg']==cfg and m['file']==sha(path)
            files[t]=sha(g);counts.extend(m['rows'])
            print(utc(),s,t,[(r['arm'],r['requested'])for r in m['rows']if r['arm']in(DATE,AGENT,BENCH)],flush=True)
        publish(f,dict(cfg=cfg,files=files,stats=table(f.with_suffix('.csv'),counts),
             seconds=monotonic()-tic,utc=utc()))
    d=read(f)
    assert d['cfg']==cfg and d['stats']==sha(f.with_suffix('.csv'))
    return d


@lru_cache(14)
def booked(t,s):
    path=notice(s).parent/(t+'.json')
    assert sha(path)==prepare_(s)['files'][t]and sha(path.with_suffix('.npz'))==read(path)['file']
    with np.load(path.with_suffix('.npz'),allow_pickle=False)as z:q=dict(z)
    np.testing.assert_equal(q['ids'],prior(t,s)['ids'])
    return q


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review'))
    print(utc(),prepare_(p.parse_args().stage)['seconds'])
