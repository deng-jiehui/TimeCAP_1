"""Append new publisher receipts to an unchanged set of actions, preserving previous payoffs and predictions."""
from value_inquiry import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,key,paths,marker,access,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,steps,LOW,BANK,VALUES,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,path,locate,partition,timeline,content,
    numbers,design,learn,predict,configuration,memory)
from value_inquiry import (TOPIC,TEXT,LEVELS,SCHEME,STATS,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    SHUFFLED,FLIPPED,EXTRA,PAID,HIDDEN,MOVED,prepare,write,jobs_path,done_path,vi,query,
    signature,storage,META,REVISION,LIMIT,clean,base)
from value_inquiry import (WAVE,APPEND,WAVES,DRAFT,REQUESTS,MOTIVES,folder,subjects,roster,handles,
    setup,token,config,measure,entity,fetch,rank,institution,quantitative,seal,re)
import value_inquiry,value_listorder
from value_queryscope import (amounts,bids,PREMIUM,PRIMARY,PRIOR,ALWAYS,REDACT,mark,freeze,
       result,pick,review_calibration,evaluate)
from value_replyorder import evaluate_actions
from value_countertest import probe,seen,TOP
from value_trials import absent,strict
import value_boundaryorders,value_replyorder,value_crossoptions,value_incrementbook
import value_countertest,value_trials,value_localized,value_peerfeeds,value_purchases

from value_localpay import fit_path,USABLE,library,quotes
from value_revising import (ORDERS,NOTHING,METER,TARGET,CYCLES,STATS,OUTSIDE,ALL,COST,
        key_,name,first,records,topics,ranked,PREVIOUS,finish)
import value_localpay,value_revising,value_feedbackplan

from value_localmenu import (TRIAL,ORDER,DUE,SLIPS,PAST,AHEADER,DISPUTED,ONE,SECONDARY,AGREED,EFFECTS,
      OPEN,SAME,WITHIN,SAMEQ,TOTAL,AUTO_ONLY,NEAR,RAW,FORCE,MUST,EARLY_ONLY,LATE_ONLY,SUPPLY,POOL,
      ASSIGNED,HALF,SINGLE,GAP,DELAYED,SAME_SAMPLES,AUTO_SAMPLES,OUTCOMES,ARMS,
      contents,consensus,menu,context,choose,match,pricing,decide,note,execute,orders)
import value_localmenu

from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import value_comparables as benchmark
import value_clinicviews as surveillance
import value_localread

from value_localized import content as initial_content
from value_peerfeeds import METRICS,access as original,ACTIVE,key as original_key

BENCHMARK=benchmark.SERVICE
CLINIC=surveillance.CLINIC
PROVIDERS={BENCHMARK:benchmark,CLINIC:surveillance}
RELATED={SECTORS:BENCHMARK,REPORTS:CLINIC}
DEST=ORDER/'additional'
REGISTER=DEST/'providers.json'


def extra(t):
    return [RELATED[s]for s in sources(t)if s in RELATED]


def ref(t,s,lag):
    if s not in PROVIDERS:return original_key(t,s,lag)
    return PROVIDERS[s].key(t,lag)


def source(t,s,lag=0):
    if s not in PROVIDERS:return original(t,s,lag)
    return PROVIDERS[s].access(t,lag)


def verify_overlap(t):
    # The new instrument must not silently alter a tick already used to summarize the old set.
    for lag in COVERAGE:
        a=source(t,SECTORS,lag);b=source(t,BENCHMARK,lag)
        idx=[ACTIVE.index(x)for x in b['quantity']]
        np.testing.assert_equal(a['keys'],b['keys'][:-1])
        assert b['keys'][-1]==benchmark.INDEX
        for k in ('ids','times','start','end'):np.testing.assert_equal(a[k],b[k])
        for k in ('x','span'):np.testing.assert_equal(a[k][:,:,idx],b[k][:,:-1])
        np.testing.assert_equal(a['when'],b['when'][:,:-1])
        assert not b['lost'].any()


def extend(t,s):
    d=initial_content(t,s)
    if s==BENCHMARK:
        verify_overlap(t)
        # Only the new focal series. The prior 11 individual contracts remain as originally trained.
        fresh=[r for r in d['terms']if r['subject']==benchmark.INDEX]
        d=d|dict(terms=[r|dict(id=j)for j,r in enumerate(fresh)],
                 quantities=sorted({r['metric']for r in fresh}))
        assert all(len(r['members'])==len(benchmark.UNITS)for r in fresh)
    return d


@contextmanager
def registered():
    # All new measurements use the same fitting and return code as the old services. The temporary
    # bindings are limited to this single-process job. No archived source is rewritten.
    with ExitStack()as links:
        for m in (value_localpay,value_localized):
            links.enter_context(patch.object(m,'key',ref))
        for m in (value_localized,value_localread):
            links.enter_context(patch.object(m,'access',source))
        links.enter_context(patch.object(value_localized,'content',extend))
        yield


def config():
    return dict(owner=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),schedule=sha(SETUP),
        sources=[sha(marker(s))for s in (*PROVIDERS,SECTORS,REPORTS)],
        minimum=LOW,phases=list(STAGES),modes=list(USABLE),
        code=[sha(Path(m.__file__))for m in (value_localized,value_peerfeeds,
             value_localpay,value_localread,benchmark,surveillance)])


def build():
    now=monotonic();cfg=config()
    rows=[];digests={}
    with registered():
        for t in TASKS:
            for s in extra(t):
                value_localized.prepare(t,s)
                value_localpay.fit(t,s)
                info,v=memory(t,s)
                library(t,s)
                digests[t+s]=[sha(path(t,s)[0]),sha(fit_path(t,s)[0])]
                for j,r in enumerate(info['terms']):
                    rows.append(dict(t=t,s=s,id=j,measure=r['quantity'],focus=r['subject'],
                       early=r['supports'][0],next=r['supports'][1],member_count=len(r['members'])))
    if not REGISTER.exists():
        publish(REGISTER,dict(config=cfg,proof=digests,table=table(REGISTER.with_suffix('.csv'),rows),
                      utc=utc(),seconds=monotonic()-now))
    a=read(REGISTER)
    assert a['config']==cfg and a['proof']==digests and a['table']==sha(REGISTER.with_suffix('.csv'))


def added(t):
    seq=[]
    with registered():
        p=read(REGISTER);assert p['config']==config()
        for s in extra(t):
            assert p['proof'][t+s]==[sha(path(t,s)[0]),sha(fit_path(t,s)[0])]
            for row in memory(t,s)[0]['terms']:
                seq.append(row|dict(service=s,wave='extra',j=len(seq)))
    return seq


if __name__=='__main__':
    ArgumentParser(description=__doc__).parse_args()
    build()
