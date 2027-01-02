"""Separate source availability, replication and a noisy model check on the unchanged questions."""
from value_reuse import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,DEPOT,NEW,archive,Counter,memory,base,original,resolved,
    text,SUPPORT,DATA,LOW,BOTH,WIDE,SINGLE,AUTO,TARGET,QUERY,ORIGINAL,NO_FURTHER,ALL,
    offer,buy,fitted,service,report,material,CLOSE,TRAIN,eligible,prior,combine,indices,FORCED,UNFILTERED)
from value_wirelearn import (NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,PRIMARY,PRIOR,ALWAYS,REDACT,
      mark,freeze,result,pick,review_calibration,evaluate)
from value_wireaccess import (FULL,ONCE,FIX,DAY_AUTO,IDENT,SAFE,ABSENT,LAGGED,DELAY,DELTA,CONTROL)
from value_expanded import Options,follow
import value_reuse as bank

from value_expanded import CLEAN,PREVIOUS,STRICT
import value_admit as judge
TRIAL='rematch'
STORE=DEPOT/TRIAL
CACHE=DATA/TRIAL
MENU=STORE/'proposals.json'
TRAINED=STORE/'pricing.json'
RUN=STORE/'answers'
NUMERIC='earlier_numeric'
DIRECT='direct_fit'
NAMES=(*base.SCHEME,WIDE,SINGLE,AUTO,ORIGINAL,NUMERIC,TARGET,NO_FURTHER,
          ALL,PREVIOUS,CLEAN,STRICT,DIRECT)
PLANS=(*NAMES,FORCED,UNFILTERED)
FAMILY=(*PLANS,*CONTROL)
PRECEDENT='previous_both'
PREV_MATCH='previous_exact'


def parents():
    return dict(questions=sha(NEW),statistics=sha(offer.MATERIAL),verifier=sha(judge.PUBLISHED))


def reuse(t):return []


def options(t):
    u=Options(t,NAMES).defaults()
    allowed=u.m['mature'];actual=u.m['enough']
    verdicts={(r['slot'],r['step'],r['mode']):r['verdict']for r in judge.answers()['rows']
                if r['task']==t and r['arm']==BOTH}
    def add(r,k,version='new',approve=False,mask=None):
        a,b=judge.STEPS[version]
        if mask is None:mask=allowed
        def ok(j,step):
            return j>=0 and mask[j]and(not approve or verdicts.get((r['slot'],step,version))==judge.OK)
        j=r[a]if ok(r[a],'topic')else -1
        y=r[b]if j>=0 and ok(r[b],'query')else -1
        u.both(k,j,y)
        return j,y
    for r in resolved():
        if r['t']!=t:continue
        j,k=add(r,r['arm'])
        if r['arm']==base.EXTRA:
            u.both(NUMERIC,j,follow(t,j,r))
        if r['arm']!=BOTH:continue
        add(r,PREVIOUS,'old')
        add(r,CLEAN,'old',True)
        add(r,STRICT,'new',True)
        add(r,DIRECT,mask=actual)
        u.buy(NO_FURTHER,j)
        u.both(TARGET,j,follow(t,j,r))
        u.items.append(dict(topic=r['topic'],query=r['query'],slot=r['slot'],first=j,second=k))
    return u.finish()


def settings():
    return dict(script=sha(Path(__file__)),parents=parents(),seed=SEED,seeds=list(SEEDS),
              methods=list(NAMES),sources=[sha(Path(m.__file__))for m in (judge,offer,material)])


@lru_cache(1)
def menus():
    s=settings();tic=monotonic()
    if not MENU.exists():
        assert not (OUT/'frozen.json').exists()
        h={t:options(t)for t in TASKS if t in eligible()}
        publish(MENU,dict(cfg=s,m=h,hash=digest(h),utc=utc(),seconds=monotonic()-tic))
    u=read(MENU);assert s==u['cfg']and u['hash']==digest(u['m'])
    return u['m']


def previous():
    return {PRECEDENT:('reading',BOTH),PREV_MATCH:('reading',FIX)}


def primary():
    return [','.join([BOTH,PRIOR,PRIMARY,WIDE,SINGLE,DAY_AUTO,FIX,IDENT,SAFE,ONCE,PRECEDENT,
             PREVIOUS,STRICT,DIRECT,NUMERIC,TARGET,QUERY,NO_TOPIC,NO_WORD,NEITHER,REDACT,
             report.LEGACY,report.MIX,report.INDEPENDENT]),
       WIDE+','+ORIGINAL+','+SINGLE,STRICT+','+CLEAN,QUERY+','+NUMERIC,TARGET+','+NUMERIC]


def further():
    return [','.join([BOTH,FULL,SHUFFLED,FLIPPED,FORCED,UNFILTERED,ALWAYS,ABSENT,LAGGED,DELAY,
                     AUTO,NO_FURTHER,ALL,PREV_MATCH]),
            DIRECT+','+PRECEDENT,NUMERIC+','+AUTO,STRICT+','+PRIMARY+','+FIX,ONCE+','+FULL]
