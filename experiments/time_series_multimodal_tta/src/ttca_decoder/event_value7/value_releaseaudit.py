"""Cross issuer weighting with exact request checks and independent content screening."""
from value_data import (OUT,CACHE,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,
    np,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from datetime import datetime,timezone
from hashlib import sha1,sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import csv,gzip,lzma,json,os,re,time,requests
from value_wireclock import PLAN,scope
from value_validity import BASE,TRAIN,CLOSE,PHASES,prior,informative,state,STAMP
from value_validity import (history,controls,posterior,normal,residual,freeze,snapshot,pick,result,strict,
        review_calibration,absent,delivery,moved,UNIT,MAXIMUM,EPSILON,infer,evaluate,PRIMARY,INCUMBENT,
        PRIOR,origin,STUDY,AUTOMATIC,softmax,logit,expit,product,chain)
from value_purchases import weights,value,ENOUGH
from value_skills import logits
from value_data import training,fixed
import value_wireclock,value_validity,value_trials,value_assimilate,value_actionloss,value_purchases
from value_euroclose import (WHERE,VAULT,SIGN,LIST,SOURCE,H,DELAY,LATER,HISTORY,raw,positions)
from value_facets import collection,NOTE,POINT,AERO,PAPER
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_voices import words,token_score
from value_antecedent import project
import value_facets,value_euroclose,value_seek,value_recipe,value_voices
from value_regional import (HOME,RULES,CURRENT,CAUTION,EURO,DAYS,MIN,COLUMNS,EFFECTS,PHASE1,
    PHASE2,ASSIGN,CHUNK,period,before,desk,cards,mark as archives)
import value_regional
from scipy.special import ndtri
from value_regionalfit import (load as history_,mark as mature,training_data,forward,future,
        MATERIAL,NUMBERS,ERASE,EPS,readout)
from value_leadjudge import (Model,hardware,ExitStack,MODEL_CACHE)
import value_regionalfit,value_leadjudge
from value_jurors import verdict,shortlist,LABELS,heading,MARK as COVERAGE
from value_index import storage,vi,query as vectorize,signature,META
import value_jurors,value_index
from value_editor import (BRAIN,THEME,PHRASE,INK,SELF,BLIND,NOISE,STYLES,SUPPORT,RIVAL,SLOTS,
    BANK,questions,ref,importance,menu,cite,dest as manuscripts,answers)
import value_editor
from value_regionindex import routes,located,report,plain
import value_regionindex
from value_offerdesk import (PLACE,AGENT,FAST,AUTO,SOURCE_MATCH,CALENDAR,PERMITTED,POLICIES,
       QUESTION,PRIORITY,SOFT,WITHOUT,PREVIOUS,RAW,REWRITTEN,NO_GATE,FORCE,FORCED,REPLAY,STALE,HIDE,
       STAMP_ONLY,permitted,soft,score,candidates,lookup,best,match,all_plans,execute)
import value_offerdesk
from value_jurors import ORDER
from value_editor import context
import value_fieldtrace
from value_attest import (OUTPUT,ALIGN,CONTENT,KINDS,ROTATION,STATES,description,
         identity,mark as assessed,grade,ratings)
import value_attest
from value_purchases import EQUALIZATION
from value_releaseunit import (UNITARY,REPEAT,VERSIONS,PHYSICAL,ANY,REAL,TRUST,BOUND,share,
    replicate,utility,commitments,reachable,forecast_price,relevant,compliant,find,screen,apply,certify)
import value_releaseunit

TRIAL='releaseaudit'
MATRIX=OUTPUT/'comparison'
DESK='offerdesk'
ACTIVE='verified'
COMPRESS='certified'
FLAT='statistical'
BLUNT='unrestricted'
STANDING='eligible'
EXACT='match_only'
SIGNAL='meaning_only'
CONDENSE='weighted_only'
TEXT='topic_only'
TERMS='word_only'
DECLINE='forced'
EARLY='initial'
SAME='on_dates'
IDENTICAL='on_source'


def choose(t,h):
    grid=find(t)
    loose=find(t,mode=ANY)
    covered=screen(t,h)
    a=h['earned'];b=h['active']
    quality=a*covered
    agent,role=best(quality,grid)
    actual=agent>=0
    free=best(quality)[0]
    loc=h['origin']
    requested=best(np.where(covered,h['unconditional'],-np.inf),grid,True)[0]
    choices={ACTIVE:agent,COMPRESS:certify(agent,h),FLAT:free,BLUNT:best(a)[0],
        STANDING:best(b*covered,grid)[0],EXACT:best(a,grid)[0],SIGNAL:best(quality,loose)[0],
        CONDENSE:best(a,loose)[0],TEXT:best(quality,find(t,kind=THEME))[0],
        TERMS:best(quality,find(t,kind=PHRASE))[0],
        BLIND:best(quality,find(t,style=BLIND))[0],NOISE:best(quality,find(t,style=NOISE))[0],
        DECLINE:requested,NO_GATE:agent,FORCED:requested,HIDE:agent,STAMP_ONLY:agent,
        EARLY:best(quality,find(t,phase=PHASE1))[0],
        SAME:np.where(actual,free,-1),
        IDENTICAL:np.where(actual,best(quality*(loc[None]==loc[agent,None]))[0],-1)}
    assert (actual==(choices[SAME]>=0)).all()
    assert (loc[choices[IDENTICAL][actual]]==loc[agent[actual]]).all()
    return choices,role


def config(s):
    return dict(code=sha(Path(__file__)),previous=sha(snapshot(DESK,s)),seed=SEED,seeds=list(SEEDS),
          dependencies=[sha(Path(m.__file__))for m in (value_attest,value_releaseunit,value_offerdesk,value_trials)],
          ratings=[sha(assessed(mode))for mode in KINDS],stage=s,minimum=ENOUGH)


def suite(t,s):
    z=origin(t,s,PRIMARY)
    h=forecast_price(t,s,CURRENT,UNITARY)
    old=forecast_price(t,s,CURRENT,REPEAT)
    late=forecast_price(t,s,CAUTION,UNITARY)
    orders,role=choose(t,h)
    orders[REPLAY]=choose(t,late)[0][ACTIVE]
    doc=MATRIX/s/(t+'_intents.json')
    packet=dict(spec=config(s),orders={k:a.tolist()for k,a in orders.items()},role=role.tolist())
    if doc.exists():assert packet==read(doc)
    else:publish(doc,packet)
    d=result(DESK,t,s);out={v:pick(d,v)for v in (PRIOR,PRIMARY,'strict_agent',AGENT)}
    observed=future(t,s,CURRENT,MATERIAL,z)
    dates=future(t,s,CURRENT,NUMBERS,z)
    stress=future(t,s,CAUTION,MATERIAL,z)
    for name,q in orders.items():
        price=old if name==STANDING else late if name==REPLAY else h
        response=dates if name==HIDE else stress if name==REPLAY else observed
        out[name]=apply(t,z,q,price,response,name not in (NO_GATE,FORCED),name==STAMP_ONLY)
    # Exact certificate preserves all assigned labels; skipping a lookup can still change probabilistic metrics.
    np.testing.assert_array_equal(out[ACTIVE]['pred'],out[COMPRESS]['pred'])
    for name in (FLAT,SAME,IDENTICAL,CONDENSE,EXACT,SIGNAL,EARLY,BLIND,NOISE,TEXT,TERMS):
        match_=orders[ACTIVE]==orders[name]
        np.testing.assert_array_equal(out[ACTIVE]['p'][:,match_],out[name]['p'][:,match_])
    return out


def report(t,s):
    rows=[]
    for phase,kind,style in product(EFFECTS,INK,STYLES):
        a=lookup(t,phase,style,kind).ravel()
        b=find(t,phase,style,kind).ravel()
        k=len(SPEC[t]['classes'])
        c=relevant(t)
        ok=(b>=0)&(c[b//k]==0)
        rows.append(dict(task=t,phase=phase,kind=kind,style=style,n=len(a),
             searched=int((a>=0).sum()),answers=int((b>=0).sum()),
             fallback=int(((a!=b)&(b>=0)).sum()),survived=int(ok.sum()),
             unsupported=int(((b>=0)&(c[b//k]==2)).sum())))
    return rows


def run(s):
    name=TRIAL
    freeze(name,s,config(s),suite,False)
    dest=MATRIX/s/'complete.json'
    if not dest.exists():
        rows=[r for t in TASKS for r in report(t,s)]
        publish(dest,dict(spec=config(s),predictions=sha(snapshot(name,s)),
             receipts={t:sha(dest.parent/(t+'_intents.json'))for t in TASKS},
             queries=table(dest.with_suffix('.csv'),rows)))
    else:assert read(dest)['spec']==config(s)
    if s==CLOSE:review_calibration(name)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
