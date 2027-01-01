"""Counterexample queries learned on residual cases. Prices and outcomes remain in original units."""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap
from value_atlas import (HOUSE,BOOK,POWER,LANG,DEPTH,HARMONIC,ISSUE,PRESS,bank,STAMP,softmax,rankdata,ndtri,
               sha256,expit,logit,brier,metrics)
import value_atlas
from value_assimilate import normal,residual as orthogonal
import value_assimilate

from value_witnesses import (OPTIONS,FIRST,REG,SMALL,GAP,SHARE,estimate,pairwise,class_covariance,mark as quotes,
        shared,witnesses,entries,trends)
import value_witnesses
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from itertools import permutations,combinations

from value_facets import (ROOM,NOTE,POINT,AERO,TAPE,PAPER,DATES,POINTS,NAMES,SPAN,HALF,LENS,EXTRA,TRACE,SAMPLE,
        LIMITED,MONEY,AGE,collection)
import value_facets
from value_antecedent import prepare
from value_assembly import fit as joint

from value_sense import (AREA,QUERIES,RECIPE,TRIALS,SLOTS,EXAMPLES,MIN_EVENTS,MAX_TERMS,FIRST,
          choices,statistics_,norm,identifier,selected,parse)
from value_antecedent import project as regress
import value_sense

from value_qualifier import (PANEL,INDEX,TYPED,AUTOMATIC,COMPETITORS,SPLIT,FACETS,CODES,BASE,
     SCALE,GOAL,listed,receipts,assignment,regress)
import value_qualifier

from value_subtype import (LEDGER,CELLS,SMOOTH,RISK,TOLERANCE,SCENES,METHODS,METHOD,BASIS,CHOSEN,
       adjust,measure,allowed,multiplier,couple,payout,plan,extract,mark as priced,load_,opportunity,issued)
import value_subtype

from value_counsel import (STYLE,CONDITIONS,SCOPE,QUEST,ALLOW,ROOMLOG,history_,merit,
             rewards,fee,keep,charges,permitted,scores,schedule,apply)
import value_counsel

from value_sense import tasks,term
from value_qualifier import available,ordered as prioritize,peak,response
from value_antecedent import residual as expected

from value_resubmit import (SECOND,WRITTEN,MATCHED,METHODS_,ONE,LIMITED_,COUNTER,YES,K,positive,feedback,new_words)
from value_stipulate import TRIAL as PREVIOUS
import value_resubmit,value_stipulate

from value_clausebook import (INTENT,PICKS,BALLOT,SEQUENCE,GROUPS,literals,programs,reactions,
     mark as literature,prepared,appraisal,answers)
from unittest.mock import patch
import value_clausebook

TRIAL='renewed'
FUND=SECOND/'trade'
LABEL='agent'
FIXED=('calendar','complete','routine','global','local','plain','wrong','agent')
TURN='new'
UNSTAKE=('stat','skip','structural','misled','auto','drop','gather','plain_first')
CURRENCY=('automatic','first','conditional','counter')


def permits(t,v,g):
    if v in FACETS:return permitted(t,v,g)
    return np.array([bool(a or b)or g=='coarse'for a,b in programs()[t][v]])


def components():
    # Isolate these dependency bindings to one synchronous call. The first study is immutable.
    return patch.multiple(value_counsel,opportunity=appraisal,issued=answers,permitted=permits)


def design():
    yield LABEL,{}
    for v in PICKS:
        if v==INTENT:continue
        yield v,dict(v=v)
    for v in (*UNSTAKE,AUTOMATIC,'taught','local','single'):
        yield 'same_'+v,dict(v=v,reference='exact')
        yield 'equal_'+v,dict(v=v,reference='invoice')
    for g in SPLIT:
        if g!=BASE:
            yield g,dict(mode=g)
            yield 'locked_'+g,dict(mode=g,reference='exact')
    for g in ALLOW:
        if g!=QUEST:yield 'post_'+g,dict(post=g)
    for g in CONDITIONS:
        if g!=STYLE:yield 'pre_'+g,dict(policy=g)
    yield 'literal',dict(rule='literal')
    yield 'past',dict(when='past')
    yield 'hidden',dict(when='hidden')
    yield 'freely',dict(pre='always',policy='all')
    yield 'always',dict(pre='always',policy='all',post='free')
    yield 'universe',dict(pre='always')
    yield 'on_routine',dict(source='routine')
    for g in ('affirm','combined','inverted','strict'):yield 'edit_'+g,dict(ablate=g)


def suite(t,s):
    earlier_=result(PREVIOUS,t,s)
    out={'initial'if k=='agent'else k:pick(earlier_,k)for k in FIXED}
    with components():
        for arm,params in design():
            d=dict(v=INTENT)|params
            match=d.pop('reference',None)
            if match:d['same'if match=='exact'else'budget']=out[LABEL]
            assert arm not in out
            out[arm]=apply(t,s,**d)
            if match:
                a,b=[out[k]['request'][0]for k in (arm,LABEL)]
                assert np.array_equal(a>=0,b>=0)and np.array_equal(charges(t)[a],charges(t)[b])
                if match=='exact':assert np.array_equal(a,b)
    for k in ('pred','p'):
        for v in ('hidden','post_none'):np.testing.assert_array_equal(out[v][k],out['calendar'][k])
    return out


def cfg(s):
    return dict(code=sha(Path(__file__)),source=sha(snapshot(PREVIOUS,s)),plans=sha(BALLOT),stage=s,
        history=[sha(literature(q))for q in (*periods(s),s)],seed=SEED,seeds=list(SEEDS),
        recommender=sha(Path(value_counsel.__file__)),controls=[[a,b]for a,b in design()],policy=STYLE,
        reader=METHOD,primary=INTENT,approval=QUEST)


def trace(t,s,arm,params):
    study=result(TRIAL,t,s)
    a=pick(study,arm)
    d=load_(t,s);original=base(t,s,params.get('source',BASIS))
    v=params.get('v',INTENT);mode=params.get('mode',BASE);stamp=params.get('when','now')
    mem=rewards(t,s,v,mode,params.get('rule',METHOD))
    response_=answers(t,s,v,params.get('ablate',mode),stamp)
    for i in np.flatnonzero(a['request'][0]>=0):
        j=a['request'][0,i];src=listed(t)[0][j]
        c=src['claim'];slot=src['j'];row=collection(t)[slot]
        ix=d['old'if stamp=='past'else'ix'][i]
        digest_=row['refs'][ix];clock=row['at'][ix];cut=original['times'][i]
        code=response_[i,j]
        assert bool(a['observed'][0,i])==(code>=0)
        if code>=0:assert digest_ and 0<clock<cut
        assert a['step'][0,i]==0 or code>=0
        if v in FACETS:p,q=assignment(t,slot,c,v)
        else:p,q=programs()[t][v][j]
        yield dict(task=t,arm=arm,i=i,id=d['ids'][i],j=j,writer=v,response=CODES[code]if code>=0 else'missing',
             changed=int(a['step'][:,i].max()>0),issuer=src['issuer'],category=src['kind'],claim=c,cost=src['cost'],
             at=clock,cut=cut,reference=digest_,g=mem['g'][j],f=mem['f'][j],ahead=mem['ahead'][j],
             pos=';'.join(row['vocab'][k]for k in p),neg=';'.join(row['vocab'][k]for k in q))


def record(s):
    tic=monotonic();f=FUND/s/'receipts.json';token=sha(snapshot(TRIAL,s))
    if f.exists():
        m=read(f);assert m['source']==token and m['log']==sha(f.with_suffix('.csv'))
        return
    with components():
        rows=[entry for t in TASKS if t in informative()for arm,d in design()for entry in trace(t,s,arm,d)]
    publish(f,dict(source=token,log=table(f.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);s=p.parse_args().stage
    freeze(TRIAL,s,cfg(s),suite,False)
    record(s)
    if s=='cal':review_calibration(TRIAL)
