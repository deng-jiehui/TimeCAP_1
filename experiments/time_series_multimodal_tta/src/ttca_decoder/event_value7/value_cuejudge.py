"""A new detail must beat the exact treatment it proposes to replace, using only earlier training feedback."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY)
from value_topicviews import (press,open_terms,DESK,CROWD,DIGITS,frequencies,stemming,PLAIN,subset,
       zeros,issued)
from value_lexfetch import retrieve as inventory,phase as acquired,address,STAGES,check_result
from value_lexprice import (ledger as ability,TRAINED,prepare as prior_data,observe as prior_read,VARS)
from value_actionloss import infer,measure,UNIT,EPSILON,evaluate,TRAIN,CLOSE,PHASES
from value_assimilate import state,posterior
from value_firmness import origin,PRIOR,PRIMARY
from value_purchases import plans as priced,DYNAMIC,act
from value_backcast import delivery,absent
from value_reachability import band,possible
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from unittest.mock import patch
import value_topicviews,value_lexprice,value_lexfetch,value_actionloss
from value_liveissue import combine,ledger as recent,path as fresh,versions
from value_purchases import value as credibility
from value_lexbid import T0,T1,T2,ALL as POST
from value_topicviews import (clean_terms,open_terms,match,participants,USUAL,LEN,ALL as LATEST,
                     panel,tokenized,lexical)
from value_beats import book
from value_streamtext import MARK as INDEX,scope
from value_forumposts import connection
from value_seek import write,request,w,REVISION,LIMIT,SYSTEM
from value_recipe import verify
import value_liveissue,value_purchases,value_seek,value_recipe,value_streamtext
import re
from value_data import CACHE
from value_actionloss import partitions
from value_speechbank import BLOCK
from value_forumposts import FINAL
from value_entrant import informative
from scipy.sparse import csr_matrix
import value_forumposts
from value_underlay import (ROOT,LOCAL,marker as token_stamp,text_ok,catalogue,orders,counts)
from value_demands import roots as funded
from value_purchases import ENOUGH
from value_actionloss import REGULARIZATION,condition
import value_underlay,value_demands
from value_crosscue import (NOTES,WRITING,READY,ARM,FAKE,HITS,AUTO,FAKEAUTO,COLD,
    MODELS,GROUPS,ANSWER,FLOOR,WORDS,CAP,recipes,lessons,control as mechanical)
from value_livebid import TRIAL as INITIAL,RESEARCH,GRANDFATHER,BASE as AUTOSEARCH
from value_purchases import weights,post_value
from value_actionloss import MAXIMUM
from value_backcast import moved
import value_livebid,value_crosscue
from value_cuefacts import seal as evidence,load as facts,AREA,RULES,MATCH
from value_assimilate import RIDGE
from value_skills import logits
from scipy.special import softmax
import value_cuefacts
from value_cueprice import (FROZEN,GAIN,ALONE,FULL,KEEP,SOLO,PREFIX,METHODS,project,
                   record as past,centered,expand)
import value_cueprice

TRIAL='cuejudge'
SOURCE=ROOT/'cue_bids'
STUDY=(SOLO,PREFIX)
MAIN=SOLO+'_'+GAIN+'_'+ARM
RIVAL=PREFIX+'_'+GAIN+'_'+ARM


def accept(g,w):
    good=g['hits'].sum(0)>=ENOUGH
    active=good & (g['gain'].sum(0)>EPSILON)&(g['net'].sum(0)>=-EPSILON)
    return (w@g['gain']>EPSILON)&(w@g['net']>=-EPSILON)&active[None]


def inspect(x,d,records,eligible,key,question,route):
    # An unlisted, unfulfilled or inapplicable query cannot supply a correction.
    n=len(question);k=d.shape[-1]
    step=np.zeros((n,k),float)
    covered=np.zeros(n,bool);seen=covered.copy();ok=covered.copy();signed=covered.copy()
    positions={int(v):u*len(RULES)+RULES.index(key)for u,v in enumerate(route)}
    for i,j in enumerate(question):
        if j<0 or j not in positions:continue
        slot=positions[j]
        assert records['columns'][slot]==j
        covered[i]=True
        seen[i]=x[i,slot]!=0.
        signed[i]=seen[i]and records['price'][slot]>EPSILON
        ok[i]=signed[i]and eligible[i,slot]
        step[i]=x[i,slot]*d[slot]*records['price'][slot]
    return step,dict(covered=covered,hit=seen,correct_sign=signed,earned=ok)


def replace(z,parent,displacement,rows,raw=False,refuse=False):
    if not np.any(rows):return parent
    use=np.flatnonzero(rows)
    assert np.all(parent['observed'][:,use])
    ans={k:v.copy()for k,v in parent.items()}
    base=z['p'][:,use]
    new=displacement[use][None]
    if not raw:new=new+centered(parent['p'][:,use])-centered(base)
    if refuse:out=base
    else:out=moved(base,project(new))
    ans['p'][:,use]=out
    ans['pred'][:,use]=posterior(z,ans['p'])[:,use]
    ans['step'][:,use]=abs(out-base).max(-1)
    strict(z,ans)
    return ans


def settings(s):
    return dict(code=sha(Path(__file__)),cost=sha(FROZEN),data=sha(evidence(s)),version=sha(snapshot(INITIAL,s)),
        seed=SEED,seeds=list(SEEDS),arms=list(RULES),methods=list(METHODS),threshold=ENOUGH,
        dependencies=[sha(Path(m.__file__))for m in(value_livebid,value_cueprice,value_purchases)])


def apply(t,s):
    src=result(INITIAL,t,s);z=origin(t,s,PRIMARY)
    g=past(t);h=ability(t);u=facts(t,s)
    np.testing.assert_array_equal(u['ids'],src['ids'])
    assert np.max(h['settled'])<np.min(z['times'])
    w=weights(z['p'].mean(0),h['prob'])
    scaled=accept(g,w);x,d=expand(u)
    out={key:pick(src,key)for key in (PRIOR,PRIMARY)}
    trace=[];attrs={}
    for pre,method in zip(STUDY,(RESEARCH,AUTOSEARCH)):
        parent=out[pre]=pick(src,method+'_'+GRANDFATHER)
        strict(z,parent)
        q=parent['request'][0]
        for k in RULES:
            bump,mask=inspect(x,d,g,scaled,k,q,u['columns'])
            before=parent['p'].mean(0);initial=z['p'].mean(0)
            assert np.all(~mask['hit']|parent['observed'][0])
            opp=((before-initial)*bump).sum(1)<-EPSILON
            mask['oppose']=opp
            accepts=abs(bump).max(1)>EPSILON
            selected={GAIN:mask['earned'],FULL:accepts,KEEP:opp,ALONE:accepts}
            attrs[pre+'_'+k]=bump
            for key,rows in selected.items():
                name=pre+'_'+key+'_'+k
                if key==ALONE:
                    initial_=delivery(z,q,parent['asked'][0],parent['observed'][0],np.zeros_like(bump))
                else:initial_=parent
                v=out[name]=replace(z,initial_,bump,rows,key==ALONE,key==KEEP)
                delta=(v['p']!=parent['p']).any((0,2));flips=(v['pred']!=parent['pred']).any(0)
                if key!=ALONE:assert not np.any(delta&~rows)
                trace.append(dict(task=t,method=name,n=len(q),requested=int((q>=0).sum()),
                     returned=int(parent['observed'][0].sum()),**{m:int(r.sum())for m,r in mask.items()},
                     used=int(rows.sum()),changed=int(delta.sum()),different=int(flips.sum())))
                attrs[name+'_take']=rows
    f=SOURCE/s/(t+'.json');a=f.with_suffix('.npz')
    if not a.exists():save_npz(a,**attrs)
    else:
        with np.load(a,allow_pickle=False)as g_:
            for k,v in attrs.items():np.testing.assert_array_equal(g_[k],v)
    x=dict(config=settings(s),hash=sha(a),rows=trace)
    if not f.exists():publish(f,x)
    else:assert read(f)==x
    return out


def run(s):
    freeze(TRIAL,s,settings(s),apply,False)
    f=SOURCE/s/'complete.json'
    if not f.exists():
        records=[r for t in TASKS for r in read(f.parent/(t+'.json'))['rows']]
        publish(f,dict(spec=settings(s),profile=table(f.with_suffix('.csv'),records),traces=sha(snapshot(TRIAL,s))))
    else:assert read(f)['spec']==settings(s)
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
