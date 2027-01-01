"""A free retention action, evaluated on the same underlying question in a later training period."""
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

STYLE='replicated'
CONDITIONS=('replicated','fresh','breakeven','standing','proper','stable','all')
SCOPE=('free','always','same')
QUEST='cell'
ALLOW=('cell','sign','broad','hit','strict','ambiguous','free','none','special','gain')
ROOMLOG=LEDGER/'decisions'


@lru_cache(48)
def history_(t,s,q):
    z=base(t,q)
    valid=z['end']<limit(t,s)
    assert z['end'][valid].max()<limit(t,s)
    y=training(t)[z['ix'][valid]]
    return z,valid,y


def merit(t,s,q,v,mode,rule):
    z,valid,y=history_(t,s,q)
    price,change=opportunity(t,q,v,mode,rule)
    paid=price>EPS
    d=issued(t,q,v,mode);older=issued(t,q,v,mode,'past')
    h=load_(t,q)
    k=z['p'].shape[-1]
    shift=extract(d,change)
    lag=extract(older,change)
    g,spread,chosen=quality(z,h['c'],y,valid,shift,paid)
    f=fast(chosen,y,k)-fast(z['pred'][:,valid,None],y,k)
    old=quality(z,h['c'],y,valid,lag,paid)[0]
    good=vote(chosen,k)==y[:,None];status=vote(z['pred'][:,valid],k)==y
    actual=d[valid];premise=(actual>=0)&(older[valid]>=0)
    conditional=np.eye(CELLS)[actual.clip(0)]*(actual>=0)[:,:,None]
    v1=shift.mean(0)[valid]>0.
    early,late=np.array_split(g,2)
    return dict(n=paid[valid].sum(0),g=g.sum(0),disp=np.square(g).sum(0),cost=spread.sum(0),
         previous=old.sum(0),ahead=((g-old)*premise).sum(0),f=f.mean(0),power=price[valid].sum(0),
         corrected=(good&~status[:,None]).sum(0),harmed=(~good&status[:,None]).sum(0),
         cells=(conditional*g[:,:,None]).sum(0),yes=(v1*g).sum(0),no=(~v1*g).sum(0),
         early=early.sum(0),late=late.sum(0))


@lru_cache(512)
def rewards(t,s,v,mode,rule):
    rs=[merit(t,s,q,v,mode,rule)for q in periods(s)]
    return {k:sum(r[k]for r in rs)for k in rs[0]}


def fee(h,style):
    g=h['g'];buy=g>EPS
    if style=='all':return np.ones_like(g)
    if style in ('replicated','fresh','breakeven'):
        buy&=(g>h['previous'])&(h['ahead']>EPS)
        g=np.minimum(g,h['ahead'])
    if style in ('replicated','standing','breakeven'):buy&=h['f']>EPS
    if style=='breakeven':buy&=h['corrected']>=h['harmed']
    if style=='stable':buy&=(h['early']>EPS)&(h['late']>EPS)
    if style not in CONDITIONS:raise ValueError(style)
    return np.where(buy,g/(1.+np.sqrt(h['disp'])),0.)


def keep(h,d,shift,post):
    by=np.take_along_axis(h['cells'],d.T.clip(0).astype(int),axis=1).T
    signs=np.where(shift.mean(0)>0.,h['yes'],h['no'])
    if post=='cell':ok=by>EPS
    elif post=='sign':ok=signs>EPS
    elif post=='free':ok=True
    elif post=='broad':ok=(by>EPS)|(signs>EPS)
    elif post=='strict':ok=(by>EPS)&(signs>EPS)
    elif post=='hit':ok=d>0
    elif post=='special':ok=(d==3)|(d==4)
    elif post=='gain':ok=h['g']>EPS
    elif post=='none':ok=False
    elif post=='ambiguous':ok=d!=5
    else:raise KeyError(post)
    return ok&(d>=0)


@lru_cache(7)
def charges(t):return np.asarray([r['cost']for r in listed(t)[0]],int)


def permitted(t,v,g):
    return np.array([bool(assignment(t,r['j'],r['claim'],v)[0]or assignment(t,r['j'],r['claim'],v)[1])
                  or g=='coarse'for r in listed(t)[0]])


@lru_cache(320)
def scores(t,s,v,mode,rule,policy,pre,source):
    h=rewards(t,s,v,mode,rule)
    u=opportunity(t,s,v,mode,rule,source)[0]
    payment=fee(h,policy)*permitted(t,v,mode)
    price=charges(t).astype(float)
    # Never infer missing replies from the calendar or the corpus count.
    return (np.ones_like(u)if pre=='always'else u)*payment/price


def schedule(t,s,v,mode,rule,policy,pre,source,same,budget):
    z=base(t,s,source)
    idx=np.full(len(z['ix']),-1,int)
    if same is not None:
        paid=same['request'][0]
        return paid,paid>=0
    if t not in informative():return idx,idx>=0
    score=scores(t,s,v,mode,rule,policy,pre,source)
    if budget is None:
        choice=np.where(score.max(1)>EPS,score.argmax(1),-1)
        return choice,choice>=0
    receipt=budget['request'][0]
    ok=receipt>=0;cost=charges(t)
    legal=cost[receipt,None]==cost[None,:]
    paid=np.where(legal,score,0.)
    begin=paid.max(1)>EPS
    # Match invoices, allowing the alternative to retain without applying an unprofitable response.
    idx=np.where(ok,np.where(begin,paid.argmax(1),receipt),-1)
    assert np.array_equal(ok,idx>=0)and np.array_equal(cost[idx],cost[receipt])
    return idx,ok&begin


def apply(t,s,v=TYPED,mode=BASE,rule=METHOD,pre='free',policy=STYLE,source=BASIS,post=QUEST,
             same=None,budget=None,when='now',ablate=None):
    z=base(t,s,source)
    ids,deploy=schedule(t,s,v,mode,rule,policy,pre,source,same,budget)
    if not np.any(ids>=0):return absent(z)
    price,change=opportunity(t,s,v,mode,rule,source)
    responses=issued(t,s,v,ablate or mode,when)
    shifts=extract(responses,change)
    h=rewards(t,s,v,mode,rule)
    ok=keep(h,responses,shifts,post)
    rows=np.arange(len(ids));active=deploy&ok[rows,ids]
    seen=(ids>=0)&(responses[rows,ids]>=0)
    corr=np.where(active,shifts[:,rows,ids],0.)
    c=load_(t,s)['c'][ids]
    p=posterior_(z['p'],c,corr)
    if when=='hidden':p=z['p'].copy()
    def rep(a):return np.broadcast_to(a,z['pred'].shape).copy()
    item=dict(p=p,pred=posterior(z,p),step=np.max(abs(p-z['p']),axis=-1),observed=rep(seen),
               request=rep(ids),asked=rep(ids>=0))
    strict(z,item)
    return item
