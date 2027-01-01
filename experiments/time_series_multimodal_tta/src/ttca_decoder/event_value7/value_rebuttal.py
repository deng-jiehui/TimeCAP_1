"""Apply only an explicit learned exception to a challenged decision. No measured response during selection."""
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

from value_renewed import TRIAL as LATEST,components
from scipy.special import expit,logit
import value_renewed

from value_boundaries import (HOME,TYPES_,WIDTH,WIDTHS,NAME,DIRECT,OPPOSE,MERGED,LAWS,MODE,MODES,
    PREFERENCE,BEFORE,AMOUNT,FLOOR,limits_,status,groups,logbook,lossless,interval,policies,learned,
    mark as rates,material,correction,advantage,quote)
import value_boundaries

TRIAL='rebuttal'
WALLET=HOME/'payments'
STYLE_=OPPOSE
REFERENCE='agent'
AUTO=('global','local','stat','structural','misled','drop','auto','single','taught')
EXTRA=('initial','global','agent','routine','calendar','complete')
VERSIONS=('now','hidden','past','direct','cooccur','strict','only_support','union','reversed')


@lru_cache(280)
def primary(t,s,v,law,width,side,pre,source):
    z=base(t,s,source);m=material(t,s,v);c=learned(t,s)['c']
    x,y,score,allowed=quote(z,c,m,law,width,side,pre)
    return x,y,score/charges(t)[None],allowed


def select(t,s,v,law,width,side,pre,source,locked,paid):
    a,b,priority,legal=primary(t,s,v,law,width,side,pre,source)
    if locked is not None:
        ids=locked['request'][0]
        return ids,(ids>=0)&legal[ids]
    if paid is None:
        ids=np.where(priority.max(1)>EPS,priority.argmax(1),-1)
        return ids,ids>=0
    dates=paid['request'][0];ok=dates>=0
    expense=charges(t)
    aligned=np.where(expense[None]==expense[dates,None],priority,0.)
    supported=aligned.max(1)>EPS
    ids=np.where(ok,np.where(supported,aligned.argmax(1),dates),-1)
    assert np.array_equal(expense[ids],expense[dates])
    return ids,supported&ok


def responses(t,s,v,version):
    past='past'if version=='past'else'now'
    mode='strict'if version=='strict'else BASE
    return status(answers(t,s,v,mode,past))


def handle(u,side):
    if side=='now'or side in ('past','strict'):return u
    if side=='hidden':return np.where(u>=0,0,-1)
    if side=='cooccur':return np.where(u==3,2,u)
    if side=='only_support':return np.where(u==2,0,u)
    if side=='direct':return np.where(u==1,2,0)
    if side=='union':return np.where(u>0,2,u)
    if side=='reversed':return np.select([u==1,u==2],[2,1],u)
    raise ValueError(side)


def act(t,s,v=INTENT,law=NAME,width=WIDTH,side=STYLE_,pre=PREFERENCE,
          source=BASIS,version='now',locked=None,paid=None):
    z=base(t,s,source)
    if t not in informative():return absent(z)
    ids,use=select(t,s,v,law,width,side,pre,source,locked,paid)
    if not np.any(ids>=0):return absent(z)
    a,b,_,legal=primary(t,s,v,law,width,side,pre,source)
    i=np.arange(len(ids));label=learned(t,s)['c'][ids]
    u=responses(t,s,v,version)[i,ids];seen=(ids>=0)&(u>=0)
    switch=handle(u,version)
    change=np.select([(switch==1)[None],(switch==2)[None]],[a[:,i,ids],b[:,i,ids]],0.)
    p=posterior_(z['p'],label,np.where(seen&use,change,0.))
    def rep(x):return np.broadcast_to(x,z['pred'].shape).copy()
    r=dict(p=p,pred=posterior(z,p),step=np.max(abs(p-z['p']),-1),asked=rep(ids>=0),
           request=rep(ids),observed=rep(seen))
    strict(z,r)
    return r


def design():
    yield REFERENCE,{}
    for v in TYPES_:
        if v!=INTENT:yield v,dict(v=v)
    for v in AUTO:
        yield 'equal_'+v,dict(v=v,match='cost')
        yield 'same_'+v,dict(v=v,match='exact')
    for v in ('now','past','strict','hidden','reversed','only_support','cooccur','union','direct'):
        if v=='now':continue
        yield v,dict(version=v)
    for q in BEFORE:
        if q!=PREFERENCE:yield 'pre_'+q,dict(pre=q)
    for q in LAWS:
        if q!=NAME:yield 'law_'+q,dict(law=q)
    for q in WIDTHS:
        if q==WIDTH:continue
        yield 'width'+str(int(q)),dict(width=q)
    for v in (INTENT,AUTOMATIC):
        for side in ('two',DIRECT):
            yield v+'_'+side,dict(v=v,side=side)
        yield v+'_all',dict(v=v,pre='always')
        yield v+'_magnitude',dict(v=v,pre='magnitude')
    yield 'no_calendar',dict(source='complete')
    yield 'minimal',dict(source='routine')


def suite(t,s):
    history_=result(LATEST,t,s)
    out={('previous_'+k if k in ('initial','agent','global')else k):pick(history_,k)for k in EXTRA}
    for arm,kwargs in design():
        match=kwargs.pop('match',None)
        if match:kwargs['locked'if match=='exact'else'paid']=out[REFERENCE]
        assert arm not in out
        out[arm]=act(t,s,**kwargs)
        if match:
            x,y=[out[k]['request'][0]for k in (arm,REFERENCE)]
            assert np.array_equal(x>=0,y>=0)and np.array_equal(charges(t)[x],charges(t)[y])
            if match=='exact':np.testing.assert_array_equal(x,y)
    for arm in ('only_support','hidden'):
        for field in ('p','pred'):np.testing.assert_array_equal(out['calendar'][field],out[arm][field])
    return out


def parameters(s):
    return dict(code=sha(Path(__file__)),conditions=sha(rates(s)),subject=sha(BALLOT),prior=sha(snapshot(LATEST,s)),
        controls=[[a,b]for a,b in design()],stage=s,writer=INTENT,side=STYLE_,gate=NAME,estimator=WIDTH,
        seed=SEED,seeds=list(SEEDS),fees=PREFERENCE,scope=BASIS)


def audit(s):
    f=WALLET/s/'review.json';src=sha(snapshot(TRIAL,s))
    if f.exists():
        r=read(f);assert r['source']==src
        if r['size']:assert r['log']==sha(f.with_suffix('.csv'))
        return
    tic=monotonic();rows=[]
    for t in TASKS:
        if t not in informative():continue
        z=base(t,s);d=result(TRIAL,t,s);u=listed(t)[0]
        for arm,kw in design():
            v=kw.get('v',INTENT);version=kw.get('version','now')
            p=pick(d,arm);req=p['request'][0];states=responses(t,s,v,version)
            at=load_(t,s)['old'if version=='past'else'ix']
            for i in np.flatnonzero(req>=0):
                j=req[i];row=u[j];idx=row['j'];rec=collection(t)[idx];flag=states[i,j]
                a,b=assignment(t,idx,row['claim'],v)if v in FACETS else programs()[t][v][j]
                stamp=rec['at'][at[i]];token=rec['refs'][at[i]]
                if flag>=0:assert 0<stamp<z['times'][i]and token
                rows.append(dict(arm=arm,writer=v,task=t,i=i,id=z['ids'][i],j=j,source=idx,cost=row['cost'],
                    at=stamp,cut=z['times'][i],hash=token,issuer=row['issuer'],claim=row['claim'],
                    status=int(flag),changed=int(p['step'][:,i].max()>0.),
                    support=';'.join(rec['vocab'][k]for k in a),against=';'.join(rec['vocab'][k]for k in b)))
    publish(f,dict(source=src,log=table(f.with_suffix('.csv'),rows)if rows else None,
                   size=len(rows),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);s=p.parse_args().stage
    freeze(TRIAL,s,parameters(s),suite,False);audit(s)
    if s=='cal':review_calibration(TRIAL)
