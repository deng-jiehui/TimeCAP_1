"""Ask for a *challenge* to the issued decision, not a second general forecast.

Two disjoint, affirmative responses are learned from actual dated releases. Estimate
the earlier outcome rates with each response alone. A check can act only on a conflict
between a current forecast and the corresponding historical envelope. Neither absence nor a
co-occurrence is an exception. These are shrinkage devices, not post-selection coverage guarantees.
"""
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

HOME=SECOND/'boundaries'
TYPES_=(INTENT,'structural','misled','stat','auto','drop','plain_first','reverse_first',TYPED,
        AUTOMATIC,'local','single')
WIDTH=1.96
WIDTHS=(0.,1.,WIDTH)
NAME='dual'
DIRECT='direct'
OPPOSE='opposite'
MERGED=('union','occurrence')
LAWS=('dual','consistent','both','either','no_pair')
MODE='ordered'
MODES=(MODE,'first','defend','contest','all')
PREFERENCE='opportunity'
BEFORE=(PREFERENCE,'magnitude','uncertainty','width','always')
AMOUNT=3
FLOOR=1.e-7


def limits_(g,n,width):
    # Wilson endpoints used for shrinkage, not sequential confidence statements.
    n=np.asarray(n,float);u=np.maximum(1.,n)
    p=g/u;a=width**2
    m=(p+a/(2.*u))/(1.+a/u)
    h=width*np.sqrt(p*(1.-p)/u+a/(4.*u**2))/(1.+a/u)
    return np.where(n>0.,np.maximum(m-h,0.),0.),np.where(n>0.,np.minimum(m+h,1.),1.)


def status(d):
    return np.where(d<0,-1,np.select([(d==1)|(d==2),(d==3)|(d==4),d==5],[1,2,3],0))


@lru_cache(128)
def earlier(t,s):
    h,z=history(t,s)
    r=load_(t,s)
    return h,z,r['c'],np.eye(h['p'].shape[-1])[h['y']][:,r['c']]


def groups(d):
    state_=status(d)
    return np.stack([state_==j for j in (1,2,3,0)],axis=-1)


def logbook(d,y,p):
    states=groups(d);n=states.sum(0)
    events=(states*y[:,:,None]).sum(0)
    expected_=(states*p[:,:,None]).sum(0)
    return dict(n=n,hits=events,expected=expected_)


def lossless(h,z,d):
    n,m=d.shape;ok=d>=0
    expr=groups(d).reshape(n,-1).astype(float)
    coeff=regress(h['context'],expr,np.repeat(ok,4,axis=1))
    raw=(controls(z)@coeff.T).reshape(len(z['ix']),m,4)
    mean=groups(d).sum(0)/np.maximum(1.,ok.sum(0)[:,None])
    return adjust(raw,mean[None])


def interval(m,width=WIDTH,law=NAME):
    n=m['n'];hit=m['hits']
    low,high=limits_(hit,n,width)
    a=low[:,0];b=high[:,1]
    enough=np.min(n[:,:2],1)>=AMOUNT
    if law=='dual':active=enough&(a>b)
    elif law=='both':active=enough&((hit[:,0]/n[:,0].clip(min=1))>(hit[:,1]/n[:,1].clip(min=1)))
    elif law=='consistent':
        active=enough&(a>b)&(hit[:,0]>=m['expected'][:,0])&(hit[:,1]<=m['expected'][:,1])
    elif law=='either':active=np.max(n[:,:2],1)>=AMOUNT
    elif law=='no_pair':
        rem=m['expected'][:,0]/np.maximum(n[:,0],1)
        active=enough&(a>rem)
    else:raise KeyError(law)
    return a,b,active


def policies(t,s,v):
    h,z,c,y=earlier(t,s)
    raw=reactions(t,v,BASE)[h['ix']]
    return logbook(raw,y,h['p'][:,c])|dict(mu=lossless(h,z,raw),availability=(raw>=0).mean(0))


def mark(s):return HOME/s/'complete.json'


def config(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),program=sha(BALLOT),
          origin=sha(literature(s)),writers=list(TYPES_),phase=s,scales=list(WIDTHS),reg=AMOUNT,
          dependencies=[sha(Path(m.__file__))for m in (value_clausebook,value_subtype,value_counsel)])


def make(s):
    tic=monotonic();f=mark(s);cfg=config(s)
    if f.exists():
        for t in TASKS:learned(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={};overview=[]
    for t in TASKS:
        q=f.parent/(t+'.json');p=q.with_suffix('.npz')
        if not q.exists():
            start=monotonic();h,z,c,y=earlier(t,s)
            columns=dict(ix=z['ix'],ids=z['ids'],c=c);audit=[]
            if t in informative():
                results=[policies(t,s,v)for v in TYPES_]
                for k in results[0]:columns[k]=np.stack([r[k]for r in results])
                for v,r in zip(TYPES_,results,strict=True):
                    lo,hi,active=interval(r)
                    for j in range(len(c)):
                        row=listed(t)[0][j]
                        a,b=r['n'][j,:2]
                        audit.append(dict(task=t,writer=v,j=j,issuer=row['issuer'],claim=int(c[j]),left=int(a),right=int(b),
                              yes=r['hits'][j,0],no=r['hits'][j,1],lower=lo[j],upper=hi[j],selected=int(active[j])))
            if not p.exists():save_npz(p,**columns)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k,v in columns.items():np.testing.assert_equal(src[k],v)
            publish(q,dict(cfg=cfg,hash=sha(p),audit=audit,seconds=monotonic()-start,utc=utc()))
        d=read(q);assert d['cfg']==cfg and d['hash']==sha(p)
        overview.extend(d['audit']);files[t]=sha(q)
    publish(f,dict(cfg=cfg,files=files,report=table(f.with_suffix('.csv'),overview),seconds=monotonic()-tic,utc=utc()))
    print(utc(),s,Counter(i['writer']for i in overview if i['selected']))


@lru_cache(21)
def learned(t,s):
    r=mark(s);q=r.parent/(t+'.json');p=q.with_suffix('.npz');a=read(q);f=read(r)
    assert a['cfg']==f['cfg']==config(s)and a['hash']==sha(p)and f['files'][t]==sha(q)
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    np.testing.assert_array_equal(d['ids'],state(t,s)['ids'])
    return d


def material(t,s,v):
    x=learned(t,s);i=TYPES_.index(v)
    return {k:x[k][i]for k in ('n','hits','expected','availability','mu')}


def correction(p,low,high,side):
    actual=logit(p.clip(FLOOR,1.-FLOOR))
    direct=(logit(low.clip(FLOOR,1.-FLOOR))-actual).clip(0.,BOUND)
    fail=(logit(high.clip(FLOOR,1.-FLOOR))-actual).clip(-BOUND,0.)
    if side==DIRECT:fail*=0.
    elif side==OPPOSE:direct*=0.
    elif side!='two':raise KeyError(side)
    return direct,fail


def advantage(z,c,d):
    # Only a change to a preferable alternative over today's actual winner counts.
    p=z['p'][:,:,None,:];q=posterior_(p,c,d)
    values=z['off'][:,:,None,:]+z['slope'][:,:,None,:]*q
    baseline=np.take_along_axis(values,z['pred'][:,:,None,None],axis=-1)[...,0]
    return (values.max(-1)-baseline).mean(0)


def quote(z,c,m,law=NAME,width=WIDTH,side='two',pre=PREFERENCE):
    lo,hi,legal=interval(m,width,law)
    p=z['p'][:,:,c];a,b=correction(p,lo,hi,side)
    u=m['mu'][:,:,0];v=m['mu'][:,:,1]
    if pre==PREFERENCE:profit=u*advantage(z,c,a)+v*advantage(z,c,b)
    elif pre=='magnitude':profit=u*abs(a).mean(0)+v*abs(b).mean(0)
    elif pre=='uncertainty':profit=np.mean(p*(1.-p),axis=0)*np.maximum(0.,lo-hi)
    elif pre=='width':profit=np.broadcast_to(np.maximum(0.,lo-hi),u.shape)
    elif pre=='always':profit=np.ones_like(u)
    else:raise KeyError(pre)
    return a,b,profit*legal*m['availability'],legal


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=DEPLOY)
    for s in p.parse_args().stages:make(s)
