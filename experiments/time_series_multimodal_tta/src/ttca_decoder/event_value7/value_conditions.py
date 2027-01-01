"""Paid contrast-specific actions. No unseen field or issue availability can enter a decision."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,BULLETIN,CONTRACT,CALENDAR,
   AXES,SMOOTH,EPS,CAP,MEAN,MARGINAL,MINIMUM,matrix,partitions,proportions,move,
   load,mark as indexed,signal,fit)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_data import fixed
from value_casebook import CONTRACT as RULES,frequency
from value_assimilate import limit
import re,value_partition,value_seek,value_casebook
from value_outline import (HOME,STAGE,PROMPTS,TABLE,THEMES,BRIEFS,PRIOR,PAPERS,CONTEXT,SUBJECTS,ADVICE,
            keys,title,combined,describe,advice,shortlist,samples,FORMAT,ask,tag,jobs,parse,direct)
from value_precursor import vi,query as vectorize,storage,signature,META,DB,Vectors,sqlite3,closing
from value_voices import heading as oldheading,words as oldwords
from value_witnesses import entries as oldentries
from value_speechbank import TOKEN,BLOCK
import value_outline,value_precursor,value_voices
from value_earmarks import (EXTRA,MODES,RESOLUTION,labels,issued,tokens,joined,Search,
        docs,texts,publish_,match_literal,overlap,receipt)
import value_earmarks
from value_inspection import (INFO,FORECAST,HISTORY,TRAIN,BATCH,POS,FIRST,NARROW,BROADER,
    ALPHA,ARTIFICIAL,VARIATIONS,paid,rewards)
import value_inspection
from value_recontact import (PAPER,WRITTEN,FINAL,OPTIONS,NAMES,REFERENCE,LIMITED,POLICY,
        OUTSIDE,TERMS,responses,proposals)
from value_swap import base, CALENDAR as STRONG
from value_stipulate import TRIAL as AUTOMATIC
import value_recontact,value_swap,value_stipulate

BACKGROUND='routine'
RECIPE='both'
WINDOW=4
GROUP=16
SCHEDULE='decision'
SHIFT='preserve'
SURFACE='reader'
AGENCY=OPTIONS+MODES
BASELINES=('learned','simple','stable','utility','class','trend','first','last')
MATCHES=AGENCY+BASELINES
SEARCH='single'
RATE='budget'
ALTERNATE=('wider','literal','anchor','topic','priority','uniform')
ACTIONS=PAPER/'actions'
TAX=1.e-10
WEIGHT=.5
PRICE='counter'


def responses_(t,v):return responses()[t]if v in OPTIONS else issued()[t]


@lru_cache(128)
def availability(t):
    rows=labels(t)
    groups=np.array([r['source']for r in rows])
    price=np.array([r['expense']for r in rows])
    assert np.all(price>=1)
    return groups,price


def classification(t,mode):
    r=rewards(t,mode)
    return r['class_gain']/np.sqrt(1.+r['fix']+r['harm'])


def lookup(t,v,k,a):
    return responses_(t,v)[tag(a,k)][v]


def words_(t,p,r,choice=RECIPE):
    """Scope the open prompt before ranking candidate values. No access to current text."""
    if p['status']!='search' or not p['results']or not p['sources']:return []
    groups,_=availability(t)
    matches=p['results']
    if choice=='literal':return matches[:1]
    if choice=='wider':return matches[:GROUP]
    if choice=='topic':return np.flatnonzero(groups==p['sources'][0]).tolist()
    if choice=='anchor':return np.flatnonzero(groups==groups[matches[0]]).tolist()
    if choice=='priority':
        return [i for i in matches if groups[i]==p['sources'][0]][:WINDOW]
    if choice=='uniform':return matches[:WINDOW]
    assert choice==RECIPE
    return matches[:WINDOW]


def grade(t,v,space):
    r=rewards(t,space);d=load(t,HISTORY)[1]
    q=r['credit']
    if v=='simple':return r['margin']*r['valid']
    if v=='first':return np.abs(r['suggest'])*r['valid']
    if v=='last':return np.abs(d[space+'_by_score'][-1])*r['valid']
    if v=='class':return np.maximum(0.,classification(t,space))*r['valid']
    if v=='trend':return r['brier']*r['valid']
    if v=='stable':return q*(r['class_gain']>=0)
    if v=='utility':return q*np.maximum(0.,classification(t,space))
    return q


@lru_cache(512)
def select(t,v,choice=RECIPE,space=MEAN,require='honest'):
    rows=labels(t)
    r=rewards(t,space);q=grade(t,v,space)
    # No-filter arm still needs a historically observed field to fit a reader.
    if require=='forced':q=np.abs(r['suggest'])*(r['n']>=MINIMUM)
    elif require=='corrected':q=q*(r['class_gain']>=0)
    elif require=='improves':q=q*(r['class_gain']>0)
    elif require!='honest':raise KeyError(require)
    programs=[]
    for a in range(len(keys(t))):
        def purchase(js,discount=False):
            if not len(js):return
            score=q[js,a]
            scale=1./np.sqrt(np.arange(1,len(js)+1))if discount else 1.
            order=np.argsort(-(score*scale),kind='stable')
            j=int(js[int(order[0])])
            if q[j,a]>0:
                programs.append((a,j))
        if v in AGENCY:
            for case in SUBJECTS:
                p=lookup(t,v,case,a)
                purchase(words_(t,p,rows,choice),choice in (RECIPE,'wider','priority'))
        else:
            assert v in BASELINES
            purchase(np.arange(len(rows)))
            # Extra opportunity for a different source, matching the two proposed subjects.
            group,_=availability(t)
            if programs and programs[-1][0]==a:
                js=np.flatnonzero(group!=group[programs[-1][1]])
                purchase(js)
    return tuple(dict.fromkeys(programs))


@lru_cache(128)
def sign_credit(t,space=MEAN):
    d=load(t,FORECAST)[1];z=state(t,FORECAST);p=z['p'].mean(0);y=training(t)[z['ix']]
    n=len(d['at']);x=d[space][n:]
    true=np.eye(p.shape[-1])[y];base_=(true-p)[:,None,:]
    prob=base_**2
    out=defaultdict(list)
    for a in range(len(keys(t))):
        local=defaultdict(list)
        for b in range(0,x.shape[1],BATCH):
            js=np.arange(b,min(x.shape[1],b+BATCH))
            step=x[:,js]*d[space+'_gain'][None,js,a]
            q=move(p[:,None,:],a,step)
            gain=(.5*(prob-(true[:,None,:]-q)**2)).sum(-1)
            for s in (-1,1):
                local[s].append(np.sum(np.where(step*s>0.,gain,0.),0))
        for k,bins in local.items():out[k].append(np.concatenate(bins))
    return {k:np.stack(v,axis=1)for k,v in out.items()}


def price(t,j):return availability(t)[1][j]


def value(z,axis,step):
    # Relative to the current best class, measure how much the utility leader could change.
    q=move(z['p'],axis,step)
    g=z['off']+z['slope']*q
    return (g.max(-1)-np.take_along_axis(g,z['pred'][...,None],-1)[...,0]).mean(0)


@lru_cache(1024)
def opportunities(t,s,axis,j,space,prior):
    z=base(t,s,prior);_,d=load(t,s);n=len(d['at']);ok=d['visible'][:n,j]
    shift=d[space][:n,j][ok]*d[space+'_gain'][j,axis]
    p,counts=np.unique(shift.round(2),return_counts=True)
    # Equal-frequency bins determined strictly from earlier issues; no peek at a current value.
    if len(p)>GROUP:
        p=np.quantile(shift,(np.arange(GROUP)+.5)/GROUP);counts=np.full(GROUP,len(shift)/GROUP)
    gain=np.zeros(len(z['ids']))
    for w,m in zip(p,counts,strict=True):gain+=m*value(z,axis,w)/n
    q,mass=proportions(z['p'])
    chance=(mass[:,:,axis]*q[:,:,axis]*(1.-q[:,:,axis])).mean(0)
    return gain,chance


def quote(t,s,axis,j,space,opportunity,prior,require,price_control):
    r=rewards(t,space)
    amount=r['credit'][j,axis]if require!='forced'else abs(r['suggest'][j,axis])
    g,c=opportunities(t,s,axis,j,space,prior)
    if opportunity=='decision':score=g
    elif opportunity=='soft':score=c
    elif opportunity=='always':score=np.ones_like(g)
    elif opportunity=='unusual':score=c*g
    else:raise ValueError(opportunity)
    bill=int(price(t,j))
    return amount*score/(bill**WEIGHT if price_control=='fields'else 1.)


def compile_(t,s,v,prior=BACKGROUND,space=MEAN,choice=RECIPE,opportunity=SCHEDULE,require='honest',
             price_control=PRICE):
    plan=select(t,v,choice,space,require)
    gains=[quote(t,s,a,j,space,opportunity,prior,require,price_control)for a,j in plan]
    matrix_=np.array(gains).T if gains else np.zeros((len(state(t,s)['ids']),0))
    return plan,matrix_


def decision(t,s,agent,choice=RECIPE,space=MEAN,prior=BACKGROUND,opportunity=SCHEDULE,require='honest',
             price_control=PRICE,locked=None):
    if locked is not None:return locked
    plan,g=compile_(t,s,agent,prior,space,choice,opportunity,require,price_control)
    n=len(g)
    a=np.full(n,-1);j=a.copy();use=np.zeros(n,bool);benefit=np.zeros(n)
    if len(plan):
        m=g.argmax(1);benefit=g[np.arange(n),m]
        use=benefit>TAX
        a[use],j[use]=np.asarray(plan)[m[use]].T
    return dict(axis=a,j=j,apply=use,forecast=benefit)


def anchor(t,s,locked,v,space,prior,kind,choice=RECIPE):
    # The same date, same charged number of fields, and (optionally) identical subquestion or publisher.
    # A learned non-language controller may keep the original; failed matches are still charged.
    prior_plan=locked['j']
    a=locked['axis'].copy();j=prior_plan.copy()
    k=j>=0
    benefit=np.zeros(len(k));groups,expenses=availability(t)
    for axis in np.unique(a[k]):
        g=grade(t,v,space)[:,axis] if v in BASELINES else rewards(t,space)['credit'][:,axis]
        if v in AGENCY:
            menu=select(t,v,choice,space)
            g=g*np.isin(np.arange(len(g)),[p for b,p in menu if b==axis])
        for src in np.unique(prior_plan[(a==axis)&k]):
            ix=(prior_plan==src)&(a==axis)
            compatible=(groups==groups[src])if kind=='publisher'else (expenses==expenses[src])
            if kind=='field':compatible&=(np.arange(len(g))==src)
            z=np.where(compatible,g,0.)
            if z.max()>0.:
                j[ix]=z.argmax();benefit[ix]=z.max()
    assert np.array_equal(expenses[j[k]],expenses[prior_plan[k]])
    return dict(axis=a,j=j,apply=benefit>0.,forecast=benefit)


def apply(t,s,order,prior=BACKGROUND,space=MEAN,response='today',filter_=SHIFT,scale=1.):
    z=base(t,s,prior)
    a=order['axis'];j=order['j'];live=j>=0
    if not live.any():return absent(z)
    _,d=load(t,s);i=np.arange(len(j));n=len(d['at'])
    past=response=='past'
    cols=('past'if space==MEAN else'previous_raw')if past else space
    x=d[cols][i if past else i+n,j]
    seen=live&(d['was'][i,j]if past else d['visible'][i+n,j])
    effective=order['apply']&seen
    d0=x*d[space+'_gain'][j,a]
    if response=='reverse':d0=-d0
    if response in ('hidden','budget_only'):d0*=0.
    if filter_=='preserve':
        credit=sign_credit(t,space)
        supported=np.where(d0>0.,credit[1][j,a],credit[-1][j,a])>0.
        effective&=supported
    elif filter_!='all':raise KeyError(filter_)
    step=np.where(effective,d0*scale,0.)
    p=move(z['p'],a[None,:],step)
    def broad(v):return np.broadcast_to(v,z['pred'].shape).copy()
    # Uniquely identify the subquestion and the field, including when asked but unanswered.
    count=len(keys(t));receipt=np.where(live,j*count+a,-1)
    item=dict(p=p,pred=posterior(z,p),asked=broad(live),observed=broad(seen),request=broad(receipt),
              step=np.max(abs(p-z['p']),axis=-1))
    strict(z,item)
    return item
