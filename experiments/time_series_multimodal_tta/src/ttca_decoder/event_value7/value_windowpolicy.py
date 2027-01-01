"""Same dated document, same coordinates and price, with or without component supervision."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
    training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_backcast import absent,delivery,moved
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,infer,evaluate)
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_purchasestudy import TRIAL as STUDY
from value_stipulate import TRIAL as AUTOMATIC
from value_cardsheet import load as issues,MARK as TABLES
from value_casebook import resolve
from scipy.special import softmax,logit,expit
from itertools import product,chain
import value_cardsheet,value_assimilate,value_casebook,value_trials,value_actionloss
from value_validity import (HOUSE,CLOCK,UNITARY,MEASURES,FORWARD,STRIDE,FIRST,NEED,BASE,
       METRICS as raw_fields,prior,marker as document,lock as archive,load as risk,frames)
from value_pagefit import gain
from value_skills import logits
from value_purchases import weights,value,ENOUGH
import value_validity,value_pagefit,value_purchases
from value_windowreader import (DEST,EXCLUDE,open_,marker,BASIS)
from value_askwhen import questions,QUESTIONS,STYLE,ROLES,w
from value_voices import token_score,words
import value_windowreader,value_askwhen,value_voices
import re

TRIAL='windowpolicy'
ALL='best'
ASK='feedback'
SAME='same'
PLAIN='coarse_same'
SIMPLE='coarse'
ALWAYS='no_stop'
HOLD='hold'
MUTE='masked'
ALL_ARMS=(ALL,ASK,SAME,PLAIN,SIMPLE,ALWAYS,HOLD,MUTE,'catalogue','random','bare')


def preprice(h,p):
    a=h['ready']
    w=weights(p,h['prob'][a])
    score,q=value(h['brier'][a],h['net'][a],h['active'][a],w)
    fixed,g=value(h['brier'][a],h['net'][a],h['active'][a],np.ones_like(w))
    return np.sqrt(score*fixed),.5*(q+g)


def allowed(t,z):
    a=z['start']==z['times']
    return np.column_stack([a if r['axis']==FORWARD else np.ones_like(a)for r in issues(t)])


def rule(t,z,mode):
    bank=open_(t,BASE,mode)
    active,raw=preprice(bank,z['p'].mean(0))
    mask=allowed(t,z)
    if t not in informative():mask[:]=False
    score=np.where(mask,active,0.)
    forced=np.where(mask,raw,-np.inf)
    return score,forced


def order(price,force=False):
    top=price.max(1)
    return np.where(np.isfinite(top)&((top>0.)|force),price.argmax(1),-1)


def distribution(t,question):
    tag,text=w.decode(question)
    docs=issues(t)
    score=np.zeros(len(docs))
    if tag!='search':return score
    bag=[words(' '.join([*d['key'],*d['fields']]))for d in docs]
    literal=set(re.findall(r'\b(?:K[A-Z]{3}|[A-Z]{6})\b',text))
    a=token_score(bag,text)
    if literal:
        strong=np.array([bool(literal&set(' '.join(d['key']).split()))for d in docs])
        a[~strong]=0.
    if a.max()<=0:return score
    return a/a.max()


def ranked(t,z,prices,mode):
    if t not in questions():return np.full(len(z['ix']),-1,int)
    probs=z['p'].mean(0)
    action=np.zeros_like(prices)
    items=questions()[t]
    for j in range(probs.shape[1]):
        # Weight alternatives using only the probability assigned before search.
        attention=probs[:,j]*(1.-probs[:,j])
        for role in ROLES:
            group=items.get(str(j)+'/'+role)
            if not group:continue
            w0=distribution(t,group[mode])
            action+=attention[:,None]*w0[None,:]
    return order(action*prices)


def plan(t,z):
    p,f=rule(t,z,CLOCK)
    g,_=rule(t,z,UNITARY)
    top=order(p);coarse=order(g)
    actor=ranked(t,z,p,ASK)
    paths={ALL:top,ASK:actor,SAME:np.where(actor>=0,top,-1),PLAIN:actor,SIMPLE:coarse,
        ALWAYS:order(f,True),HOLD:actor,MUTE:actor}
    paths.update({r:ranked(t,z,p,r)for r in STYLE if r!=ASK})
    assert tuple(paths)==ALL_ARMS or set(paths)==set(ALL_ARMS)
    return paths


def deliver(t,s,z,route,mode,decline=True):
    h=open_(t,BASE,mode)
    d=open_(t,s,mode)
    ix=np.arange(len(route));ask=route>=0
    present=ask&d['active'][ix,route]
    delta=d['delta'][ix,route].copy()
    delta[~present]=0.
    if decline:
        # Check the very direction the current reply recommends against past realised returns.
        for j in np.unique(route[present]):
            g=h['delta'][:,j];on=h['active'][:,j]&np.any(g!=0.,axis=1)
            for c in range(g.shape[-1]):
                train=on&(g.argmax(1)==c)
                proposed=present&(route==j)&(delta.argmax(1)==c)
                if train.sum()<ENOUGH or h['brier'][train,j].sum()<=0 or h['net'][train,j].sum()<-EPSILON:
                    delta[proposed]=0.
    return delivery(z,route,ask,present,delta)


def spec(s):
    return dict(code=sha(Path(__file__)),returns=sha(marker(BASE)),readings=sha(marker(s)),
        software=[sha(Path(m.__file__))for m in (value_windowreader,value_askwhen,value_voices,
                 value_trials,value_purchases)],questions=sha(QUESTIONS),
        bounds=sha(snapshot(STUDY,s)),stage=s,seeds=list(SEEDS),seed=SEED,minimum=ENOUGH)


def suite(t,s):
    u=result(STUDY,t,s)
    out={a:pick(u,a)for a in (PRIOR,PRIMARY,'strict_agent')}
    z=origin(t,s,PRIMARY)
    paths=plan(t,z)
    file=DEST/s/(t+'_selections.json')
    cfg=dict(spec=spec(s),plans={k:v.tolist()for k,v in paths.items()})
    if file.exists():assert read(file)==cfg
    else:publish(file,cfg)
    for name in ALL_ARMS:
        method=UNITARY if name in (PLAIN,SIMPLE)else EXCLUDE if name==MUTE else CLOCK
        out[name]=deliver(t,s,z,paths[name],method,name!=HOLD)
    out['coarse_auto']=deliver(t,s,z,paths[ALL],UNITARY)
    out['coarse_unguarded']=deliver(t,s,z,paths[ALL],UNITARY,False)
    out['auto_unguarded']=deliver(t,s,z,paths[ALL],CLOCK,False)
    out['forced_unchecked']=deliver(t,s,z,paths[ALWAYS],CLOCK,False)
    for a,b in ((ASK,PLAIN),(ASK,MUTE),(ALL,'coarse_auto')):
        for k in ['request','observed','asked']:np.testing.assert_array_equal(out[a][k],out[b][k])
    return out


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);s=p.parse_args().stage
    freeze(TRIAL,s,spec(s),suite,False)
    if s==CLOSE:review_calibration(TRIAL)
