"""Action payoffs learned on previously unseen, settled queries. Keep suppression separate from acquisition."""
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
from value_byline import HOME as SHELF
from value_bench import (GRADED,key_,codes,ratings,READINGS,VARS,reports,retrieved,AUTO,PROPOSALS,
              cfg as reader)
from value_repoll import benchmark,INCUMBENTS
from value_backcast import delivery,moved
from scipy.special import softmax
import value_bench,value_finder,value_repoll
from value_readback import (PATH,PHASES,SMOOTH,MIN_OLD,MAIN,WAYS,PROBES,channels,
             organize,prior_values,coordinates,effect,propose,tag,get)
from value_check import brier
from value_assimilate import limit
import value_readback

EARLIER=PHASES[0]
BODY,TITLE=READINGS
HOME=PATH/'feedback'
SCORE='proper'
NONE=0.
RADIUS=.25
CROSS=.2
FLOOR=1.e-9
AIMS=(SCORE,'fixes','precision','randomized','cost')
NEIGHBORS=('nearby','global','aligned')
PREFERENCE='nearby'
PROMPT='chosen'
REPLY='evidence'
PANEL=('conditional','signed','ordinal','direct','presence','randomized')


def utility(z,p,y):
    k=p.shape[-1]
    prev=z['p']
    delta=(brier(prev,y)-brier(p,y)).mean(0)
    labels=posterior(z,p)
    fix=(labels==y).astype(float)-(z['pred']==y).astype(float)
    return delta,fix.mean(0)


def reply(z,d,key):
    a=d[key];p=z['p'].mean(0)
    move=moved(p[:,None,:],a)-p[:,None,:]
    k=p.shape[-1]
    # Cues observed after the query. Neither a vote nor a probability is allowed into pre-query choice.
    quality=np.nan_to_num(d['read'][...,-2:].sum(-1),nan=1.)
    category=np.argmax(move,-1)
    active=np.eye(k)[category]
    return np.concatenate((active,quality[...,None],np.tanh(8.*move)),axis=-1)


def distance(q,p):
    return np.maximum(0.,(q*q).sum(1)[:,None]+(p*p).sum(1)[None]-2.*(q@p.T))


def contexts(z):
    q=z['p'].mean(0)
    c=np.eye(q.shape[1])[vote(z['pred'],q.shape[1])]
    return q,c


def compare(a,b,rule):
    if rule=='global':return np.ones((len(a[0]),len(b[0])))
    base=np.exp(-.5*distance(a[0],b[0])/RADIUS**2)
    if rule=='aligned':return base*(a[1]@b[1].T)
    assert rule=='nearby'
    return (CROSS+(1.-CROSS)*base)*(CROSS+(1.-CROSS)*(a[1]@b[1].T))


def payoffs(z,d,key,y):
    packs=[]
    for j in range(d['observed'].shape[1]):
        q=moved(z['p'],d[key][:,j])
        packs.append(utility(z,q,y))
    g,f=(np.stack(v,axis=1)for v in zip(*packs))
    valid=d['observed']
    assert np.all(g[~valid]==0.)and np.all(f[~valid]==0.)
    return g,f


def records_(t,s,v,key,opener=get):
    r=state(t,EARLIER)
    at=limit(t,s);eligible=r['end']<at
    assert eligible.any()
    z={k:(q[:,eligible]if k in ('p','pred','off','slope')else q[eligible])
       for k,q in r.items()if k in ('p','pred','off','slope','ids','times','end','ix')}
    # The fit reader was trained solely on 'early'. Its realized rewards remain out of its fitting history.
    earlier=opener(t,EARLIER,v)
    d={k:earlier[k][eligible]for k in ('read','observed','status','cost',key)}
    y=training(t)[z['ix']]
    g,f=payoffs(z,d,key,y)
    return dict(estimate=contexts(z),answer=reply(z,d,key),gain=g,hard=f,
            seen=d['observed'],cost=d['cost'],valid=d['status']=='search',end=z['end'],ids=z['ids'])


@lru_cache(198)
def past(t,s,v,key):return records_(t,s,v,key)


def rate(pay,w,idx=None):
    totals=w.sum(-1)
    if idx is None:return w@pay/np.maximum(totals[:,None],1.)
    return np.einsum('ij,ji->i',w,pay[:,idx])/np.maximum(totals,1.)


def measure(r,aim=SCORE):
    if aim==SCORE:return r['gain']
    if aim=='fixes':return r['hard']
    if aim=='precision':return r['gain']/(np.std(r['gain'],axis=0)+FLOOR)
    if aim=='randomized':return r['gain'][np.random.default_rng(SEED).permutation(len(r['gain']))]
    if aim=='cost':return r['gain']/np.maximum(1.,r['cost'])
    raise KeyError(aim)


def estimate(r,z,aim=SCORE,scope=PREFERENCE):
    # z is restricted to prior predictions. No publication, lookup success or price is in this function.
    x=compare(contexts(z),r['estimate'],scope)
    return rate(measure(r,aim),x),x


def order(prices,names,arms,threshold=True):
    choices=[names.index(key)for key in arms]
    j=np.array(choices)[prices[:,choices].argmax(1)]
    price=prices[np.arange(len(j)),j]
    if threshold:return np.where(price>FLOOR,j,-1)
    return j


def retain(r,w,idx,replies,kind,aim):
    # Training outcomes of past reads. Current-day information restricted to a single *purchased* report.
    if kind=='all':return np.ones(len(idx),bool)
    if kind=='none':return np.zeros(len(idx),bool)
    previous=r['answer'][:,idx].swapaxes(0,1)
    kernel=np.exp(-.5*np.sum((replies[:,None]-previous)**2,-1))
    if kind=='evidence':relevance=kernel*w
    elif kind=='response':relevance=kernel
    elif kind=='always_alike':relevance=w
    else:raise KeyError(kind)
    value=rate(measure(r,aim),relevance,idx)
    return value>FLOOR


def plan(z,r,arms,scope=PREFERENCE,aim=SCORE,trigger=True,names=VARS):
    prices,w=estimate(r,z,aim,scope)
    return order(prices,names,arms,trigger),w


def use(z,d,r,plan_,key=MAIN+'_now',post=REPLY,aim=SCORE,control='now',factor=1.):
    idx,w=plan_
    asked=idx>=0
    row=np.arange(len(idx))
    # Selection can be invalid even when the underlying answer would have had zero pay-off.
    selected=np.maximum(0,idx)
    valid=asked&(d['status'][row,selected]=='search')
    seen=valid&d['observed'][row,selected]
    delta=np.zeros((len(idx),z['p'].shape[-1]))
    if seen.any():
        a=selected[seen];l=row[seen]
        sample={k:d[k][l,a][:,None]for k in (key,'read')}
        h=reply(dict(p=z['p'][:,l]),sample,key)[:,0]
        keep=retain(r,w[seen],a,h,post,aim)
        key2=key if control=='now'else MAIN+'_past'
        delta[l[keep]]=factor*d[key2][l[keep],a[keep]]
    return delivery(z,np.where(valid,idx,-1),asked,seen,delta)


def summarize(t,s,v):
    r=past(t,s,v,MAIN+'_now');z=state(t,EARLIER)
    d=get(t,EARLIER,v);valid=z['end']<limit(t,s)
    for i,q in enumerate(VARS):
        same=[int(np.sum(((d['receipt'][:,i]==d['receipt'][:,j])&d['observed'][:,i])[valid]))
               for j in range(len(AUTO))]
        seen=r['seen'][:,i]
        miss=np.sum(r['valid'][:,i]&~seen)
        gain=r['gain'][:,i];hard=r['hard'][:,i]
        p=d['read'][valid,i]
        unknown=np.nanmean(p[seen,-2:].sum(1))if seen.any()else 0.
        yield dict(task=t,stage=s,view=v,query=q,n=len(gain),invalid=int((~r['valid'][:,i]).sum()),
              hits=int(seen.sum()),no_hit=int(miss),cost=int(r['cost'][:,i].sum()),
              same_query=same[0],same_summary=same[1],avg_proxy_or_unknown=unknown,
              gain=gain.mean(),gain_sum=gain.sum(),better=int((gain>FLOOR).sum()),
              worse=int((gain< -FLOOR).sum()),fix=np.maximum(0.,hard).sum(),harm=np.maximum(0.,-hard).sum())


def note(s,v):return HOME/s/(v+'.json')


def learn(s,v):
    start=monotonic()
    cfg=dict(code=sha(Path(__file__)),stage=s,view=v,trained=sha(tag(EARLIER,v)),seed=SEED,
           seeds=list(SEEDS),radius=RADIUS,cross=CROSS,incumbent=sha(STAMP),
           cutoff={t:int(limit(t,s))for t in TASKS})
    f=note(s,v)
    if f.exists():
        r=read(f);assert r['cfg']==cfg and r['summary']==sha(f.with_suffix('.csv'))
        return
    assert not (OUT/'frozen.json').exists()
    rows=[]
    for t in sorted(informative()):
        for row in summarize(t,s,v):
            rows.append(row)
            print(t,row['query'],row['hits'],round(row['gain_sum'],3),
                 round(row['fix']-row['harm'],2),round(row['avg_proxy_or_unknown'],3))
    publish(f,dict(cfg=cfg,summary=table(f.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PHASES[1:]);p.add_argument('views',choices=READINGS,nargs='+')
    a=p.parse_args()
    for v in a.views:learn(a.stage,v)
