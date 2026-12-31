"""A publication, not each exposure to it, supplies one observation for learning a numerical trigger."""
from value_data import (OUT,CACHE,SEEDS,TASKS,Path,np,read,sha,publish,digest,table,utc,monotonic,
                        ArgumentParser,Counter,defaultdict,lru_cache,training)
from value_schemas import (regress,innovation,numeric,periods,REG,market,OPS,EPS,pool,revision,reduce_loss)
from value_timing import aligned,mark,logical_clock,inputs
from value_topics import examples
from value_lessons import phases
from value_panel import batch,posterior
from value_contrast import condition,center
from value_trials import freeze,absent,review_calibration,mark as trial
from value_check import brier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from itertools import chain
from contextlib import nullcontext
import value_schemas as schema
import re


ROOT=OUT/'catalogue/new_release'
SEED=2026


def feasible(name):
    return any(t not in ENGLISH_STOP_WORDS for t in name.split()[1:-1])


def train_once(rows,noise=False):
    y=np.array([r[4]for r in rows])
    p=np.stack([r[3] for r in rows])
    early,mid,late=periods(rows)
    if noise:
        rng=np.random.default_rng(SEED)
        # Do not shuffle targets across availability boundaries.
        for mask in (early,mid,late):y[mask]=rng.permutation(y[mask])
    accepted=[];rejected=Counter()
    for (kind,key),vals in sorted(market(rows).items()):
        if len(vals)<REG:continue
        if not feasible(key):
            rejected['not_specific']+=1
            continue
        first=set()
        x=np.full(len(y),np.nan)
        for idx,val in vals.items():
            d=rows[idx][5][kind]
            witness=(d['issuer'],d['published'])
            if witness in first:continue
            first.add(witness)
            x[idx]=val
        visible=np.isfinite(x)
        if np.sum(early&visible)<REG or np.sum(mid&visible)<2 or np.sum(late&visible)<2:
            rejected['editions']+=1
            continue
        a=regress(p,y,x,early)
        if a is None:
            rejected['constant']+=1
            continue
        g=reduce_loss(p[mid],y[mid],x[mid],a)
        if g.mean()<=0:
            rejected['wrong_sign']+=1
            continue
        b=regress(p,y,x,early|mid)
        extra=reduce_loss(p[late],y[late],x[late],b)
        check=float(g.mean())
        primary=float(a['score']*np.sum(visible&early)/early.sum())
        merit=float(np.sqrt(primary*check))
        accepted.append(dict(source=kind,key=key,score=merit,exposed=len(vals),distinct=len(first),
              first=primary,middle=check,cost=float(extra.mean()),complete=regress(p,y,x,np.ones(len(y),bool)),
              benefited=int((extra>EPS).sum()),harmed=int((extra<-EPS).sum())))
    accepted.sort(key=lambda d:-d['score'])
    return dict(n=len(rows),last=max(int(r[2])for r in rows),rejected=dict(rejected),
                 selected=len(accepted),best=accepted[:10],support=digest([r[0]for r in rows]))


def path(stage,clock='aligned'):
    return ROOT/clock/stage/'complete.json'


def contract(stage,clock):
    return dict(code=sha(Path(__file__)),prior=sha(Path(schema.__file__)),seed=SEED,
        train=[sha(mark(s))for s in phases(stage)],alignment=clock,regularization=REG)


def discover(stage,clock='aligned'):
    dest=path(stage,clock)
    begin=monotonic()
    cfg=contract(stage,clock)
    if dest.exists():
        assert read(dest)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    learned={};shared={}
    with (logical_clock() if clock=='aligned'else nullcontext()):
        for t in TASKS:
            rows=pool(t,stage)
            h=digest([r[0]for r in rows])
            if h not in shared:
                shared[h]={v:train_once(rows,v=='shuffle')for v in ('observed','shuffle')}
            learned[t]=shared[h]
            p=learned[t]['observed']
            print(utc(),clock,t,[(v['source'],v['key'],round(1.e4*v['cost'],3)) for v in p['best'][:2]])
    publish(dest,dict(spec=cfg,policies=learned,utc=utc(),seconds=monotonic()-begin))

@lru_cache(None)
def schedule(stage,clock='aligned'):
    obj=read(path(stage,clock))
    assert obj['spec']==contract(stage,clock)
    return obj['policies']


def topic(t,stage,clock='aligned',mode='observed',force=False):
    h=schedule(stage,clock)[t][mode]
    assert h['last']<batch(t,stage)['times'].min()
    if not h['best']:return None
    c=h['best'][0]
    return c if force or c['cost']>0 else None


def values(z,entry,stage,clock='aligned',by=None):
    lookup=aligned if clock=='aligned'else schema.offers
    items,docs=lookup(stage)
    seen=set()
    x=[]
    observed=[]
    for u in z['ids']:
        pointer=items[u]['options'].get(by or ('genre/'+entry['source']))
        observed.append(pointer is not None)
        v=np.nan
        if pointer:
            d=docs[pointer]
            k=d['issuer'],d['published']
            if k not in seen and d['source']==entry['source']:
                v=numeric(d['quote']).get(entry['key'],np.nan)
            seen.add(k)
        x.append(v)
    return np.array(x),np.asarray(observed)


def assess(z,entry,stage,clock='aligned',rate=1.,stale=False,by=None):
    if not entry:return absent(z)
    x,observed=values(z,entry,stage,clock,by)
    if stale:
        prev=np.searchsorted(z['times'],z['times'],side='left')-1
        x=np.where((prev>=0)&np.isfinite(x),x[prev],np.nan)
    delta=innovation(z['p'].mean(0),x,entry['complete'])
    change=revision(z['p'],delta,rate)
    q=condition(z['p'],change)
    a=posterior(z,q)
    return dict(p=q,pred=a,asked=np.ones_like(a,bool),observed=np.broadcast_to(observed,a.shape),
              request=np.zeros_like(a),step=np.broadcast_to(np.any(change!=0,axis=-1).astype(float),a.shape))


def collect(t,stage):
    z=batch(t,stage)
    actual=topic(t,stage)
    old=topic(t,stage,'nominal')
    score=lambda v,**kw:assess(z,v,stage,**kw)
    return dict(fixed=absent(z),aligned=score(actual),nominal=score(old,clock='nominal'),
          new_read=score(old),new_train=score(actual,clock='nominal'),stale=score(actual,stale=True),
          always=score(topic(t,stage,force=True)),shuffle=score(topic(t,stage,mode='shuffle')),
          template=score(actual,by='public'),initial=score(actual,by='initial'))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    args=p.parse_args()
    stage=args.stage
    for tag in ('nominal','aligned'):discover(stage,tag)
    source=dict(policies=[sha(path(stage,c))for c in ('nominal','aligned')],when=sha(mark(stage)))
    freeze('releases',stage,source,collect)
    if stage=='cal':review_calibration('releases')
