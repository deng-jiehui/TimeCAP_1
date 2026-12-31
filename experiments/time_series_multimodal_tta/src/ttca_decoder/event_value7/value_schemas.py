"""Detect recurring numeric evidence that corrects a prior. Task and publication names are not features."""
from value_data import (OUT,Path,TASKS,SEEDS,SEED,SPEC,SETUP,read,sha,table,publish,utc,np,
                         training,Counter,defaultdict,ArgumentParser,monotonic,digest,lru_cache)
from value_topics import examples
from value_factmodel import measurements,phases,offers,mark
from value_panel import batch,posterior
from value_check import brier
from value_contrast import condition,center
from value_trials import absent,freeze,review_calibration
from collections import namedtuple
from itertools import chain
import value_factmodel

HERE=OUT/'catalogue/instruments'
REG=24.
EPS=1.e-7
LIMIT=np.log(3.)
# Every observation must be a measurement with an actual value, never a missing-value indicator.
OPS=(' max',' min',' mean')


@lru_cache(maxsize=32000)
def numeric(body):
    return {k:v for k,v in measurements(body).items() if k.endswith(OPS)}


def pool(t,stage):
    # Question families emerge from shared outcome vocabulary. Only resolved records may be pooled.
    when=int(batch(t,stage)['times'].min())
    rows=[]
    for u in read(SETUP)['eligible']:
        if SPEC[t]['classes']!=SPEC[u]['classes']:continue
        for row in records(u,stage):
            if row[2]<when:rows.append(row)
    rows.sort(key=lambda r:r[1])
    assert rows and max(r[2]for r in rows)<when and len(set(r[0]for r in rows))==len(rows)
    return rows


@lru_cache(None)
def records(t,stage):
    return examples(t,stage)


def market(rows):
    # List every quantity in the exposed, historical records. No test-period vocabulary.
    out=defaultdict(dict)
    for i,row in enumerate(rows):
        for source,d in row[5].items():
            for field,value in numeric(d['quote']).items():out[source,field][i]=value
    return out


def basis(p):
    return np.column_stack((np.ones(len(p)),p,p*p))


def regress(p,y,x,train):
    ok=np.flatnonzero(train&np.isfinite(x))
    if len(ok)<REG:return None
    v=x[ok]
    scale=float(v.std())
    if scale<EPS:return None
    g=basis(p[ok])
    outcome=np.eye(p.shape[1])[y[ok]]
    u=(v-v.mean())/scale
    # Expected report under the known forecast. Only the surprise may affect this decision.
    coeff=np.linalg.solve(g.T@g+np.diag([0.]+[2.]*(g.shape[1]-1)),g.T@u)
    surprise=u-g@coeff
    err=outcome-p[ok]
    score=surprise@err
    # Diagonal Fisher curvature with an explicit shrinkage toward no use.
    v0=surprise**2
    denominator=v0@p[ok]+REG
    value=center(score/denominator)
    return dict(value=value.tolist(),offset=coeff.tolist(),average=float(v.mean()),scale=scale,
                support=len(ok),score=float(score@value/(len(ok)+REG)),risk=float(np.mean(v0)))


def innovation(p,x,m):
    gap=(x-m['average'])/m['scale']-basis(p)@np.asarray(m['offset'])
    delta=gap[:,None]*np.asarray(m['value'])
    return np.where(np.isfinite(x)[:,None],delta,0.)


def revision(p,delta,rate):
    raw=delta*rate
    width=np.ptp(raw,axis=-1,keepdims=True)
    return raw/np.maximum(1.,width/LIMIT)


def reduce_loss(p,y,x,m):
    q=condition(p,revision(p,innovation(p,x,m),1.))
    return brier(p,y)-brier(q,y)


def periods(rows):
    moments=np.asarray([r[1]for r in rows])
    end=np.asarray([r[2]for r in rows])
    clocks=np.unique(moments)
    t1=clocks[3*len(clocks)//5]
    t2=clocks[4*len(clocks)//5]
    early=end<t1
    middle=(moments>=t1)&(end<t2)
    last=moments>=t2
    assert early.sum() and middle.sum() and last.sum()
    return early,middle,last

def learn(rows,shuffle):
    first,mid,last=periods(rows)
    p=np.stack([r[3]for r in rows])
    y=np.asarray([r[4]for r in rows])
    if shuffle:
        rg=np.random.default_rng(SEED)
        # Permute entire outcomes within the earlier time intervals. Keep the same marginal.
        for cond in (first,mid,last):
            y[cond]=rg.permutation(y[cond])
    accepted=[];calls=0
    all_x=market(rows)
    for (src,key),values in sorted(all_x.items()):
        if len(values)<REG:continue
        x=np.full(len(y),np.nan)
        for i,v in values.items():x[i]=v
        valid=np.isfinite(x)
        if (valid&first).sum()<REG:continue
        if (valid&mid).sum()<2:continue
        model=regress(p,y,x,first)
        if model is None:continue
        calls+=1
        proof=reduce_loss(p[mid],y[mid],x[mid],model)
        agreement=proof.mean()
        if agreement<=0:continue
        second=regress(p,y,x,first|mid)
        success=reduce_loss(p[last],y[last],x[last],second)
        potential=model['score']*(valid&first).sum()/first.sum()
        merit=float(np.sqrt(agreement*potential))
        accepted.append(dict(source=src,key=key,score=merit,cost=float(success.mean()),
          first=float(potential),middle=float(agreement),last_n=int((valid&last).sum()),
          helped=int((success>EPS).sum()),hurt=int((success<-EPS).sum()),
          complete=regress(p,y,x,np.ones(len(y),bool))))
    # Pick by the first two intervals alone. Test social value of abstaining on the later interval.
    accepted.sort(key=lambda d:-d['score'])
    return dict(count=len(rows),examined=calls,positive=len(accepted),last=int(max(r[2]for r in rows)),
                 support=digest([r[0]for r in rows]),best=accepted[:8])


def receipt(stage):return HERE/stage/'complete.json'


def source(stage):
    return dict(script=sha(Path(__file__)),measure=sha(Path(value_factmodel.__file__)),
       history={s:sha(mark(s))for s in phases(stage)},background=sha(SETUP),reg=REG,
       seed=SEED,log_odds=float(LIMIT),group='same class vocabulary and historical availability')


def discover(stage):
    tick=monotonic()
    dest=receipt(stage)
    spec=source(stage)
    if dest.exists():
        assert read(dest)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    policies={};seen={}
    for t in TASKS:
        rows=pool(t,stage)
        h=digest([r[0]for r in rows])
        if h not in seen:
            seen[h]={k:learn(rows,k=='random')for k in ('observed','random')}
        policies[t]=seen[h]
        d=policies[t]['observed']
        print(utc(),t,d['count'],d['examined'],d['positive'],
              [(v['source'],v['key'],round(1.e4*v['cost'],2))for v in d['best'][:3]])
    publish(dest,dict(spec=spec,policies=policies,seconds=monotonic()-tick,utc=utc()))


def decisions(t,stage):
    z=batch(t,stage)
    b,d=offers(stage)
    rec=read(receipt(stage))
    assert rec['spec']==source(stage)
    policies=rec['policies'][t]
    controls={name:[b[u]['options'].get(name)for u in z['ids']]for name in
              ('history','target','initial','different','public')}
    out={'fixed':absent(z)}
    def decision(h,test,rate,decline=True,stale=False):
        assert h['last']<z['times'].min()
        if not h['best']:return absent(z)
        choice=h['best'][0]
        if choice['cost']<=0 and decline:return absent(z)
        items=controls[test] if test in controls else [
              b[u]['options'].get('genre/'+choice['source'])for u in z['ids']]
        x=np.array([numeric(d[key]['quote']).get(choice['key'],np.nan)
                if key and d[key]['source']==choice['source']else np.nan for key in items])
        known=np.asarray([key is not None for key in items])
        if stale:
            previous=np.searchsorted(z['times'],z['times'],side='left')-1
            x=np.where((previous>=0)&np.isfinite(x),x[previous],np.nan)
        delta=innovation(z['p'].mean(0),x,choice['complete'])
        change=revision(z['p'],delta,rate)
        update=np.any(change!=0,axis=-1)
        q=condition(z['p'],change)
        a=posterior(z,q)
        return dict(p=q,pred=a,request=np.zeros_like(a),observed=np.broadcast_to(known,a.shape),
                    asked=np.ones_like(a,bool),step=np.broadcast_to(update.astype(float),a.shape))
    use=lambda *a,**k:decision(policies['observed'],*a,**k)
    for i in (.5,1.,2.,4.):
        out['entry_'+str(i)]=use('schema',i)
        out['forced_'+str(i)]=use('schema',i,False)
    for k in controls:out[k]=use(k,1.)
    out['stale']=use('schema',1.,stale=True)
    out['random']=decision(policies['random'],'schema',1.)
    return out


if __name__=='__main__':
    arg=ArgumentParser()
    arg.add_argument('stage',choices=('cal','review'))
    a=arg.parse_args()
    discover(a.stage)
    freeze('instruments',a.stage,dict(policy=sha(receipt(a.stage)),test=sha(mark(a.stage))),decisions)
    if a.stage=='cal':review_calibration('instruments')
