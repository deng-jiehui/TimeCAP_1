"""Sign-constrained correction from a single verified measurement. A null high-side event has no credit."""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_foregone import worth,prices,report,file as ledger,role,current,periods,FIELDS,LEXICAL
from value_polarity import (HOME,NOTE,signals,identity,dictionary,ORDERS,decode,presentation)
from value_subcontrast import responses as limited
from value_subevent import mark as limitedmark,MODES as CHILD
from value_rehearse import current
from value_proceeds import outcomes,KEYS
from value_foregone import profit
from value_immediate import basis,normal,centered,previous_indices
from value_follow import TRIAL as FOLLOW,TARGET as BILLS
import value_polarity,value_immediate,value_foregone,value_subcontrast

GROUPS=('structural','oneway','contrast','veto','prior','aligned','empirical','prior_only','direct',
        'partial','anti','single','soft')
FITTED=('structural','oneway','contrast','veto','prior','aligned','empirical','prior_only','direct','partial')
MAIN='structural'
EPSILON=1.e-9
SCALE=1.
BASES=('routine','complete')
SIGNED=HOME/'outcomes'
FOLDER=HOME/'prices'


def prior(t,s,which):
    z=state(t,s)
    if which=='routine':return z
    frozen=pick(result(FOLLOW,t,s),which)
    out=z|{k:frozen[k]for k in ('p','pred')}
    np.testing.assert_array_equal(posterior(out,out['p']),out['pred'])
    return out


@lru_cache(64)
def shape(t,s,how='both'):
    z,d=load(t,s);opts=d['options'];k=z['p'].shape[-1]
    code=signals(t,how)
    empty=np.zeros((2,k))
    return np.stack([code.get(identity(v),empty)if not v['repeat']else empty for v in opts])


def triangle(x,raw,evidence):
    # Signal must be atypical under the expected forecast and under the marginal published history.
    # The more conservative magnitude is used. A constant direction cannot alter forecasts.
    strength=np.minimum(abs(x),abs(raw))*(np.sign(x)==np.sign(raw))
    classes=np.where((x>=0)[...,None],evidence[None,:,0,:],evidence[None,:,1,:])
    return bounded(classes*strength[...,None]*SCALE)


def merge(kind,emp,language,defining):
    # Check where a fitted sign points against the prior semantic interpretation, independently of y.
    match=(emp*language).sum(-1)
    agrees=match>EPSILON;against=match< -EPSILON
    if kind in ('structural','soft','single'):return language
    if kind=='anti':return -language
    if kind=='aligned':return np.where(agrees[...,None],emp,0.)
    if kind=='contrast':return np.where(against[...,None],language,0.)
    if kind=='oneway':
        unique=(np.ptp(defining,axis=-1)>EPSILON).sum(-1)==1
        return np.where(unique[None,:,None],language,0.)
    if kind=='veto':return np.where(against[...,None],0.,emp)
    if kind=='prior':
        # A single prior unit tends to zero when the observed effect is already strong.
        return bounded(.5*emp+.5*language)
    if kind=='prior_only':
        return np.where((np.ptp(language,axis=-1)>EPSILON)[...,None],language,emp)
    if kind=='empirical':return emp
    raise ValueError(kind)


def read_(t,s,kind=MAIN,old=0):
    z,d=load(t,s)
    if kind=='direct':return changes(d,BASIC,old)
    base,ok=limited(t,s,'subset',old)
    if kind=='partial':return base,ok
    how='any'if kind=='soft'else 'natural'if kind=='single'else 'both'
    desc=shape(t,s,how)
    v=triangle(d['adjusted'][old],d['plain'][old],desc)
    v[~ok]=0.
    emp=np.where(((d['adjusted'][old]*d['plain'][old])>0.)[...,None],base,0.)
    q=merge(kind,emp,v,desc)
    assert not np.any(q[~ok])and np.ptp(q,axis=-1).max()<=BOUND+1.e-6
    return q,ok


def performance(z,y,ok,delta,seen,earlier,older):
    values=outcomes(z,y,delta,seen,ok)
    new=profit(z,delta,ok,y);old=profit(z,earlier,ok,y)
    pair=(seen[ok]&older[ok])
    difference=(new-old)*pair
    np.testing.assert_allclose(new.sum(0),values[:,KEYS.index('g')],atol=1.e-9)
    sign=role(z,delta.transpose(1,0,2))[:,ok].T
    left,right=np.array_split(new,2)
    n=np.full(len(values),len(y))
    side=sign<0
    return np.column_stack([values,n,old.sum(0),difference.sum(0),left.sum(0),right.sum(0),
              (new*side).sum(0),(difference*side).sum(0),(new*(sign>0)).sum(0),
              (difference*(sign>0)).sum(0),np.square(difference).sum(0)])


KEYS_=(*KEYS,'size','old','paired','early','late','challenge','challenge_m','defend','defend_m','dispersion')


def summarize(t,s,q,kind):
    z=state(t,q);ok=z['end']<limit(t,s)
    assert ok.any()and max(z['end'][ok])<limit(t,s)
    y=training(t)[z['ix'][ok]]
    delta,seen=read_(t,q,kind)
    earlier,older=read_(t,q,kind,1)
    return performance(z,y,ok,delta,seen,earlier,older)


def marker(s):return FOLDER/s/'complete.json'


def cfg(s):
    return dict(code=sha(Path(__file__)),names=sha(NOTE),seed=SEED,seeds=list(SEEDS),scale=SCALE,
            train=[sha(limitedmark(q))for q in periods(s)],members=sorted(eligible()),cut=s,
            sources=sha(DONE),fields=list(KEYS_),methods=list(FITTED),
            helpers=[sha(Path(m.__file__))for m in (value_polarity,value_immediate,value_foregone,value_subcontrast)])


def build(s):
    tic=monotonic();f=marker(s);params=cfg(s)
    if f.exists():
        for t in TASKS:records(t,s)
        return
    assert not (OUT/'frozen.json').is_file()
    files={};rows=[]
    for t in TASKS:
        q=f.parent/(t+'.json');p=q.with_suffix('.npz')
        if not q.exists():
            start=monotonic();past=periods(s);_,d=load(t,past[0]);opts=d['options']
            x=np.zeros((len(past),len(FITTED),len(opts),len(KEYS_)))
            if t in eligible():
                for i,b in enumerate(past):
                    for j,kind in enumerate(FITTED):x[i,j]=summarize(t,s,b,kind)
            if not p.exists():save_npz(p,score=x)
            else:
                with np.load(p,allow_pickle=False)as src:np.testing.assert_array_equal(x,src['score'])
            publish(q,dict(cfg=params,options=opts,file=sha(p),seconds=monotonic()-start,utc=utc()))
        info=read(q);assert info['cfg']==params and sha(p)==info['file']
        files[t]=sha(q)
        with np.load(p,allow_pickle=False)as src:x=src['score']
        for a,period in enumerate(periods(s)):
            for j,kind in enumerate(FITTED):
                for h,v in enumerate(x[a,j]):
                    r=info['options'][h]
                    if not v[2]:continue
                    rows.append(dict(task=t,earlier=period,method=kind,j=h,issuer=r['code'],title=r['title'],
                                  field=r['text'],**dict(zip(KEYS_,v,strict=True))))
        print(utc(),t,len(rows),round(monotonic()-tic,2))
    publish(f,dict(cfg=params,files=files,table=table(f.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))


@lru_cache(16)
def records(t,s):
    f=marker(s);q=f.parent/(t+'.json');p=q.with_suffix('.npz')
    m=read(f);r=read(q)
    assert m['cfg']==r['cfg']==cfg(s)and sha(q)==m['files'][t]and sha(p)==r['file']
    with np.load(p,allow_pickle=False)as src:scores=src['score']
    return scores,r['options']


@lru_cache(160)
def ledger_(t,s,kind):
    x,opts=records(t,s);idx=FITTED.index(kind)
    v=x[:,idx];sums={term:v[:,:,i].sum(0)for i,term in enumerate(KEYS_)}
    sums['f']=(v[:,:,KEYS_.index('f')]*v[:,:,KEYS_.index('size')]).sum(0)/sums['size'].clip(min=1)
    sums['repeated']=(v[:,:,KEYS_.index('g')]>EPSILON).all(0)
    sums['licensed']=np.array([not o['repeat']and not o['origin'].startswith('body:')for o in opts])
    return sums,opts


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);build(p.parse_args().stage)
