"""Estimate independently verifiable outcomes of external reports. Never fit any benchmark labels here."""
from value_casebooks import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address)
from value_pairedask import (fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,price,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare)
from value_casehistory import empirical,unique_past,UNIT,K
import value_casebooks,value_casehistory,value_pairedask
from scipy.special import expit
from scipy.optimize import minimize

ROOT=OUT/'witness_probability'
VAULT=CACHE/'witness_probability'
BEFORE=ROOT/'forecaster'
TRAINED='forecast'
MISPAIRED='mispaired'
AVERAGE='rate'
AXES=(TRAINED,MISPAIRED,AVERAGE)
EPS=1.e-6
EVENT_MIN=K
CLOSE_BY='at_issue'
DECLARED='declared'


def aligned(t,ix,lag=0,rule=CLOSE_BY):
    # The query concerns what is being forecast immediately after the original cutoff.
    # The nominal benchmark target date, clock, evaluation and outcome maturity all stay unchanged.
    if rule==DECLARED:return address(t,ix,lag)
    assert rule==CLOSE_BY
    u=catalog(calendar(t),lag)
    at=data(t)['times'][ix]
    pos=np.searchsorted(u['time'],at).clip(max=len(u['time'])-1)
    return np.where(u['time'][pos]==at,pos,-1)


def path(c,h):return VAULT/(c+'_'+str(h)+'.npz')
def note(c,h):return BEFORE/(c+'_'+str(h)+'.json')


def history(z,before):
    sample=[]
    for j in range(len(z['entities'])):
        r=unique_past(z,j,before)
        if len(r):
            sample.append(np.column_stack([r,np.full(len(r),j,int)]))
    if not sample:return np.empty((0,2),int)
    q=np.concatenate(sample);a,b=q.T
    assert (z['due'][a,b]<before).all()and (z['when'][a,b]<z['time'][a]).all()
    assert len(np.unique(q,axis=0))==len(q)
    return q


def shifts(values,entities):
    # Rotate only already mature outcomes of this issuer, preserving all event co-occurrences.
    d=values.copy()
    for j in np.unique(entities):
        ok=np.flatnonzero(entities==j)
        d[ok]=np.roll(values[ok],len(ok)//2,axis=0)
    return d


def basis(x):
    c=np.isfinite(x)
    f=np.where(c,(x-.5)*np.sqrt(12.),0.)
    return np.column_stack([f,np.where(c,f*f-1.,0.),(~c).astype(float)])


def features(before,now,x,i,e,ix):
    a,b=empirical(before,now)
    def build(r,j):return np.column_stack([np.ones(len(j)),basis(r),np.eye(x)[j]])
    return build(a,i),build(b,e),1./np.bincount(ix)[ix]


def estimate(p,u,w,y):
    assert len(p)==len(y)==len(w)
    n,m=p.shape;k=y.shape[1]
    theta=np.zeros((m,k))
    rate=((w@y)+.5)/(w.sum()+1.)
    theta[0]=np.log(rate)-np.log1p(-rate)
    # The issuer indicators correct level differences. Every report date has total weight one.
    penalty=np.full((m,1),RIDGE);penalty[0]=EPS
    def objective(b):
        b=b.reshape(m,k)
        eta=p@b
        scores=(np.logaddexp(0.,eta)-y*eta)*w[:,None]
        gradient=p.T@((expit(eta)-y)*w[:,None])+penalty*b
        return float(scores.sum()+.5*np.sum(penalty*b*b)),gradient.ravel()
    solved=minimize(objective,theta.ravel(),jac=True,method='L-BFGS-B',
           options={'ftol':1.e-10,'gtol':1.e-6,'maxiter':200})
    assert solved.success,solved.message
    coef=solved.x.reshape(m,k)
    return expit(u@coef),coef,int(solved.nit)


def estimate_batch(z,hist,i,j):
    a,b=hist.T
    priors=z['y'][a,b].astype(float);m=len(z['entities'])
    assert (priors>=0).all()
    qty=np.bincount(b,minlength=m)
    count=np.zeros((m,priors.shape[1]))
    np.add.at(count,b,priors)
    allowed=((qty[:,None]>=EVENT_MIN)&(count>0)&(count<qty[:,None]))[j]
    actual=z['x'][i,j];visible=np.any(np.isfinite(actual),axis=1)
    allowed&=visible[:,None]
    x,u,w=features(z['x'][a,b],actual,m,b,j,a)
    out={AVERAGE:np.where(allowed,((count+.5)/(qty[:,None]+1.))[j],np.nan)}
    fits={};iterations={}
    for label,truth in ((TRAINED,priors),(MISPAIRED,shifts(priors,b))):
        v,coef,it=estimate(x,u,w,truth)
        out[label]=np.where(allowed,v,np.nan)
        iterations[label]=it
        fits[label]=coef
    return out,qty[j],fits,iterations


def produce(z):
    n,m,k=z['y'].shape
    out={v:np.full((n,m,k),np.nan)for v in AXES}
    out.update(through=np.zeros(n,int),count=np.zeros((n,m),int))
    logs=[];coefs={};start=0
    while start<n:
        time=z['time'][start]
        # After all external feedback is exhausted the fitted state no longer changes.
        last=n if time>z['due'].max()else min(n,start+UNIT)
        q=history(z,time)
        a,b=q.T
        if len(np.unique(a))>=K:
            i,j=np.nonzero(z['when'][start:last]>0);i=i+start
            at=z['due'][a,b].max()
            out['through'][start:last]=at
            assert at<time
            if len(i):
                values,qty,beta,iterations=estimate_batch(z,q,i,j)
                for name,v in values.items():out[name][i,j]=v
                out['count'][i,j]=qty
                for key,v in beta.items():coefs[key+'_'+str(start)]=v
                logs.append(dict(start=start,end=last,history=len(a),days=len(np.unique(a)),
                    origin=int(time),through=int(at),rows=len(i),**iterations))
        start=last
    registered=np.isfinite(out[TRAINED])
    for v in AXES:
        np.testing.assert_equal(np.isfinite(out[v]),registered)
        assert np.all((out[v][registered]>=0.)&(out[v][registered]<=1.))
    assert np.all(out['through']<z['time'])
    assert not np.any(registered&(z['when']==0)[:,:,None])
    return out|coefs,logs


def config(c,h):
    return dict(script=sha(Path(__file__)),clock=c,delay=h,archive=sha(file_key(PANEL[c],h)),
        unit=UNIT,seed=SEED,seeds=list(SEEDS),ridge=RIDGE,minimum=EVENT_MIN,epsilon=EPS,
        scripts=[sha(Path(v.__file__))for v in (value_casebooks,value_casehistory)])


def produce_file(c,h):
    tic=monotonic();z=catalog(c,h);spec=config(c,h)
    f=note(c,h)
    if not f.exists():
        values,logs=produce(z)
        VAULT.mkdir(mode=0o700,parents=True,exist_ok=True)
        write_file(path(c,h),values)
        publish(f,dict(spec=spec,log=table(f.with_suffix('.csv'),logs),file=sha(path(c,h)),
              valid=int(np.isfinite(values[TRAINED]).sum()),batches=len(logs),seconds=monotonic()-tic,utc=utc()))
    m=read(f);assert m['spec']==spec and m['file']==sha(path(c,h))
    print(utc(),c,h,m['batches'],m['valid'],round(m['seconds'],1),flush=True)


@lru_cache(6)
def model(c,h=0):
    m=read(note(c,h))
    assert m['spec']==config(c,h)and m['file']==sha(path(c,h))
    with np.load(path(c,h),allow_pickle=False)as src:
        return {k:src[k]for k in (*AXES,'count','through')}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--clock',choices=tuple(PANEL),nargs='+',default=list(PANEL))
    p.add_argument('--lag',type=int,nargs='+',default=list(DELAY),choices=DELAY)
    a=p.parse_args()
    for h in a.lag:
        for c in a.clock:produce_file(c,h)
