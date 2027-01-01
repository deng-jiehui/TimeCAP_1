"""Information test: a trained conditional reader, with identical controls and masked controls.
No online policy inferred from this probe. This code does not score the review period.
"""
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
import value_incontext as reader
from value_widen import store
from fcntl import flock,LOCK_EX,LOCK_NB

DESK=HOUSE/'decision'
PROBE=DESK/'conditional'
SOURCES=('marginal','increment','balanced')
DEPTHS=(4,16)
COST=4.
REDUNDANCY=.8
MIN=24
EPS=1e-8
MODES=('fit','cal')


def mask(t,s):
    # Require both the actual incumbent and the state-only model to pass their
    # previously recorded permutation checks. Single-class periods never select.
    return t in informative() and t in read(reader.stamp('fit'))['eligible']


def whiten(x):
    a=x-x.mean(axis=0)
    return a/np.maximum(np.sqrt((a*a).sum(0)),EPS)


def scores(h,x,ok,method):
    n=len(h['ix']);p=h['p'];truth=np.eye(p.shape[-1])[h['y']]
    xx=whiten(x[:n]);margin=xx.T@whiten(truth)
    cause=xx.T@whiten(truth-p)
    a=np.linalg.norm(margin,axis=1)
    b=np.linalg.norm(cause,axis=1)
    u={'marginal':a,'increment':b,'balanced':np.sqrt(a*b)}[method]
    return np.where(ok[:n].sum(0)>=MIN,u*np.sqrt(ok[:n].mean(0)),0.)


def order(x,score,m):
    xx=whiten(x)
    ans=[]
    for j in np.argsort(-score,kind='stable'):
        if score[j]<=EPS or len(ans)>=m:break
        if ans and np.abs(xx[:,ans].T@xx[:,j]).max()>=REDUNDANCY:continue
        ans.append(int(j))
    return ans


def diagnostic(t,s):
    h,z=history(t,s);n=len(h['ix'])
    allrows=np.r_[h['ix'],z['ix']]
    st=reader.state(t)[allrows]
    meta,r=bank(t)
    x,ok=normal(r['x'][h['ix']],r['x'][z['ix']])
    group=r['group']
    assert np.all((r['at']==0)|(r['at']<data(t)['times'][:,None]))
    assert np.array_equal(np.isfinite(r['x'][allrows])&ok,ok)
    assert h['end'].max()<z['times'].min()
    for name in SOURCES:
        a=scores(h,x,ok,name)
        ranked=order(x[:n],a,max(DEPTHS))
        for k in DEPTHS:
            js=ranked[:k]
            docs=list(dict.fromkeys(int(group[j])for j in js))
            words=[meta[group[j]]['terms'][int(np.sum(group[:j]==group[j]))]for j in js]
            price=sum(int(meta[i]['expense'])for i in docs)
            matrix=np.column_stack((st,x[:,js]))
            assert np.isfinite(matrix).all()
            yield name+'_'+str(k),matrix,h,z,dict(columns=js,words=words,views=docs,cost=price,
                             sources=[meta[i]['issuer']for i in docs],n=n)


def path(s):return PROBE/s/'complete.json'


def cfg(s):
    return dict(stage=s,script=sha(Path(__file__)),feed=sha(BOOK),screen=sha(STAMP),baseline=sha(reader.stamp(s)),
         state=sha(records(s)),reader=sha(Path(reader.__file__)),features=sha(Path(value_assimilate.__file__)),
         basis=reader.spec(s),modes=list(SOURCES),limits=list(DEPTHS),minimum=MIN,corr=REDUNDANCY,seed=SEED,
         seeds=list(SEEDS))


def check(s):
    assert s in MODES
    print(s,digest(cfg(s)))
    for t in TASKS:
        if not mask(t,s):continue
        _,hist=reader.rows(t,s)
        for name,x,h,z,r in diagnostic(t,s):
            np.testing.assert_equal(h['ix'],hist)
            assert len(r['columns']) and len(x)==len(hist)+len(z['ids'])
        print(t,name,x.shape)


def issue(f,config,tag,x,y,at,device):
    fp=sha256(x.tobytes()).hexdigest()
    model=digest([config,tag,fp,len(y),digest(y.tolist())])
    dest=f.parent/tag/(model+'.json');q=dest.with_suffix('.npz')
    if not dest.is_file():
        now=monotonic()
        if not q.is_file():
            if device[0] is None:device[0]=reader.start(at)
            p=reader.predict(x[:len(y)],y,x[len(y):],singles=False)
            store(q,dict(p=p,features=np.asarray(fp),model=np.asarray(model)))
        with np.load(q,allow_pickle=False)as src:
            assert src['model']==model and src['features']==fp
            assert src['p'].shape==(len(SEEDS),len(x)-len(y),len(np.unique(y)))
            np.testing.assert_allclose(src['p'].sum(-1),1.,atol=1.e-6)
        publish(dest,dict(key=model,file=sha(q),device=device[0],utc=utc(),seconds=monotonic()-now))
    log=read(dest)
    assert log['key']==model and log['file']==sha(q)
    with np.load(q,allow_pickle=False)as src:
        return src['p'],dict(key=model,log=sha(dest))


def evaluate(t,s,ps):
    z=state(t,s);y=training(t)[z['ix']];p=z['p']
    modes=dict(routine=p)
    if ps:
        q=reader.readout(t,s)
        modes['prior']=q
        for key,forecast in ps.items():
            modes['pure_'+key]=forecast
            modes['blend_'+key]=.5*(p+forecast)
            effect=forecast-q
            raw=(p+.5*effect).clip(min=1.e-6)
            modes['effect_'+key]=raw/raw.sum(-1,keepdims=True)
    else:
        modes['prior']=p
        modes.update({prefix+key+'_'+str(k):p for key in SOURCES for k in DEPTHS
                      for prefix in ('pure_','blend_','effect_')})
    return [dict(task=t,arm=arm,**metrics(z,y,posterior(z,r),r))for arm,r in modes.items()]


def run(s,device,at):
    tic=monotonic();f=path(s);params=cfg(s)
    if f.exists():
        log=read(f)
        assert log['cfg']==params and log['rows']==sha(f.with_suffix('.csv'))
        return
    assert s in MODES and not (OUT/'frozen.json').exists()
    items={};result_=[]
    for t in TASKS:
        ps={};items[t]={}
        if mask(t,s):
            for arm,x,h,z,a in diagnostic(t,s):
                ps[arm],card=issue(f,params,t,x,h['y'],at,device)
                items[t][arm]=card|a
        result_+=evaluate(t,s,ps)
        print(utc(),s,t,round(monotonic()-tic,2),flush=True)
    publish(f,dict(cfg=params,rows=table(f.with_suffix('.csv'),result_),files=items,
                   seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',nargs='+',choices=MODES)
    p.add_argument('--physical',type=int,choices=(0,1));p.add_argument('--preflight',action='store_true')
    a=p.parse_args();unit=[None]
    if a.preflight:
        assert a.physical is None
        for s in a.stages:check(s)
    else:
        assert a.physical is not None
        with (reader.HOME/'context.lock').open('a+')as lock:
            flock(lock,LOCK_EX|LOCK_NB)
            for s in a.stages:run(s,unit,a.physical)
