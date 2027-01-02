"""Estimate value over strictly prior snapshots, including coverage and the forgone option to abstain."""
from value_signalbook import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,PLACE,PROXIES,write_file,DELAY,
    H,SNAPSHOT,NORMAL,OLDER,OLD,REPLICA,GROUPS,LAGS,COUNTERPARTS,panel,train,new_prior,eligible,
    CLOSE,TRAIN,SEAL,ADDED,mark,result,pick,strict,posterior,control,locate,partition,venues,source,select,
    MEAN,MAXIMUM,MIN,RIDGE,ENOUGH,TOL,REGISTER,VAULT,HOME,FINISH,SCHEDULE,TICK,MAIN,REPORT,CENTRE,
    rows,bank,slice_)
from value_claimtrade import (FULL,OPEN,BROAD,ALWAYS,REDACT,SAME,SAME_SEM,SAME_STAT,SAME_TOP,DEFAULT,
    FORCE,FRAMES,MARGINAL,EQUAL,WRITERS,CONTROLS,COUNCIL,EXPAND,SEMANTIC,STATISTICAL,COLD,DRAFTING,
    choose,forecast,weights,amounts,evaluate_actions,pay,price,deliver,TOP,correct,
    read_signal,sliced,fisher,mark_,available,SEAL,agenda,price_data,appoint,ADDED,MEAN,
    new_prior,seen,collect,decode,empty,freeze,review_calibration,BASE,pairs,evaluate,
    align,save_summary,REPS,BLOCKS,evaluator,PRIMARY,PRIOR,BASES,training,past)
from value_assimilate import normal
from value_purchases import value
from value_countertest import probe
from value_data import vote
from value_trials import absent
from unittest.mock import patch
import value_signalbook,value_claimtrade,value_clippingtrade,value_clippingstudy,value_trials
import value_relationcheck,value_assimilate,value_countertest,value_purchases,value_localmenu,value_pairs

from value_actionloss import condition
from value_claimparse import recovered as previous_questions,AUGMENTED
import value_actionloss
BASELINE=VAULT/'origin'
STASH=HOME/'origin'
PRICES=BASELINE/'complete.json'
LABELS=('hit','active','net','brier','numerator','denominator','sign')
FOLDS=('A','B','C1','C2','later')
AVAILABLE=(NORMAL,OLDER,OLD,REPLICA)


def dates(t):
    z=rows(t,TRAIN)
    a,b,c,d=partition(z)
    return {name:np.asarray(idx)for name,idx in zip(FOLDS[:4],(a,b,c,d),strict=True)}


def section(t,before,after,observations,cross=None):
    x=observations['x'][before]
    y=(observations if cross is None else cross)['x'][after]
    v,ok=normal(x,y)
    return v,ok


def residual(before,after,x,ok):
    n=len(before['ids'])
    assert n==len(before['y'])and before['end'].max()<after['times'].min()
    assert len(x)==len(ok)==n+len(after['ids'])
    return control(before['p'].mean(0),after['p'].mean(0),x,ok)


def forecast_panel(before,after,earlier,later,masked=None):
    n=len(before['ids'])
    x,valid=normal(earlier,later)
    h=residual(before,after,x,valid)
    raw=np.isfinite(later)
    if masked is not None:
        raw&=masked
        h[n:][~masked]=0.
        valid[n:]&=masked
    p=before['p'].mean(0)
    move,beta=fisher(p,before['y'],h[:,:,None],valid)
    assert np.all(move[~raw]==0)
    return dict(shift=move,hit=raw,ready=valid[n:],coefficient=beta[:,0,:],current=h[n:])


def split(t,after):
    z=rows(t,TRAIN)
    older=np.flatnonzero(z['end']<z['times'][after].min())
    return select(z,older),select(z,after),older


def breakpoints(t):
    z=rows(t,TRAIN)
    a,b,c,d=partition(z)
    for k,j in zip(('B','C1','C2'),(b,c,d),strict=True):
        h,u,i=split(t,j)
        if k=='B':np.testing.assert_equal(i,a)
        yield k,i,j,h,u


def first(t,u,h,i):
    # A-only expected improvement signal. This is not an evaluation estimate.
    raw=h['x'][i];n=len(i)
    z=select(u,i)
    x,valid=normal(raw,raw[:0])
    d=control(z['p'].mean(0),z['p'][:,:0].mean(0),x,valid)
    y=np.eye(z['p'].shape[-1])[z['y']]-z['p'].mean(0)
    w=valid.sum(0);scale=np.sqrt((d*d).sum(0)+RIDGE)
    cov=d.T@y/scale[:,None]
    mid=n//2
    left=d[:mid].T@y[:mid]/scale[:,None]
    right=d[mid:].T@y[mid:]/scale[:,None]
    return dict(idx=i,basis=d,coverage=w,cov=cov,left=left,right=right)


def history(t,obs):
    z=rows(t,TRAIN);a,b,c,d=partition(z)
    if obs['x'].shape[1]==0:return {}
    log=first(t,z,obs,a)
    for k,i,j,before,after in breakpoints(t):
        answer=forecast_panel(before,after,obs['x'][i],obs['x'][j])
        reward=pay(after,answer['shift'])
        trace=dict(index=j,**answer,**reward)
        if k=='C2':
            coef=amounts(earlier)
            test=evaluate_actions(after,answer|reward,coef)
            trace.update(allowed=coef)
            for name in ('gain','delta','changed','active'):trace['effective_'+name]=test[name]
            both={key:np.concatenate([earlier[key],reward[key]])for key in ('active','sign','numerator','denominator')}
            trace['retention']=amounts(both)
        if k=='C1':earlier=reward
        for field,v in trace.items():log[k+'_'+field]=v
    return log


def tariff(h):
    if not h:return {'gain':np.empty((0,0)),'coeff':np.empty((0,2))}
    return {k:h['C2_'+v]for k,v in dict(gain='effective_gain',delta='effective_delta',active='effective_active',
           raw_gain='brier',raw_delta='net',raw_active='active',index='index',coeff='retention').items()}


def config():
    return dict(module=sha(Path(__file__)),training=sha(FINISH),seed=SEED,seeds=list(SEEDS),
        teacher=sha(SEAL),norm=MIN,ridge=RIDGE,cap=MAXIMUM,confirmed=ENOUGH,
        dependencies=[sha(Path(m.__file__))for m in (value_signalbook,value_actionloss,value_assimilate,
          value_relationcheck,value_countertest,value_purchases,value_localmenu,value_clippingtrade)])


def paths(t):return BASELINE/(t+'.json'),STASH/(t+'.npz')


def summary(t,md,u):
    out=[]
    for j,m in enumerate(md):
        r=dict(task=t,**m)
        for part in ('B','C1','C2'):
            for k in ('brier','net','hit','active'):
                r[part+'_'+k]=float(np.sum(u[part+'_'+k][:,j]))
        for k in ('gain','delta','active','changed'):
            r['effective_'+k]=float(np.sum(u['C2_effective_'+k][:,j]))
        out.append(r)
    return out


def build():
    tic=monotonic();cfg=config()
    if not PRICES.exists():
        files={};report=[]
        for t in TASKS:
            f,p=paths(t)
            if not f.exists():
                md,u=bank(t)
                v=history(t,slice_(t,TRAIN))
                write_file(p,v)
                publish(f,dict(cfg=cfg,file=sha(p),rows=summary(t,md,v)))
            r=read(f)
            assert r['cfg']==cfg and r['file']==sha(p)
            report+=r['rows'];files[t]=sha(f)
            print(t,len(r['rows']),round(monotonic()-tic,2),flush=True)
        publish(PRICES,dict(cfg=cfg,files=files,table=table(PRICES.with_suffix('.csv'),report),
               seconds=monotonic()-tic,utc=utc()))
    x=read(PRICES);assert x['cfg']==cfg and x['table']==sha(PRICES.with_suffix('.csv'))


@lru_cache(7)
def learned(t):
    d=read(PRICES);f,p=paths(t)
    assert d['cfg']==config()and sha(f)==d['files'][t]and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as v:return dict(v)


if __name__=='__main__':build()
