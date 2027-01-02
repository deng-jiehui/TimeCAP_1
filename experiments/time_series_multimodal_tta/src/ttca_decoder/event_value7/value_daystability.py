"""Training only. Do individual facts still help when the calendar explains part of their variation?"""
from value_eventchange import (np,Path,sha,digest,read,publish,table,monotonic,utc,lru_cache,ArgumentParser,
   TASKS,SEED,SEEDS,SETUP,SEAL,TRAIN,VALID,CHECK,TURN,LATER,CLOSE,FINAL,eligible,ROOT,STORE,prior,
   rows,scope,learned,select,updates,pay,write_file,bank,FINISH)
from value_daybench import calendar,CYCLE
from value_actionloss import EPSILON,ZOOM,REGULARIZATION
from value_signalresponse import normal,fisher,PRICES,RIDGE,MIN,MAXIMUM
import value_actionloss,value_eventchange,value_signalresponse,value_relationcheck,value_daybench
from collections import defaultdict

PERIODS=(TURN,VALID,CHECK)
RAW='forecast'
ADJUSTED='calendar'
TREAT=(RAW,ADJUSTED)
CHECKPOINT=ROOT/'transfer'/'done.json'


def deviations(g,h,x,ok):
    """Fit the expected level conditional on the old probabilities and public calendar, per field."""
    n,d=g.shape
    assert len(x)==len(g)+len(h) and x.shape==ok.shape and g.shape[1]==h.shape[1]
    mask=ok[:n]
    gram=(mask.T.astype(float)@(g[:,:,None]*g[:,None,:]).reshape(n,-1)).reshape(-1,d,d)
    penalty=np.diag([EPSILON]+[REGULARIZATION]*(d-1))
    rhs=(g.T@np.where(mask,x[:n],0.)).T
    coef=np.linalg.solve(gram+penalty,rhs[...,None])[...,0]
    mu=np.r_[g,h]@coef.T
    return np.where(ok,(x-mu).clip(-ZOOM,ZOOM),0.)


def apply(before,after,x,u):
    assert len(before['end'])==len(x) and len(after['times'])==len(u)
    assert before['end'].max()<after['times'].min()
    v,ok=normal(x,u)
    h=deviations(calendar(before),calendar(after),v,ok)
    shift,beta=fisher(before['p'].mean(0),before['y'],h[:,:,None],ok)
    assert not shift[~np.isfinite(u)].any()
    return shift,beta[:,0],ok[len(x):]


def adjust(t,k):
    assert k in PERIODS+(CLOSE,FINAL)
    z=rows(t,TRAIN);a=prior(t,k)
    past=updates(t,TRAIN)
    i=np.flatnonzero(z['end']<a['times'].min())
    if k in PERIODS:
        j=learned(t)[k+'_index']
        np.testing.assert_equal(past['ids'][j],a['ids'])
        u=past['x'][j]
    else:
        q=updates(t,k)
        np.testing.assert_equal(q['ids'],a['ids'])
        u=q['x']
    return apply(select(z,i),a,past['x'][i],u)


def replay(t):
    _,j=scope(t)
    if len(j)==0:return {}
    h=learned(t);out={}
    for k in PERIODS:
        z=prior(t,k)
        a,b,r=adjust(t,k)
        v=pay(z,a)
        for key in ('net','brier','active'):
            out['_'.join((RAW,k,key))]=h[k+'_'+key][:,j]
            out['_'.join((ADJUSTED,k,key))]=v[key]
        np.testing.assert_equal(r,h[k+'_ready'][:,j])
        out[k+'_shift']=a
        out[k+'_beta']=b
        out[k+'_ready']=r
        out[k+'_ids']=z['ids']
    return out


def report(t,h):
    if not h:return []
    names,j=scope(t);md=bank(t)[0]
    families=defaultdict(list)
    for i,f in enumerate(j):
        x=md[f]
        families[x['service'],x['quantity']].append(i)
    results=[]
    for m in TREAT:
        for by,sets in [('field',[[i]for i in range(len(j))]),('group',list(families.values()))]:
            values={}
            for k in PERIODS:
                for l in ('brier','net'):
                    r=h['_'.join((m,k,l))].sum(0)
                    values[k,l]=np.asarray([r[s].mean()for s in sets])
            start=values[TURN,'brier']
            top=int(start.argmax());fields=sets[top]
            for k in PERIODS:
                r,d=values[k,'brier'],values[k,'net']
                valid=start>0
                enough=len(r)>1 and min(np.std(r),np.std(start))>EPSILON
                results.append(dict(task=t,mode=m,unit=by,period=k,num=len(r),
                    correlation=float(np.corrcoef(start,r)[0,1])if enough else None,
                    early_positive=int(valid.sum()),still_positive=int((valid&(r>0)).sum()),
                    all_gain=float(r.mean()),all_net=float(d.mean()),
                    first=names[fields[0]],members=len(fields),selected_gain=float(r[top]),selected_net=float(d[top])))
    return results


def paths(t):return ROOT/'transfer'/(t+'.json'),STORE/'transfer'/(t+'.npz')


def spec():
    return dict(source=sha(FINISH),teacher=sha(SEAL),training=sha(PRICES),seed=SEED,seeds=list(SEEDS),
        sets=list(PERIODS),prior=TRAIN,ridge=RIDGE,min_history=MIN,cycle=CYCLE,clip=ZOOM,maximum=MAXIMUM,
        regularization=REGULARIZATION,program=sha(Path(__file__)),dependencies=[sha(Path(m.__file__))for m in
         (value_actionloss,value_daybench,value_eventchange,value_signalresponse,value_relationcheck)])


def diagnostics():
    tic=monotonic();c=spec()
    if not CHECKPOINT.exists():
        records=[];files={}
        for t in TASKS:
            f,p=paths(t)
            if not f.exists():
                h=replay(t)
                records_=report(t,h)
                write_file(p,h)
                publish(f,dict(cfg=c,rows=records_,file=sha(p)))
            m=read(f)
            assert m['cfg']==c and sha(p)==m['file']
            records.extend(m['rows']);files[t]=sha(f)
            print(utc(),t,len(m['rows']),round(monotonic()-tic,2),flush=True)
        publish(CHECKPOINT,dict(cfg=c,files=files,seconds=monotonic()-tic,utc=utc(),
                   table=table(CHECKPOINT.with_suffix('.csv'),records)))
    q=read(CHECKPOINT)
    assert q['cfg']==c and q['table']==sha(CHECKPOINT.with_suffix('.csv'))


@lru_cache(7)
def history(t):
    f,p=paths(t)
    q=read(CHECKPOINT)
    assert q['cfg']==spec() and q['files'][t]==sha(f) and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as z:return dict(z)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['diagnose']);parser.parse_args()
    diagnostics()
