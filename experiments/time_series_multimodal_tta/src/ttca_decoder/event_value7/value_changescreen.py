"""Check dated numerical changes versus their levels and the same day's unmodified primary-text return."""
from value_eventchange import (np,Path,sha,digest,read,publish,table,monotonic,utc,lru_cache,ArgumentParser,
        TASKS,SEED,SEEDS,SETUP,SEAL,OPTIONS,TRAIN,VALID,CHECK,TURN,LATER,CLOSE,FINAL,eligible,
        ROOT,STORE,prior,rows,offset,scope,learned,forecast_panel,select,updates,receipt,proof,pay,write_file)
from value_daytrade import (profile,answered,take,paid,apply,PRICES,mark,
        MAXIMUM,RIDGE,ENOUGH,MEAN)
import value_eventchange,value_daytrade,value_signalresponse

FACT='difference'
LEVEL='level'
TEXT='sentence'
HIDE='hidden'
TESTS=(FACT,LEVEL,TEXT)
DONE=ROOT/'paired.json'


def reduce(q,source):
    n,m=q.shape
    h=np.zeros((n,m,*source.shape[2:]),dtype=source.dtype)
    i,j=np.nonzero(q>=0)
    h[i,j]=source[i,q[i,j]]
    return h


def fields(t,k,mode):
    assert mode in (FACT,LEVEL)and k in (VALID,CHECK,CLOSE,FINAL)
    z=rows(t,TRAIN);after=prior(t,k)
    now=TRAIN if k in (VALID,CHECK)else k
    ix=np.flatnonzero(z['end']<after['times'].min())
    assert len(ix)
    before=select(z,ix)
    past=updates(t,TRAIN)
    future=updates(t,now)
    if now==TRAIN:current=learned(t)[k+'_index']
    else:current=np.arange(len(after['times']))
    np.testing.assert_equal(future['ids'][current],after['ids'])
    if mode==LEVEL and now==TRAIN:
        j=scope(t)[1];money=learned(t)
        return {key:money[k+'_'+key][:,j]for key in ('shift','ready','hit')}
    f='dx'if mode==FACT else 'x'
    return forecast_panel(before,after,past[f][ix],future[f][current])


def use(t,k,mode,charges):
    z=prior(t,k);p=charges['position']
    got=p>=0
    assert np.all(charges['at']<z['times'][:,None])
    np.testing.assert_equal(z['ids'],charges['ids'])
    if not got.any():
        return dict(shift=np.zeros((*p.shape,z['p'].shape[-1])),hit=got,ready=got)
    assert np.all(charges['prev'][got]>0)and np.all(charges['at'][got]>charges['prev'][got])
    selected=fields(t,k,mode)
    moved={key:reduce(p,selected[key])for key in ('shift','hit','ready')}
    np.testing.assert_equal(moved['hit'],got)
    return moved


def screen_(t):
    h=receipt(t,LATER);arrays={};report=[]
    for k in (VALID,CHECK):
        z=prior(t,k);ix=offset(t,k)
        sub=take(h,ix)
        old=value_daytrade.market(t)
        np.testing.assert_equal(sub['asked'],old['submitted'][ix])
        for mode in TESTS:
            if mode==TEXT:
                u=dict(hit=old['hit'][ix],ready=old['specific'][ix])
                v=dict(brier=old['raw_gain'][ix],net=old['raw_delta'][ix],active=old['raw_active'][ix])
            else:
                u=use(t,k,mode,sub)
                v=pay(z,u['shift'])
            g=k+'_'+mode+'_'
            for key in u:arrays[g+key]=u[key]
            for key in ('brier','net','active'):arrays[g+key]=v[key]
            for j,a in enumerate(OPTIONS):
                net=v['net'][:,j]
                report.append(dict(task=t,period=k,kind=mode,action=a,n=len(z['ids']),
                    offered=int(sub['asked'][:,j].sum()),returned=int(u['hit'][:,j].sum()),
                    altered=int(v['active'][:,j].sum()),gain=float(v['brier'][:,j].sum()),
                    better=int((net>0).sum()),worse=int((net<0).sum()),net=float(net.sum())))
    return arrays,report


def cfg():
    return dict(owner=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),articles=sha(value_daytrade.DONE),
          arm=list(OPTIONS),content=list(TESTS),numbers=sha(proof(LATER)),history=sha(PRICES),
          maximum=MAXIMUM,ridge=RIDGE,learned='all mature earlier dates, bounded Fisher correction',
          programs=[sha(Path(m.__file__))for m in (value_signalresponse,value_daytrade,value_eventchange)])


def paths(t):return ROOT/'scores'/(t+'.json'),STORE/'scores'/(t+'.npz')


def run():
    start=monotonic();spec=cfg()
    if not DONE.exists():
        files={};totals=[]
        for t in TASKS:
            f,p=paths(t)
            if not f.exists():
                arrays,report=screen_(t)
                write_file(p,arrays)
                publish(f,dict(spec=spec,table=report,file=sha(p)))
            d=read(f)
            assert d['spec']==spec and sha(p)==d['file']
            totals.extend(d['table']);files[t]=sha(f)
            print(utc(),t,round(monotonic()-start,2),flush=True)
        publish(DONE,dict(spec=spec,files=files,table=table(DONE.with_suffix('.csv'),totals),
              seconds=monotonic()-start,utc=utc()))
    d=read(DONE)
    assert d['spec']==spec and d['table']==sha(DONE.with_suffix('.csv'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['screen'])
    p.parse_args()
    run()
