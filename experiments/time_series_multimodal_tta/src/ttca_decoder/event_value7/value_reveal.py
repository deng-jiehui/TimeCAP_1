"""Learn reusable one-publication interventions. Fit in time, precompute all alternatives once for fair comparison."""
from value_probes import (columns_at,ROOT as PARENT,TASKS,SEED,SEEDS,SPEC,OUT,AREA,np,data,Path,read,sha,
      MARK,load,normalize,utc,monotonic,publish,table,save_npz,digest,ArgumentParser,lru_cache,defaultdict,
      OLD,FIXED_EQUIVALENT,ExtraTreesClassifier,sklearn,metrics,posterior,training,permutation,vote,stamp,state,MIN)
from value_branches import infer
from value_skills import limit
from value_data import stats
from scipy.linalg import eigh
from importlib.metadata import version
import value_branches,value_probes,value_exposures

ROOT=AREA/'reveal'
MODEL=dict(n_estimators=192,min_samples_leaf=5,max_features='sqrt',n_jobs=1,criterion='entropy')
RANK=12
EPS=1.e-9
PHASES=('fit','cal','review')
FLAGS=('ids','ix','available','keys','position','times')


def shrink(rows,raw):
    width=rows.shape[1]
    if width<=RANK:return rows,raw
    # Keep one small coordinate block per publisher. No training responses enter this basis.
    lam,v=eigh(rows.T@rows,subset_by_index=[width-RANK,width-1])
    used=v[:,lam>EPS]
    return rows@used,raw@used


def prepare(t,s):
    z,d,ix,y,base,new=columns_at(t,s)
    history=[];now=[];keys=[];pos=[];column=[];times=[];availability=[]
    assert len(np.unique(y))==z['p'].shape[-1]
    for j,(family,channel,issuer,title)in enumerate(d['records']):
        if family==FIXED_EQUIVALENT or channel in OLD:continue
        actual=d['matrix'][:,d['group']==j]
        count=np.isfinite(actual[ix]).sum(0)
        good=(count>=MIN)&(np.nan_to_num(np.nanmax(np.where(count>=MIN,actual[ix],0.),axis=0))>
                           np.nan_to_num(np.nanmin(np.where(count>=MIN,actual[ix],0.),axis=0)))
        if not good.any():continue
        r=actual[:,good]
        q=r[ix];test=r[z['ix']]
        a,b=normalize(q,test)
        if not a.shape[1]:continue
        live=np.isfinite(test).any(1)
        a,b=shrink(a,b)
        if not a.shape[1]:continue
        b[~live]=np.nan
        time=d['time'][z['ix'],j]
        assert np.all(time[live]>0)and np.all(time[live]<=z['times'][live])
        column.extend([len(keys)]*a.shape[1])
        history.append(a);now.append(b)
        times.append(time);availability.append(live)
        keys.append([family,channel,issuer,title]);pos.append(j)
    X=np.column_stack([base,*history])
    opening=np.column_stack(now)
    position=np.r_[np.full(base.shape[1],-1),np.array(column)]
    assert np.isfinite(X).all() and np.isfinite(new).all()
    layout=dict(ids=z['ids'],ix=z['ix'],available=np.column_stack(availability),keys=np.array(keys),
                position=np.array(pos),times=np.column_stack(times))
    return z,X,y,new,opening,position,layout,ix


def estimate(t,s):
    z,X,y,u,x,groups,layout,ix=prepare(t,s)
    g=len(layout['keys'])
    info=[]
    for i,seed in enumerate(SEEDS):
        estimator=ExtraTreesClassifier(random_state=seed,**MODEL).fit(X,y)
        r=infer(estimator,u,x,groups,z['off'][i],z['slope'][i],g)
        not_received=~layout['available']
        b=np.broadcast_to(r['base'][:,None],r['opened'].shape)
        np.testing.assert_allclose(r['opened'][not_received],b[not_received],atol=1.e-8)
        r['opened'][not_received]=b[not_received]
        info.append(r)
    pack={k:np.stack([row[k]for row in info])for k in info[0]}
    setup=dict(history=digest(data(t)['ids'][ix].tolist()),n=len(y),last=int(data(t)['end'][ix].max()),
          first=int(min(z['times'])),shape=list(X.shape),issuers=g,terms=np.bincount(groups[groups>=0]).tolist())
    assert setup['last']<setup['first']
    return dict(**layout,**pack),setup


def mark(s):return ROOT/s/'complete.json'


def config(s):
    return dict(software=[sha(Path(v.__file__))for v in (value_branches,value_probes,value_exposures)]+
         [sha(Path(__file__))],stage=s,origin=sha(stamp(s)),library=sha(MARK),sklearn=sklearn.__version__,
         numba=version('numba'),seed=SEED,seeds=list(SEEDS),model=MODEL,rank=RANK,minimum=MIN)


def generate(s):
    start=monotonic();cfg=config(s)
    path=mark(s)
    if path.is_file():
        for t in TASKS:published(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        flag=path.parent/(t+'.json')
        dest=flag.with_suffix('.npz')
        if flag.is_file():
            rec=read(flag)
            assert rec['cfg']==cfg and rec['file']==sha(dest)
        else:
            tick=monotonic()
            d,params=estimate(t,s)
            if dest.exists():
                with np.load(dest,allow_pickle=False)as f:
                    for k,v in d.items():np.testing.assert_array_equal(f[k],v)
            else:save_npz(dest,**d)
            rec=dict(cfg=cfg,data=params,file=sha(dest),utc=utc(),seconds=monotonic()-tick)
            publish(flag,rec)
        files[t]=sha(flag)
        print(utc(),s,t,rec['data']['issuers'],rec['data']['shape'],round(rec['seconds'],2))
    publish(path,dict(cfg=cfg,files=files,utc=utc(),seconds=monotonic()-start))


@lru_cache(21)
def published(t,s):
    path=mark(s);r=read(path)
    assert r['cfg']==config(s)
    meta=path.parent/(t+'.json');dest=meta.with_suffix('.npz')
    assert r['files'][t]==sha(meta)and read(meta)['file']==sha(dest)
    with np.load(dest,allow_pickle=False)as f:d=dict(f)
    z=state(t,s)
    for k in ('ids','ix'):np.testing.assert_array_equal(z[k],d[k])
    assert read(meta)['data']['last']<min(z['times'])
    return z,d


def baseline(t,s):
    z,d=published(t,s)
    y=training(t)[z['ix']]
    rows=[]
    for tag in ('base','complete'):
        p=d[tag]
        dec=posterior(z,p)
        record=metrics(z,y,dec,p)
        row=dict(task=t,arm=tag,n=len(y),**record)
        if s=='fit':
            k=p.shape[-1]
            if len(np.unique(y))==k:
                row.update(permutation(y,vote(dec,k),k))
            else:
                row.update(role='negative control',permutations=0,permutation_p=1.,
                          predicted=np.bincount(vote(dec,k),minlength=k).tolist())
        rows.append(row)
    return rows


def check(s):
    assert s in ('fit','cal')
    path=mark(s).parent/'baseline.json'
    if path.exists():
        assert read(path)['input']==sha(mark(s))
        return
    start=monotonic()
    values=[]
    for t in TASKS:
        a,b=baseline(t,s)
        print(t,'base -> all',*(round(d['macro_f1']*100,2)for d in (a,b)),
             *(round(a[k],4)for k in ('kappa','ba')),a.get('permutation_p',''))
        values.extend([a,b])
    publish(path,dict(input=sha(mark(s)),table=table(path.with_suffix('.csv'),values),
             seconds=monotonic()-start,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    a=p.parse_args()
    generate(a.stage)
    if a.stage!='review':check(a.stage)
