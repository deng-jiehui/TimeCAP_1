"""Exchange a whole report for a named measurement without inventing a return for missing information."""
from value_replyloss import (SEED,SEEDS,TASKS,OUT,CACHE,SETUP,DAY,AIR,H,FMT,UTC,ADDRESS,date,datetime,
    timedelta,ArgumentParser,sha,sha256,read,Path,publish,digest,utc,table,save,np,data,lru_cache,Counter,
    defaultdict,requests,io,re,zipfile,monotonic,sleep,SITES,REGIONS,locations,QUANT,PRODUCTS,CACHE_,
    ARCHIVE,OUTPUT,MARK,BEFORE,MINUTE,file,validated,raw,
    LAG,Issue,seconds,clean,issue,late,receipt,verify,
    GROUPS,SIGNED,LEVELS,geography,matrix,save_npz,
    district,stations,signals,ticket,CHECK,EXTRA,
    ISSUED,OBSERVED,TAG,ASSET,DERIVATIVE,TURN,LAGS,OFFERS,ABOUT,mark,offer,responses,
       training,stats,vote,SPEC,informative,STAMP,state,posterior,base,PRIOR,PRIMARY,CLOUD,EARLY,TRAIN,
       CLOSE,PHASES,UNIT,EPSILON,SPACE,MATCHED,entrance,ledger,cuts,subset,MAXIMUM,moved,bids,PURCHASE,
       TOL,possible,ENOUGH,weights,amounts,pay,metadata,write_file,normal,MIN,EPS,RIDGE,control,START,
       TRAIN_WIDTH,STAGES,ROOT_,FIRST_PASS,ALIGNED,PANEL,DATES,prior,combine,select as subset_,
       eligible,records,packets,valid,centered,batches,enabled,earned,current)
from value_actionloss import infer
from value_replyloss import history,EPS_ABS
import value_actionloss,value_replyloss

WORK=OUTPUT/'quantity'
LOG=WORK/'claims.json'


def names(t):
    return [dict(key=d['key'],column=v,source=j,unit=i,kind=d['kind'])
           for j,d in enumerate(offer()[t])for i,v in enumerate(d['columns'])]


def replay(t):
    x,_=records(t)
    z=combine(t);p=z['p'].mean(0)
    logs=[]
    for before,j in batches(z):
        d,h=infer(p[before],z['y'][before],x[before],p[j],x[j])
        logs.append(dict(index=j,through=np.full(len(j),max(z['end'][before])),shift=d,hit=h))
    r={k:np.concatenate([v[k]for v in logs])for k in logs[0]}
    p_=subset_(z,r['index'])
    assert np.all(r['through']<p_['times'])
    np.testing.assert_array_equal(r['index'],earned(t)['index'])
    assert len(names(t))==x.shape[1]and not np.any(r['shift'][~r['hit']])
    return r|dict(ids=p_['ids'],phase=p_['phase'],**pay(p_,r['shift']))


def counts(d):
    use=d['phase']
    k=len(np.unique(use))
    assert k==2
    return [{u:v[use==g].sum(0)for u,v in d.items()if u in ('net','brier','hit','active')}
            for g in range(k)]


def flags(d):
    return [(r['net']>=-EPS_ABS)&(r['brier']>TOL)&(r['active']>=ENOUGH)for r in counts(d)]


def export(t,d):
    labels=names(t)
    u=flags(d);totals=counts(d)
    for j,row in enumerate(labels):
        fields=dict(task=t,quantity=j,**row)
        for g,(mask,b)in enumerate(zip(u,totals,strict=True)):
            fields.update({k+str(g):float(v[j])for k,v in b.items()})
            fields['stable'+str(g)]=int(mask[j])
        yield fields


def config():
    return dict(seeds=list(SEEDS),seed=SEED,inventory=sha(ABOUT),source=sha(Path(__file__)),
       history=sha(ALIGNED),minimum=ENOUGH,components=[sha(Path(v.__file__))for v in
        (value_actionloss,value_replyloss)])


def run():
    tic=monotonic();cfg=config();history()
    if LOG.exists():validated_();return
    files={};rows=[]
    for t in TASKS:
        if not enabled(t):continue
        m=WORK/(t+'.json');f=m.with_suffix('.npz')
        if not m.exists():
            d=replay(t)
            write_file(f,d)
            publish(m,dict(spec=cfg,file=sha(f),rows=list(export(t,d))))
        a=read(m)
        assert a['spec']==cfg and a['file']==sha(f)
        files[t]=sha(m);rows+=a['rows']
        print(utc(),t,len(a['rows']),sum(v['stable0']*v['stable1']for v in a['rows']),flush=True)
    publish(LOG,dict(spec=cfg,files=files,table=table(LOG.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def validated_():
    m=read(LOG)
    assert m['spec']==config()and m['table']==sha(LOG.with_suffix('.csv'))
    return m


@lru_cache(7)
def quantities(t):
    a=validated_()
    if t not in a['files']:return {}
    f=WORK/(t+'.json');p=f.with_suffix('.npz')
    assert a['files'][t]==sha(f)and sha(p)==read(f)['file']
    with np.load(p,allow_pickle=False)as r:return dict(r)


def measured(t,s,lag=0):
    assert s in PHASES
    if not enabled(t):return current(t,s,lag)
    a=combine(t)
    z=prior(t,s);x,b=records(t)
    d=responses(t,s,lag)
    np.testing.assert_array_equal(z['ids'],d['ids'])
    np.testing.assert_array_equal(b,d['offset'])
    assert max(a['end'])<min(z['times'])
    return infer(a['p'].mean(0),a['y'],x,z['p'].mean(0),d['x'])


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
