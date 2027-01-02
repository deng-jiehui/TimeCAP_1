"""Change only the TV source, then allow learning on that source and finally new purchase decisions."""
from value_clippingtrial import (np,Path,SEED,SEEDS,OUT,TASKS,ArgumentParser,read,sha,publish,table,utc,
    monotonic,write_file,CLOSE,mark,result,pick,strict,train,new_prior,forecast,INVENTORY,side,REFERENCE,
    NAMES,PROVIDERS,desk,observed,BASES,OPEN,market,mandate,requested,FULL,SAME,SAME_SEM,SAME_STAT,
    BROAD,FORCE,NO_AUTO,REDACT,NOBROADCAST,ROOT,MEAN,PRIMARY,PRIOR,freeze,review_calibration,
    pairs,evaluate,past,TRIAL as ORIGINAL,value_clippingtrade as trade,value_clippingreceipt as receipt)
from value_clippingtrade import agenda,appoint,price_data
from value_clippingreceipt import decode,grid
from unittest.mock import patch
import value_clippingtrial,value_clippingdesk,value_airedwords,value_trials

WIRE='CNN'
ALTERNATE=INVENTORY+(WIRE,)
CHANNELS={'national':ALTERNATE,'print':INVENTORY}
TRIAL='second_station'
BASE=ROOT/TRIAL
BASELINE=BASES+(FULL,SAME,SAME_SEM,SAME_STAT,BROAD,FORCE,NOBROADCAST,NO_AUTO,REDACT)
REGIMES=(FULL,SAME,SAME_SEM,SAME_STAT,BROAD,FORCE)
SCHEDULES=('swap','national','print','learn','direct')
CHECKS=('words','cost','pages','blocks','extent','latest')


def comparisons():
    groups=[]
    for prefix in SCHEDULES:
        rest=[MEAN,FULL,prefix+'_'+SAME,prefix+'_'+SAME_SEM,prefix+'_'+BROAD,prefix+'_'+FORCE]
        if prefix=='swap':rest.append(NOBROADCAST)
        if prefix=='national':rest.extend(['swap_'+FULL,'print_'+FULL])
        if prefix=='learn':rest.extend(['national_'+FULL,'direct_'+FULL])
        if prefix=='direct':rest.append('print_'+FULL)
        groups.append(','.join([prefix+'_'+FULL,*rest]))
    return groups


def setting():
    return dict(owner=sha(Path(__file__)),release=TRIAL,seed=SEED,seeds=list(SEEDS),
        sources={k:sha(side(k))for k in PROVIDERS+(WIRE,)},baseline=sha(trade.DONE),
        clocks=REFERENCE,parts=list(SCHEDULES),controls=list(REGIMES),tests=comparisons(),
        deps=[sha(Path(m.__file__))for m in (trade,receipt,value_clippingtrial,value_clippingdesk,
                                           value_airedwords,value_trials)])


def fit():
    tic=monotonic();cfg=setting();f=BASE/'fit.json'
    if not f.exists():
        files={}
        for name,sources in CHANNELS.items():
            for t in TASKS:
                json_path=BASE/name/(t+'.json');p=json_path.with_suffix('.npz')
                if not json_path.exists():
                    _,queries,_=market(t)
                    z=train(t)
                    a=price_data(z,observed(desk(z,REFERENCE,sources),queries),queries)if queries else dict(
                        gain=np.empty((0,0)),coeff=np.empty((0,2)))
                    write_file(p,a)
                    publish(json_path,dict(cfg=cfg,file=sha(p),history=len(z['times']),queries=len(queries)))
                x=read(json_path);assert x['cfg']==cfg and x['file']==sha(p)
                files[name+'_'+t]=sha(json_path)
                print(utc(),name,t,x['queries'],round(monotonic()-tic,2),flush=True)
        publish(f,dict(cfg=cfg,files=files,elapsed=monotonic()-tic,utc=utc()))
    assert read(f)['cfg']==cfg


def fitted(t,name):
    p=BASE/name/(t+'.npz');f=p.with_suffix('.json')
    h=read(BASE/'fit.json')
    assert h['cfg']==setting()and h['files'][name+'_'+t]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as d:return dict(d)


def bids(z,t,book,stored):
    b,a=forecast(z)
    np.testing.assert_equal(b,stored['b']);np.testing.assert_equal(a,stored['a'])
    out=appoint(b,a,*book[:2],*agenda(t,z,book[2]))
    return {k:out[k][0]for k in REGIMES}


def lock(s):
    now=monotonic()
    cfg=dict(definition=setting(),stage=s,legacy=sha(mandate(s)),prices=sha(BASE/'fit.json'),
             trial=sha(mark(ORIGINAL,s)))
    f=BASE/s/'scheduled.json'
    if not f.exists():
        files={}
        for t in TASKS:
            p=f.parent/(t+'_buys.npz');x=p.with_suffix('.json')
            if not x.exists():
                z=new_prior(t,s);a=requested(t,s);book=market(t)
                for field in ('ids','times'):np.testing.assert_equal(a[field],z[field])
                old=dict(zip(OPEN,a['questions'],strict=True))
                v={k:np.stack([old[j]for j in REGIMES])for k in ('swap','national','print')}
                for label,key in [('learn','national'),('direct','print')]:
                    rows=bids(z,t,(*book[:2],fitted(t,key)),a)
                    v[label]=np.stack([rows[j]for j in REGIMES])
                write_file(p,dict(ids=a['ids'],times=a['times'],**v))
                publish(x,dict(cfg=cfg,file=sha(p)))
            assert read(x)['cfg']==cfg and read(x)['file']==sha(p)
            files[t]=sha(x)
        publish(f,dict(cfg=cfg,files=files,elapsed=monotonic()-now,utc=utc()))
    assert read(f)['cfg']==cfg
    return sha(f)


def schedule(t,s,z):
    f=BASE/s/'scheduled.json';p=f.parent/(t+'_buys.npz');x=p.with_suffix('.json')
    assert read(f)['files'][t]==sha(x)and read(x)['file']==sha(p)
    with np.load(p,allow_pickle=False)as d:
        for k in ('ids','times'):np.testing.assert_equal(d[k],z[k])
        return {l:{l+'_'+k:v for k,v in zip(REGIMES,d[l],strict=True)}for l in SCHEDULES}


def apply(t,z,h,book,policies,sources,change):
    def replacement(block,rule=REFERENCE,stations=None):
        return desk(block,rule,sources)
    if change:
        assert sources==ALTERNATE
        ids,c,a=grid(t,z,h,book,policies,stations=sources)
    else:
        with patch.object(receipt,'desk',replacement):
            ids,c,a=grid(t,z,h,book,policies,stations=sources)
    rows=[];items={};traces={}
    for name,q in policies.items():
        v,b,d=decode(z,ids[name],c,a[FULL],q,FULL)
        items[name]=v;traces[name]=d;rows.append(b|dict(task=t,arm=name))
    for base in {k.split('_',1)[0]for k in policies}:
        for name in (SAME,SAME_SEM,SAME_STAT):
            for field in CHECKS:
                np.testing.assert_equal(traces[base+'_'+name][field],traces[base+'_'+FULL][field])
    return items,rows,traces


def config(s):
    return dict(cfg=setting(),schedule=sha(BASE/s/'scheduled.json'),stage=s)


def suite(t,s):
    z=new_prior(t,s);h=train(t);book=market(t);q=schedule(t,s,z)
    prev=result(ORIGINAL,t,s);items={k:pick(prev,k)for k in BASELINE};rows=[];traces={}
    for k in ('pred','p'):np.testing.assert_equal(items[MEAN][k],z[k])
    for name,more in [('swap',None),('national','learn'),('print','direct')]:
        typ='national'if name=='swap'else name
        cartel=book if not more else (*book[:2],fitted(t,typ))
        queries=q[name]if not more else q[name]|q[more]
        u,r,d=apply(t,z,h,cartel,queries,CHANNELS[typ],not more)
        items.update(u);rows.extend(r);traces.update(d)
    for k in REGIMES:
        for name in ('swap','national','print'):
            tr=traces[name+'_'+k]
            np.testing.assert_equal(tr['q'],q['swap']['swap_'+k])
            if name=='print':assert tr['blocks'].sum()==0
    f=BASE/s/(t+'_receipt.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),**{k:np.stack([v[k]for v in traces.values()])
                 for k in next(iter(traces.values()))}))
        publish(f,dict(cfg=config(s),report=rows,file=sha(p)))
    assert read(f)==dict(cfg=config(s),report=rows,file=sha(p))
    return items


def run(s):
    if s=='fit':fit();return
    if s=='paired':evaluate(TRIAL,'mechanism',comparisons());return
    now=monotonic()
    lock(s);cfg=config(s)
    freeze(TRIAL,s,cfg,suite,False)
    f=BASE/s/'complete.json';entries=[];files={}
    for t in TASKS:
        x=f.parent/(t+'_receipt.json');b=read(x)
        assert b['cfg']==cfg and sha(x.with_suffix('.npz'))==b['file']
        files[t]=sha(x);entries.extend(b['report'])
    if not f.exists():
        publish(f,dict(cfg=cfg,files=files,table=table(f.with_suffix('.csv'),entries),
                trial=sha(mark(TRIAL,s)),elapsed=monotonic()-now,utc=utc()))
    x=read(f)
    assert x['cfg']==cfg and x['files']==files and sha(f.with_suffix('.csv'))==x['table']
    assert sha(mark(TRIAL,s))==x['trial']
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('fit',CLOSE,'review','paired'))
    run(p.parse_args().stage)
