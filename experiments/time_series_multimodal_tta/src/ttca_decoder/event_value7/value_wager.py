"""Prequential price of an actual named measurement beyond the routine information at that time."""
from value_data import (np,Path,read,sha,digest,monotonic,utc,publish,save_npz,table,ArgumentParser,
   SEED,SEEDS,TASKS,SPEC,OUT,CACHE,DAY,lru_cache,Counter,defaultdict,data,SETUP,
   training,vote,stats,prefix,input_path,limits)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_pricedesk import (SHELF,AREA_,SIGNED,PREVIOUS,CASH,OPTION,ADDED,EARLY,TRAIN,CLOSE,
       PHASES,ALL,catalogue,get,DELIVERY)
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_purchases import weights,value,ENOUGH,post_value
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_firmness import origin,PRIOR,PRIMARY
from value_backcast import delivery,absent,moved
from value_reachability import band,possible
import value_entrant,value_pricedesk,value_actionloss,value_purchases,value_assimilate

COST=AREA_/'measure'
PAID=COST/'complete.json'
FEE='half square loss improvement vs not buying, net vote changes, class support'
PARTS=(EARLY,TRAIN)
VALUES=('clock','settled','block','index','brier','net','delta','active','available','p','pred','truth')
PRECISION=1.e-10


def joined(t):
    a,b=(state(t,s)for s in PARTS)
    axis=('p','pred','slope','off')
    z={k:np.concatenate((a[k],b[k]),axis=1 if k in axis else 0)
       for k in ('ids','ix','times','start','end',*axis)}
    assert np.all(np.diff(z['ix'])>0)and np.all(np.diff(z['times'])>=0)
    z['first']=len(a['ix'])
    return z


def setup(t):
    z=joined(t)
    roster,_,raw=catalogue(t)
    x=raw['x'][z['ix']]
    keep=np.flatnonzero(z['end']<state(t,CLOSE)['times'].min())
    assert np.array_equal(keep,np.arange(len(keep)))
    assert len(keep) and z['ix'][keep].max()<limits(t)[0]
    y=np.full(len(z['ix']),-1,int)
    if t in informative():y[keep]=prefix(input_path(t),'train_y',limits(t)[0]).ravel()[z['ix'][keep]]
    return z,x,y,keep,roster


def frames(z,keep):
    # Feed the query writer only earnings settled before the second part starts.
    clock=int(z['times'][z['first']])
    for segment in range(2):
        group=keep[z['end'][keep]<clock]if not segment else keep[keep>=z['first']]
        begin=len(group)*START//TRAIN_WIDTH if not segment else 0
        for j in range(begin,len(group),UNIT):
            now=group[j:j+UNIT]
            ids=keep[z['end'][keep]<z['times'][now[0]]]
            if len(ids)<UNIT:continue
            assert np.all(ids<now.min())
            yield segment,ids,now


def account(t):
    z,x,y,keep,details=setup(t)
    p=z['p'].mean(0)
    skip=t not in informative()
    logs=[]
    for s,before,now in frames(z,keep):
        if not skip:
            assert np.min(y[before])>=0 and np.min(y[now])>=0
            step,active=infer(p[before],y[before],x[before],p[now],x[now])
            g,f=evaluate(z,now,step,y)
        else:
            shape=len(now),len(details)
            g=np.zeros(shape);f=g.copy()
            step=np.zeros((*shape,p.shape[1]));active=g>0
        logs.append(dict(block=np.full(len(now),s),clock=z['times'][now],settled=z['end'][now],
           through=np.full(len(now),z['end'][before].max()),index=now,brier=g,net=f,delta=step,
           active=active,available=np.isfinite(x[now]),p=p[now],pred=z['pred'][:,now].T,truth=y[now]))
    out={k:np.concatenate([d[k]for d in logs])for k in logs[0]}
    assert np.all(out['clock']>out['through'])
    assert out['settled'][out['block']==0].max()<out['clock'][out['block']==1].min()
    assert (out['net'][~out['active']]==0.).all()and not (out['active']&~out['available']).any()
    return out


def params():
    return dict(code=sha(Path(__file__)),library=sha(SIGNED),base=sha(STAMP),
        cutoff=[START,TRAIN_WIDTH],block=UNIT,support=ENOUGH,contract=FEE,
        seed=SEED,seeds=list(SEEDS),dependencies=[sha(Path(v.__file__))for v in
               (value_entrant,value_pricedesk,value_actionloss,value_purchases,value_assimilate)])


def utility(g,mask):
    ones=np.ones((1,int(mask.sum())))
    return value(g['brier'][mask],g['net'][mask],g['active'][mask],ones)[0][0]


def report(t,g):
    items,_,_=catalogue(t)
    ok=g['block']==0;rows=[]
    first,second=utility(g,ok),utility(g,~ok)
    for i,d in enumerate(items):
        rec=dict(task=t,index=i,source=d['source'],family=d['family'],field=d['field'],
                window=d['window'],summary=d['summary'],initial=first[i],later=second[i],
                eligible=bool(first[i]>EPSILON and second[i]>EPSILON))
        for tag,f in (('first',ok),('later',~ok)):
            rec[tag+'_asked']=int(f.sum())
            rec[tag+'_active']=int(g['active'][f,i].sum())
            rec[tag+'_brier']=float(g['brier'][f,i].sum())
            rec[tag+'_net']=float(g['net'][f,i].sum())
        rows.append(rec)
    return rows


def run():
    cfg=params();tic=monotonic()
    if PAID.exists():assert read(PAID)['spec']==cfg;return
    log={};rows=[]
    for t in TASKS:
        a=COST/(t+'.json');f=a.with_suffix('.npz')
        if not a.exists():
            g=account(t)
            if not f.exists():save_npz(f,**g)
            else:
                with np.load(f,allow_pickle=False)as prev:
                    for k,v in g.items():np.testing.assert_array_equal(prev[k],v)
            publish(a,dict(spec=cfg,file=sha(f),rows=report(t,g)))
        x=read(a);assert x['spec']==cfg and x['file']==sha(f)
        rows+=x['rows'];log[t]=sha(a)
        print(utc(),t,len(x['rows']),sum(r['eligible']for r in x['rows']),round(monotonic()-tic,2),flush=True)
    publish(PAID,dict(spec=cfg,hashes=log,rows=table(PAID.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))


@lru_cache(7)
def prices(t):
    m=read(PAID);f=COST/(t+'.json');p=f.with_suffix('.npz')
    assert m['spec']==params()and m['hashes'][t]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as g:return dict(g)


if __name__=='__main__':ArgumentParser().parse_args();run()
