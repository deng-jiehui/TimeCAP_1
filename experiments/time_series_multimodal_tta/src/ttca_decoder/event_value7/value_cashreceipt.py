"""Add the cash index to the same public catalog, only under the clocks on which it can be queried."""
from value_data import (OUT,CACHE,SEED,SEEDS,SPEC,TASKS,SETUP,np,Path,read,sha,digest,monotonic,
                      utc,publish,save_npz,table,ArgumentParser,DAY,lru_cache,Counter,defaultdict,data)
from value_sources import save
from value_tickbook import timeline
from value_barview import open_ as us_open
from value_tapetime import LOCAL_ZONE
from datetime import datetime,timezone,timedelta
from urllib.parse import urlparse
from fcntl import flock,LOCK_EX,LOCK_NB
import hashlib,time,re,json,os,requests

from value_crossmarket import HOST,UNIT,call
import value_crossmarket,tempfile,io,csv
from value_cashsource import (STORE,AREA,DATASET,REVISION,ITEM,FILE,SCALE,SIGNED,VENDOR,DAILY,TARGET,reference,validate)
from value_marketclock import BEGIN,MINUTE,REPORT,LAG,OFFSETS,minutes,prices,permit,PRIMARY as SPY
from value_dailychain import market_clocks,HORIZON
from value_fundindex import WINDOW,METRICS,SIZES,axis,fill,values,archive
from zoneinfo import ZoneInfo
import value_fundindex,value_marketclock,value_cashsource
import pandas as pd
from value_cashclock import (CENTRAL,CLOSE_TEST,INDEX,ALLOWED,FIELDS,LOG,PRIVATE,VINTAGE,TAPE,metric,
    cash,clear,pass_,unique_rows)
from value_pricedesk import (EARLY,TRAIN,CLOSE,PHASES,ALL,catalogue,get,DELIVERY,MEASURES,attach,
        CYCLE,encode,check,mapping,SIGNED as EARLIER)
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_purchases import weights,value,ENOUGH
from value_wager import (setup,frames,prices as before,PAID,utility)
from value_marketlink import TARGET as QUESTIONS,assigned
import value_pricedesk,value_cashclock,value_wager,value_marketlink,value_actionloss

ENTRY=AREA/'rewards'
FEE=ENTRY/'complete.json'
CLASS='cash_index'
TITLE='S&P 500 US stock index level, regular trading hours'
FEATURES=('x','at','bill','n')


def added(u,extra):
    _,visible=mapping(cash()['times'],u['times'])
    if not visible.any():return
    for key in ALLOWED:
        for size in SIZES:
            label=dict(family=CLASS,service='intraday',source=INDEX,title=TITLE,
                field=key,quantity=MEASURES[key],summary='observed',feature=ALLOWED.index(key),
                window=size,axis='retrospective',timing=CYCLE,product=0)
            yield label,*attach(u,metric(key,size,extra))


@lru_cache(14)
def extended(t,extra=0):
    assert extra in (0,60)
    u=data(t)
    proposals=list(added(u,extra))
    if not proposals:
        empty=np.zeros((len(u['times']),0))
        return [],dict(x=empty,at=empty.astype(int),bill=empty.astype(int),n=empty.astype(int))
    meta,result=encode(proposals)
    check(*result.values(),u['times']-extra*MINUTE)
    return meta,result


def account(t):
    z,old,y,keep,roster=setup(t)
    names,d=extended(t)
    p=z['p'].mean(0)
    x=d['x'][z['ix']]
    a=before(t)
    if not names:return {}
    if t not in informative():return {}
    logs=[]
    for segment,prior,now in frames(z,keep):
        assert np.min(y[prior])>=0 and np.min(y[now])>=0
        step,active=infer(p[prior],y[prior],x[prior],p[now],x[now])
        g,f=evaluate(z,now,step,y)
        logs.append(dict(block=np.full(len(now),segment),clock=z['times'][now],settled=z['end'][now],
           through=np.full(len(now),z['end'][prior].max()),index=now,brier=g,net=f,delta=step,
           active=active,available=np.isfinite(x[now]),p=p[now],pred=z['pred'][:,now].T,truth=y[now]))
    out={k:np.concatenate([d[k]for d in logs])for k in logs[0]}
    for k in ('clock','settled','index','block','p','truth'):
        np.testing.assert_array_equal(out[k],a[k])
    assert (out['clock']>out['through']).all()
    assert (out['net'][~out['active']]==0.).all()and not (out['active']&~out['available']).any()
    return out


def config():
    return dict(script=sha(Path(__file__)),baseline=sha(PAID),earlier=sha(EARLIER),eligibility=sha(STAMP),
         index=sha(VINTAGE),seed=SEED,seeds=list(SEEDS),columns=list(ALLOWED),windows=list(SIZES),
         dependencies=[sha(Path(m.__file__))for m in (value_wager,value_pricedesk,value_cashclock,value_actionloss)])


def release():
    init=monotonic();cfg=config()
    if FEE.exists():assert read(FEE)['spec']==cfg;return
    files={};report=[]
    for t in TASKS:
        f=ENTRY/(t+'.json');file=f.with_suffix('.npz')
        if not f.exists():
            x=account(t)
            if file.exists():
                with np.load(file,allow_pickle=False)as a:
                    for k,v in x.items():np.testing.assert_array_equal(a[k],v)
            else:save_npz(file,**x)
            publish(f,dict(spec=cfg,cache=sha(file)))
        assert read(f)['spec']==cfg and sha(file)==read(f)['cache']
        files[t]=sha(f)
        with np.load(file,allow_pickle=False)as source:x=dict(source)
        if not x:continue
        first=x['block']==0
        a=utility(x,first);b=utility(x,~first)
        for j,r in enumerate(extended(t)[0]):
            report.append(dict(task=t,field=r['field'],window=r['window'],early=float(a[j]),
                late=float(b[j]),both=bool(a[j]>EPSILON and b[j]>EPSILON),
                n=int(x['active'][:,j].sum()),net=float(x['net'][:,j].sum())))
        print(utc(),t,int(((a>EPSILON)&(b>EPSILON)).sum()),len(a),flush=True)
    publish(FEE,dict(spec=cfg,files=files,summary=table(FEE.with_suffix('.csv'),report),
             seconds=monotonic()-init,utc=utc()))


@lru_cache(7)
def merged(t):
    f=ENTRY/(t+'.json');file=f.with_suffix('.npz')
    a=read(FEE);assert a['spec']==config()and sha(f)==a['files'][t]and sha(file)==read(f)['cache']
    with np.load(file,allow_pickle=False)as d:extra=dict(d)
    z,x0,y,keep,roster=setup(t)
    g=before(t)
    if not extra:return z,x0,y,keep,roster,g
    fields,u=extended(t)
    x=np.column_stack((x0,u['x'][z['ix']]))
    enriched={k:np.concatenate([g[k],extra[k]],axis=1)for k in ('brier','net','active','available','delta')}
    return z,x,y,keep,roster+fields,g|enriched


def readout(t,s,extra=0):
    meta,observations=get(t,s,extra==60)
    if t not in informative():return meta,observations
    fields,u=extended(t,extra)
    z=state(t,s)
    loaded={k:np.column_stack([observations[k],u[k][z['ix']]])for k in FEATURES}
    check(*loaded.values(),z['times'])
    return meta+fields,loaded


if __name__=='__main__':ArgumentParser().parse_args();release()
