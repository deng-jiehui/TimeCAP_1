"""External event measurements with timestamp, subject, and vintage. No task-dependent ranking rule."""
from value_quoteissue import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,cuts,datetime,UTC,PLACE,CACHE_,
    PROXIES,OTHER,write_file,DELAY,CLOCKS,record,bars,take,input_path,prefix,limits,OFFSET,LAG,H,
    aligned,previous,LINK,NOTE,FRESH,setup,stage_times,metric,METRICS,PUBLIC,SCALE,WINDOWS,METHOD,
    SNAPSHOT,NORMAL,OLDER,OLD,REPLICA,GROUPS,LAGS,COUNTERPARTS,panel)
from value_contrastbase import (train,new_prior,eligible,CLOSE,TRAIN,SEAL,ADDED,mark,result,pick,strict,
    posterior,control,locate,partition,venues,source,select,MEAN,MAXIMUM,MIN,RIDGE,ENOUGH,TOL)
from value_supplements import REGISTER
from value_data import PARTS
from value_peerfeeds import COVERAGE
import value_quoteissue,value_contrastbase,value_supplements,value_peerfeeds

VAULT=OUT/'confirmed_events'
HOME=CACHE/'confirmed_events'
FINISH=VAULT/'observed'/'sensors.json'
EARLIER='f114dffb7f5069a159f2722c00bc4013c9c625e0c0613f5184a8aa7e393d1f79'
SCHEDULE=(TRAIN,CLOSE,'review')
TICK='dealer'
MAIN='group'
REPORT='individual'
CENTRE='centre'
SCALE_SPEC=['report value','report mean','publisher dispersion']
FOLD=0


def setup_():
    return dict(module=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),quotes=sha(SNAPSHOT),
      labels='no response labels',training=sha(SEAL),publishers=sha(REGISTER),versions=list(GROUPS),
      times=list(SCHEDULE),shares=SCALE_SPEC,minimum=MIN,settle=DELAY,
      code=[sha(Path(m.__file__))for m in (value_contrastbase,value_quoteissue,value_supplements,value_peerfeeds)])


@lru_cache(21)
def rows(t,s):
    if s==TRAIN:return train(t)
    return new_prior(t,s)


def fields(cards,ids,service):
    x=cards['x'][ids].astype(float);span=cards['span'][ids].astype(np.int64)
    stamp=cards['when'][ids].astype(np.int64)
    times=cards['times'][ids]
    assert np.all(stamp<times[:,None])and np.array_equal(span>0,np.isfinite(x))
    assert np.all((stamp>0)[:,:,None]|(span==0))
    for j,name in enumerate(cards['names']):
        for k,q in enumerate(cards['quantity']):
            ok=span[:,j,k]>0
            meta=dict(service=service,subject=str(name),quantity=str(q),stat=REPORT,
                      role=CENTRE if cards['central'][j]else REPORT,unit=j,field=k)
            yield meta,x[:,j,k],np.where(ok,stamp[:,j],0),ok.astype(np.int64)
    if len(cards['names'])<2:return
    for k,q in enumerate(cards['quantity']):
        valid=span[:,:,k]>0
        # An older print from a non-reporting member must not be blended into a newly issued group.
        recent=np.max(np.where(valid,stamp,0),axis=1)
        same=valid&(recent[:,None]==stamp)
        longest=np.max(np.where(same,span[:,:,k],0),axis=1)
        m=same&(span[:,:,k]==longest[:,None])
        n=m.sum(1);v=x[:,:,k]
        mean=np.where(m,v,0.).sum(1)/np.maximum(n,1)
        dev=np.sqrt(np.where(m,(v-mean[:,None])**2,0.).sum(1)/np.maximum(n,1))
        for label,val in [('mean',mean),('dispersion',dev)]:
            ok=n>=2
            meta=dict(service=service,subject='simultaneous reports',quantity=str(q),stat=label,
                      role=MAIN,unit=-1,field=k)
            yield meta,np.where(ok,val,np.nan),np.where(ok,recent,0),ok.astype(np.int64)


def exchange(timeline,version):
    x=panel(timeline,version)
    for j,s in enumerate(PROXIES):
        for h,period in enumerate(WINDOWS):
            for i,desc in enumerate(METRICS.values()):
                timing='last '+str(period)+' hours'if period else 'since last 06 UTC'
                meta=dict(service=TICK,subject=PUBLIC[s],quantity=timing+' '+desc,
                        stat=REPORT,role=REPORT,unit=j,field=h*len(METRICS)+i)
                pay=x['ticks'][:,j,h];at=np.where(pay>0,x['ms'][:,j]//1000,0)
                assert np.all(at<timeline)
                yield meta,x['x'][:,j,h,i],at,(pay>0).astype(np.int64)


def compose(t,version,active):
    timeline=np.concatenate([rows(t,s)['times']for s in SCHEDULE])
    md=[];values=[];charges=[];stamps=[]
    def append(iterator):
        for rec,x,at,cost in iterator:
            if active is not None and len(md)not in active:md.append(rec);continue
            md.append(rec);values.append(x);charges.append(cost);stamps.append(at)
    if t in eligible():
        idx=np.concatenate([locate(t,rows(t,s))for s in SCHEDULE])
        for service in venues(t):
            # Report vintage is fixed here. A lag intervention affects only the second quote archive.
            a=source(t,service)
            np.testing.assert_equal(a['times'][idx],timeline)
            append(fields(a,idx,service))
        append(exchange(timeline,version))
    if not values:
        return md,np.empty((len(timeline),0)),np.zeros((len(timeline),0),int),np.zeros((len(timeline),0),int)
    x=np.stack(values,1);c=np.stack(charges,1);at=np.stack(stamps,1)
    assert np.array_equal(np.isfinite(x),c>0)and np.array_equal(at>0,c>0)
    assert np.all(at<timeline[:,None])
    return md,x,c,at


def save(t):
    a,b,_,_=partition(rows(t,TRAIN))
    md,x,c,w=compose(t,NORMAL,None)
    # Only A may decide which columns are listed. No information on later coverage is used.
    good=np.isfinite(x[a]);count=good.sum(0)
    hi=np.where(good,x[a],-np.inf).max(0);lo=np.where(good,x[a],np.inf).min(0)
    ids=np.flatnonzero((count>=MIN)&(hi>lo))
    items=[md[j]|dict(position=i,support=int(count[j]))for i,j in enumerate(ids)]
    y=dict(times=np.concatenate([rows(t,s)['times']for s in SCHEDULE]),
         ids=np.concatenate([rows(t,s)['ids']for s in SCHEDULE]),
         tags=np.concatenate([np.full(len(rows(t,s)['ids']),s)for s in SCHEDULE]),
         x=x[:,ids],cost=c[:,ids],stamp=w[:,ids])
    market=np.array([r['service']==TICK for r in items],bool)
    changed={int(j)for j in ids[market]}
    y['quotes']=np.flatnonzero(market)
    if changed:
        for v in GROUPS[1:]:
            meta,u,p,h=compose(t,v,changed)
            assert md==meta
            y[v+'_x']=u;y[v+'_stamp']=h;y[v+'_cost']=p
    return items,y


def paths(t):return FINISH.parent/(t+'.json'),HOME/'observed'/(t+'.npz')


def restore(t,cfg):
    # Old partial files never used the receipt size for selection or prediction. The field
    # contained coverage bitmasks, not counts. Reuse valid observations and timestamps only.
    f=VAULT/(t+'.json')
    if not f.exists():return save(t)
    d=read(f);p=HOME/(t+'.npz')
    assert not FINISH.exists()and d['cfg']==(cfg|dict(module=EARLIER))and sha(p)==d['sha']
    with np.load(p,allow_pickle=False)as v:u=dict(v)
    assert not len(u['quotes'])and np.array_equal(u['cost']>0,np.isfinite(u['x']))
    assert np.array_equal(u['stamp']>0,u['cost']>0)and np.all(u['stamp']<u['times'][:,None])
    u['cost']=(u['cost']>0).astype(np.int64)
    print('keeping earlier returns',t,len(d['md']),flush=True)
    return d['md'],u


def build():
    tic=monotonic();cfg=setup_()
    if not FINISH.exists():
        files={};summary=[]
        for t in TASKS:
            f,p=paths(t)
            if not f.exists():
                md,x=restore(t,cfg)
                write_file(p,x)
                count=Counter(k['service']for k in md)
                publish(f,dict(cfg=cfg,md=md,sha=sha(p),counts=dict(count)))
            r=read(f);assert r['cfg']==cfg and r['sha']==sha(p)
            files[t]=sha(f)
            summary.append(dict(task=t,total=len(r['md']),quotes=r['counts'].get(TICK,0)))
            print(t,r['counts'],round(monotonic()-tic,2),flush=True)
        publish(FINISH,dict(cfg=cfg,files=files,summary=summary,seconds=monotonic()-tic,utc=utc()))
    assert read(FINISH)['cfg']==cfg


@lru_cache(7)
def bank(t):
    r=read(FINISH);assert r['cfg']==setup_()
    f,p=paths(t);m=read(f);assert r['files'][t]==sha(f)and m['sha']==sha(p)
    with np.load(p,allow_pickle=False)as a:v=dict(a)
    return m['md'],v


def slice_(t,s,version=NORMAL):
    md,v=bank(t);ix=np.flatnonzero(v['tags']==s)
    np.testing.assert_equal(v['ids'][ix],rows(t,s)['ids'])
    np.testing.assert_equal(v['times'][ix],rows(t,s)['times'])
    r={k:v[k][ix]for k in ('x','stamp','cost')}
    if version!=NORMAL and len(v['quotes']):
        for k in r:r[k][:,v['quotes']]=v[version+'_'+k][ix]
    return r


if __name__=='__main__':build()
