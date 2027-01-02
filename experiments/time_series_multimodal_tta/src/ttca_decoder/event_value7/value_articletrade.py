"""Train the same reader and purchase routine on distinct unit counts under controlled word roles."""
from value_articlelens import (np,Path,SEED,SEEDS,OUT,TASKS,ArgumentParser,read,sha,publish,table,utc,
    monotonic,write_file,CLOSE,mark,result,pick,strict,train,new_prior,forecast,INVENTORY,side,REFERENCE,
    NAMES,PROVIDERS,desk,observed,BASES,OPEN,market,mandate,requested,FULL,SAME,SAME_SEM,SAME_STAT,
    BROAD,FORCE,NO_AUTO,REDACT,NOBROADCAST,ROOT,MEAN,PRIMARY,PRIOR,freeze,review_calibration,
    pairs,evaluate,past,ORIGINAL,trade,receipt,WIRE,REGIMES,ALLOWED,DATA,LABEL,load,files,vocabulary,
    PUBLISHED,TALK,HOME,HALF,readback,DAY,archive,portions,verify,catalog,HOURS,
    csr_matrix,lru_cache,defaultdict,Counter,finish,MARK,partition,select,counts,sliced,read_signal,
    collect,STRATA,ANY,TWO,WHOLE,JOINT,MAIN,REST,SHIFT,EXPECTED,IDF,SCORE,MASS,EACH,KEYS,
    NUMERIC,CHECK,roles,uncommon,extract)
from value_clippingtrade import agenda,appoint,price_data,DEFAULT,SAME_TOP,MARGINAL
from value_clippingdesk import measure
from value_clippingreceipt import decode,FRAMES,seen
from value_clippingtrial import BASES
from value_broadcastreplica import CHECKS,BASELINE
import value_articlelens,value_articleunits,value_articlerole,value_clippingstudy,value_trials

SOFT='fallback'
SCHEMES=(ANY,TWO,WHOLE,MAIN,REST,JOINT,IDF,SHIFT,SCORE,SOFT)
TRIAL='article_roles'
HOME_=LABEL/TRIAL
SPACE=DATA/TRIAL
FINISH=HOME_/'learned.json'
STORED=('doc','available','size','buy','heads','rare','source','by')+KEYS
WITNESS=(FULL,SAME,SAME_SEM,SAME_STAT,BROAD,FORCE,DEFAULT,SAME_TOP)
ADDITIONAL=tuple(dict.fromkeys(k for labels in (FRAMES|{'aligned_'+a:b for a,b in MARGINAL.items()}).values()
               for k in labels if k not in WITNESS))
MODES=('historic','adapting')
MAIN_ARM=JOINT+'_'+FULL
ANCHOR=JOINT+'_fixed_'+FULL
HIDDEN='redacted_value'
COPY='control_same_plan'
KEYED='policy_same_plan'


def cfg():
    return dict(algorithm=sha(Path(__file__)),baseline=sha(trade.DONE),seed=SEED,seeds=list(SEEDS),
        types=list(SCHEMES),settings=list(WITNESS),others=list(ADDITIONAL),subject=sha(MARK),
        trials=TRIAL,units={k:sha(files(k)[0])for k in PROVIDERS},rules=list(STRATA),
        code=[sha(Path(m.__file__))for m in (trade,receipt,value_articlelens,value_articleunits,
                value_articlerole,value_clippingstudy,value_trials)])


def transform(d,method,idx=None,active=None):
    idx=slice(None)if idx is None else idx
    raw=d[JOINT if method==SCORE else method if method!=SOFT else IDF][:,idx]
    if method==SOFT:
        has=np.asarray(d['heads'],int)[idx]>=0
        raw=np.where(has[None,:,None],d[JOINT][:,idx],raw)
    volume=d['doc'];ok=d['buy'][:,idx]
    if active is not None:
        assert active.shape==ok.shape and not (active&~ok).any()
        ok=active
    raw=np.where(ok[:,:,None],raw,0)
    if method==SCORE:
        rates=np.where((volume>0)[:,None,:],d[SCORE][:,idx],np.nan)
    else:
        rates=measure(raw,volume[:,None,:])
    rates[~ok]=np.nan
    return dict(raw=raw,volume=volume,reading=rates,documents=volume,at=d['available'])


def file(t):
    return HOME_/(t+'.json'),SPACE/(t+'_archive.npz'),SPACE/(t+'_prices.npz')


def fit():
    tic=monotonic();conf=cfg()
    if not FINISH.exists():
        learned={}
        for t in TASKS:
            f,p,m=file(t);q=market(t)[1]
            if not f.exists():
                prices={}
                if q:
                    z=train(t)
                    d=extract(t,z,list(range(len(q))),np.ones((len(z['times']),len(q)),bool))
                    write_file(p,{k:d[k]for k in STORED})
                    for k in SCHEMES:
                        v=price_data(z,transform(d,k),q)
                        prices.update({k+'__'+j:b for j,b in v.items()})
                else:
                    write_file(p,dict(empty=np.array([],int)))
                    for k in SCHEMES:
                        prices.update({k+'__gain':np.empty((0,0)),k+'__coeff':np.empty((0,2))})
                write_file(m,prices)
                publish(f,dict(cfg=conf,series=sha(p),prices=sha(m),queries=len(q)))
            assert read(f)==dict(cfg=conf,series=sha(p),prices=sha(m),queries=len(q))
            learned[t]=sha(f)
            print(utc(),t,len(q),round(monotonic()-tic,3),flush=True)
        publish(FINISH,dict(cfg=conf,tasks=learned,seconds=monotonic()-tic,utc=utc()))
    assert read(FINISH)['cfg']==conf


def open_store(t,include):
    u=read(FINISH);f,p,m=file(t);d=read(f)
    assert u['cfg']==cfg()and sha(f)==u['tasks'][t]and d['prices']==sha(m)
    price={k:{}for k in SCHEMES}
    with np.load(m,allow_pickle=False)as z:
        for j in z:
            k,col=j.split('__')
            price[k][col]=z[j]
    if not include:return price
    assert d['series']==sha(p)
    with np.load(p,allow_pickle=False)as z:return price,dict(z)


def choices(t,z,prior_,prices):
    v=dict(zip(OPEN,prior_['questions'],strict=True))
    bank,q,_=market(t);orders={};b,a=forecast(z)
    for field,got in [('b',b),('a',a),('times',z['times']),('ids',z['ids'])]:
        np.testing.assert_equal(prior_[field],got)
    for method in SCHEMES:
        ask=appoint(b,a,bank,q,*agenda(t,z,prices[method]))
        for name in WITNESS:
            orders[method+'_fixed_'+name]=v[name]
            orders[method+'_'+name]=ask[name][0]
        if method==JOINT:
            for name in ADDITIONAL:orders[method+'_'+name]=ask[name][0]
    return orders


def stamp(s):return HOME_/s/'bids.json'


def lock(s):
    tic=monotonic();f=stamp(s)
    a=dict(s=s,cfg=cfg(),history=sha(FINISH),old=sha(mandate(s)))
    if not f.exists():
        logged={}
        for t in TASKS:
            p=f.parent/(t+'_bids.npz');h=p.with_suffix('.json')
            if not h.exists():
                z=new_prior(t,s)
                q=choices(t,z,requested(t,s),open_store(t,False))
                write_file(p,dict(ids=z['ids'],queries=np.stack(list(q.values())),names=list(q)))
                publish(h,dict(cfg=a,file=sha(p)))
            assert read(h)==dict(cfg=a,file=sha(p))
            logged[t]=sha(h)
        publish(f,dict(meta=a,tasks=logged,seconds=monotonic()-tic,utc=utc()))
    assert read(f)['meta']==a
    return sha(f)


def assigned(t,s,z):
    f=stamp(s);p=f.parent/(t+'_bids.npz');h=p.with_suffix('.json')
    assert read(f)['tasks'][t]==sha(h)and read(h)['file']==sha(p)
    with np.load(p,allow_pickle=False)as x:
        np.testing.assert_equal(x['ids'],z['ids'])
        return dict(zip(map(str,x['names']),x['queries'],strict=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('fit',CLOSE,'review'))
    which=p.parse_args().phase
    if which=='fit':fit()
    else:print(lock(which))
