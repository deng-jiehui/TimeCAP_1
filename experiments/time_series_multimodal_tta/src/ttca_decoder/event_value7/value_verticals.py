"""Archive of observed normalized vertical spreads, by side, expiry, spot-relative strike and minute.

The two legs have actually traded during the same minute as the underlying. Last prints within a
minute can differ in time. These ratios are neither executable prices nor forecast probabilities.
"""
from value_pairprints import (OUT,CACHE,SEED,SEEDS,TASKS,SPEC,np,sha,Path,read,publish,digest,save_npz,
    table,monotonic,utc,ArgumentParser,DAY,lru_cache,Counter,defaultdict,MINUTE,HOUR,LAG,HORIZON,SPAN,
    AREA,STORE,DERIVATIVES,contract,parts,ANCHOR,funds,VERSION,ASSETS,WINDOW,GAP)
import value_dailychain,value_fundindex,value_pairprints

ROOT=AREA/'vertical'
STOREHOUSE=STORE/'vertical'
NOTE=ROOT/'catalog.json'
RADIUS=(.005,.01,.02)
MARGIN=.005
MIN_GAP=.001
SHIFTS=(0,60)
TERMS=('stamp','issue','unit','expiry','call','edge','lo','hi','lower','upper','anchor','slope')
NAMES=('put','call')


def verticals(g,prices,clock,ok,cut,radius):
    assert len(clock)==len(prices)==len(ok)and np.all(np.diff(clock)>0)
    stamp=g['stamp'];code=g['call'];expiry=g['expiry'];strike=g['strike'].astype(float)
    assert all(len(x)==len(stamp)for x in g.values())
    positions=clock.searchsorted(stamp)
    assert np.all(positions<len(clock))and np.array_equal(clock[positions],stamp)and ok[positions].all()
    assert np.all(stamp+LAG<cut) and np.all(stamp+HORIZON*MINUTE<cut)
    assert np.all((expiry-stamp//DAY>0)&(expiry-stamp//DAY<=SPAN))
    anchor=prices[positions];side=np.where(code,1.,-1.)
    target=anchor*(1.+radius*side)
    valid=(np.isfinite(anchor)&(anchor>0.)&(g['volume']>0)&(g['price']>0)&np.isfinite(g['price'])
         &(np.abs(strike-target)<=MARGIN*anchor))
    # Sort each option chain individually, even when the first record belongs to a different year.
    candidate=np.flatnonzero(valid)
    order=candidate[np.lexsort((strike[candidate],code[candidate],expiry[candidate],stamp[candidate]))]
    left,right=order[:-1],order[1:]
    aligned=(stamp[left]==stamp[right])&(code[left]==code[right])&(expiry[left]==expiry[right])
    assert np.all(strike[left[aligned]]<strike[right[aligned]])
    crossing=aligned&(strike[left]<=target[left])&(target[left]<strike[right])
    crossing&=(strike[right]-strike[left]>=MIN_GAP*anchor[left])
    lo,hi=left[crossing],right[crossing]
    start=g['price'][lo].astype(float);stop=g['price'][hi].astype(float)
    rate=side[lo]*(start-stop)/(strike[hi]-strike[lo])
    # Do not repair an inconsistent print by clipping it into the admissible range.
    keep=np.isfinite(rate)&(rate>=0.)&(rate<=1.)
    pos=lo[keep];end=hi[keep]
    return dict(stamp=stamp[pos],issue=stamp[pos]+LAG,unit=positions[pos],expiry=expiry[pos],
           call=code[pos],edge=np.full(len(pos),radius),lo=strike[pos],hi=strike[end],
           lower=start[keep],upper=stop[keep],anchor=anchor[pos],slope=rate[keep]),int((~keep).sum())


def audit(d,cut):
    assert set(d)==set(TERMS)
    assert all(len(a)==len(d['stamp'])and np.isfinite(a).all()for a in d.values())
    assert np.all(d['issue']==d['stamp']+LAG)and np.all(d['issue']<cut)
    k=d['anchor']*(1.+np.where(d['call'],1.,-1.)*d['edge'])
    assert np.all((d['lo']<=k)&(d['hi']>k))
    np.testing.assert_allclose(d['slope'],np.where(d['call'],1.,-1.)*
                   (d['lower']-d['upper'])/(d['hi']-d['lo']))
    assert np.all((d['slope']>=0.)&(d['slope']<=1.))
    keys=np.rec.fromarrays([d[k]for k in ('stamp','expiry','call','edge')])
    assert len(keys)==len(np.unique(keys))


def config():
    return dict(archive=sha(VERSION),program=sha(Path(__file__)),margin=MARGIN,width=MIN_GAP,
           inputs=[sha(contract(k))for k in DERIVATIVES],radius=list(RADIUS),offsets=list(SHIFTS),
           seed=SEED,seeds=list(SEEDS),buffer=LAG,cut=HORIZON,days=SPAN,fields=list(TERMS),
           sources=[sha(Path(m.__file__))for m in (value_dailychain,value_fundindex,value_pairprints)])


def page(i):return STOREHOUSE/('%04d.npz'%i)


def document(i):return ROOT/('%04d.json'%i)


def read_page(i,records):
    note=document(i);p=page(i)
    assert records[str(i)]==sha(note)
    d=read(note)
    assert d['hash']==sha(p)
    with np.load(p,allow_pickle=False)as f:return dict(f)


def build():
    start=monotonic();cfg=config()
    if NOTE.exists():catalogue();return
    ledger={};index=[];log=Counter();by_day=defaultdict(list);invalid=Counter()
    raw=funds();stock=raw['x'][ASSETS.index(ANCHOR),:,:,3]
    times=raw['times']
    for i,key,g in parts(times):
        if document(i).exists():continue
        for r in RADIUS:
            a,b=verticals(g,stock[i],raw['stamp'][i],raw['ok'][i],times[i],r)
            invalid[i]+=b
            by_day[i].append(a)
    for i,cut in enumerate(times):
        f=document(i);p=page(i)
        if not f.exists():
            if by_day[i]:
                row={k:np.concatenate([x[k]for x in by_day[i]])for k in TERMS}
                order=np.lexsort((row['edge'],row['call'],row['expiry'],row['stamp']))
                d={k:x[order]for k,x in row.items()}
            else:d={k:np.array([],dtype=bool if k=='call'else float)for k in TERMS}
            audit(d,cut)
            if p.exists():
                with np.load(p,allow_pickle=False)as old:
                    for k,x in d.items():np.testing.assert_array_equal(x,old[k])
            else:save_npz(p,**d)
            publish(f,dict(hash=sha(p),config=digest(cfg),cut=int(cut),n=len(d['unit']),rejected=invalid[i]))
            by_day.pop(i,None)
        receipt=read(f);ledger[str(i)]=sha(f)
        assert receipt['config']==digest(cfg) and receipt['cut']==cut
        d=read_page(i,ledger)
        assert len(d['stamp'])==receipt['n']
        log.update({k:receipt[k]for k in ('n','rejected')})
        for r in RADIUS:
            for side in (0,1):
                valid=(d['call']==side)&(d['edge']==r)
                tail=valid&(d['stamp']>=cut-(HORIZON+GAP)*MINUTE)
                index.append(dict(day=i,cut=int(cut),side=NAMES[side],level=r,verticals=int(valid.sum()),
                     recent=int(tail.sum()),minutes=len(np.unique(d['stamp'][valid]))))
        if (i+1)%100==0:print(utc(),i+1,dict(log),round(monotonic()-start,1),flush=True)
    publish(NOTE,dict(spec=cfg,files=ledger,table=table(NOTE.with_suffix('.csv'),index),clock=times.tolist(),
        counts=dict(log),elapsed=monotonic()-start,utc=utc()))
    print(utc(),len(times),dict(log),round(monotonic()-start,1),flush=True)


@lru_cache(1)
def catalogue():
    x=read(NOTE)
    assert x['spec']==config()and x['table']==sha(NOTE.with_suffix('.csv'))
    return x


if __name__=='__main__':
    ArgumentParser().parse_args();build()
