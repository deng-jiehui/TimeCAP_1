"""Incremental chronological fitting. Never retrain a field or ordered pair already in the same history."""
from value_expanded import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,DEPOT,NEW,archive,Counter,memory,base,original,resolved,
    text,SUPPORT,DATA,LOW,BOTH,WIDE,SINGLE,AUTO,TARGET,QUERY,ORIGINAL,NO_FURTHER,ALL)
import value_expanded as offer
import value_wirebuy as buy
import value_wireread as fitted
import value_wiremenu as menus
import value_wireaccess as service
import value_wiretrial as report
import value_contact as material
from value_wirelearn import (CLOSE,TRAIN,eligible,prior,combine,indices,subset_,batches,pay,accepted,
            bids,possible,reserve,reserve_force,amounts,TOL,MAXIMUM,ENOUGH,PREMIUM)
from value_wirebuy import FORCED,UNFILTERED,incremental

MEASURES=('gain','delta','active','changed','sign','hit','observed')
COMMON=('cal','index','through','ids','end','times')


def new_columns(t,z,m,subset,store):
    forms=np.asarray(m['forms'],int)[subset]
    first=np.unique(forms[forms>=0])
    matrix=np.where(forms>=0,np.searchsorted(first,forms),-1)
    data=store['x'][np.ix_(indices(t,z),first)]
    parts=[]
    for early,late in batches(z):
        if z['phase'][late[0]]!=1:continue
        a,b=subset_(z,early),subset_(z,late)
        at=int(a['end'].max())
        assert max(at,m['through'])<b['times'].min()
        x,ok=fitted.adjust(data[early],data[late],a['y'],a['p'].mean(0),b['p'].mean(0),matrix)
        parts.append(pay(b,x)|dict(shift=x,hit=ok,through=np.full(len(late),at),ids=b['ids'],index=late))
    h={k:np.concatenate([r[k]for r in parts])for k in parts[0]}
    y=subset_(z,h['index'])
    np.testing.assert_equal(y['ids'],prior(t,TRAIN)['ids'])
    assert (h['through']<y['times']).all()and y['end'].max()<prior(t,CLOSE)['times'].min()
    d=accepted(y,h)
    return dict(gain=d['gain'],delta=d['delta'],active=d['active'],changed=d['changed'],
           fitted=amounts(h),cal=h['p'],sign=h['sign'],hit=h['hit'],observed=h['active'],
           through=h['through'],ids=h['ids'],end=y['end'],times=y['times'],index=h['index'])


def merge(m,h,sources):
    # Each action has exactly one origin. Non-action data must be identical, including seed-mean priors.
    n=len(m['forms'])
    d={k:h[k]for k in COMMON}
    d.update({k:np.empty((len(h['ids']),n),h[k].dtype)for k in MEASURES})
    d['fitted']=np.empty((n,2))
    used=np.zeros(n,int)
    for fresh,old,g in sources:
        assert len(fresh)==len(old)and len(set(fresh))==len(fresh)
        for k in COMMON:np.testing.assert_equal(h[k],g[k])
        used[fresh]+=1
        for k in MEASURES:d[k][:,fresh]=g[k][:,old]
        d['fitted'][fresh]=g['fitted'][old]
    assert np.all(used==1)
    return d


def calculate(t,m,history):
    z=combine(t);pieces=[];old={};counts=[]
    # The expanded archive appends columns. It does not reinterpret any old field.
    for rows,h in history:
        used=[];orig=[]
        for j,r in enumerate(rows):
            k=tuple(r)
            if k not in old:old[k]=len(pieces),j
        pieces.append((used,orig,h))
    new=[]
    for i,pair in enumerate(m['forms']):
        a=old.get(tuple(pair))
        if a is None:new.append(i)
        else:
            k,j=a
            pieces[k][0].append(i);pieces[k][1].append(j)
    counts=[len(g[0])for g in pieces]
    if new:pieces.append((new,list(range(len(new))),new_columns(t,z,m,new,archive(t))))
    d=merge(m,pieces[0][2],pieces)
    assert d['end'].max()<prior(t,CLOSE)['times'].min()
    return d,counts,len(new)


def profile(exp):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),menu=sha(exp.MENU),
        source=sha(fitted.PREPARED),view=sha(material.SUPPORT),version=exp.TRIAL,ceiling=MAXIMUM,
        minimum=ENOUGH,fee=PREMIUM,threshold=TOL,old=exp.parents(),
        parents=[sha(Path(m.__file__))for m in (exp,offer,buy,menus,fitted,base,material)])


def files(exp,t):
    f=exp.CACHE/(t+'.npz')
    return f,exp.TRAINED.parent/(t+'.json')


@lru_cache(10)
def train(exp):
    settings=profile(exp);tic=monotonic();g=exp.TRAINED
    if not g.exists():
        assert not (OUT/'frozen.json').exists()
        output=[];results={}
        for t,m in exp.menus().items():
            p,f=files(exp,t)
            if not f.exists():
                subjects=[(menus.menus()[t]['forms'],fitted.ledger(t))]
                subjects+=exp.reuse(t)
                d,reused,new=calculate(t,m,subjects)
                protect=(d['gain'].sum(0)>PREMIUM)&(d['delta'].sum(0)>=-TOL)&(d['active'].sum(0)>=ENOUGH)
                write_file(p,d)
                report_=[]
                for arm,ids in m['options'].items():
                    j=[i for i in ids if m['forms'][i][1]>=0]
                    report_.append(dict(task=t,arm=arm,actions=len(ids),pairs=len(j),
                       qualified=int(protect[ids].sum()),paired=int(protect[j].sum())))
                publish(f,dict(cfg=settings,file=sha(p),rows=report_,reused=reused,new=new))
            h=read(f);assert h['cfg']==settings and h['file']==sha(p)
            results[t]=sha(f);output+=h['rows']
            print(utc(),t,h['reused'],h['new'],[(r['arm'],r['qualified'],r['paired'])for r in h['rows']
                     if r['arm']in (BOTH,WIDE,QUERY,TARGET)],flush=True)
        publish(g,dict(cfg=settings,files=results,rows=table(g.with_suffix('.csv'),output),
             utc=utc(),seconds=monotonic()-tic))
    d=read(g)
    assert d['cfg']==settings and d['rows']==sha(g.with_suffix('.csv'))
    return d


@lru_cache(18)
def ledger(exp,t):
    p,f=files(exp,t)
    assert train(exp)['files'][t]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as z:return dict(z)


def presale(exp,t,z):
    n=len(z['times']);allowed=possible(z)
    info=dict(ids=z['ids'],allowed=allowed)
    if t not in eligible():return info|{k:np.full(n,-1,int)for k in exp.PLANS}
    h=ledger(exp,t);m=exp.menus()[t]
    assert h['end'].max()<z['times'].min()
    primary,backup=bids(h,z['p'].mean(0))
    q={k:reserve(primary,v,allowed)for k,v in m['options'].items()}
    every=np.ones(n,bool)
    q[UNFILTERED]=reserve(primary,m['options'][BOTH],every)
    q[FORCED]=reserve_force(primary,backup,m['options'][BOTH],every)if m['options'][BOTH]else np.full(n,-1,int)
    assert set(q)==set(exp.PLANS)
    return info|q|incremental(h,m)|dict(primary=primary,backup=backup)


def booking(exp,s):return exp.STORE/'orders'/s/'ready.json'


@lru_cache(6)
def reserve_all(exp,s):
    tic=monotonic();f=booking(exp,s)
    cfg=profile(exp)|dict(stage=s,trained=sha(exp.TRAINED),arms=list(exp.PLANS))
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        results={};output=[]
        for t in TASKS:
            g=f.parent/(t+'.json');p=g.with_suffix('.npz')
            if not g.exists():
                z=prior(t,s);q=presale(exp,t,z);write_file(p,q)
                rows=[]
                for k in exp.PLANS:
                    paid=q[k][q[k]>=0]
                    after=[int(u)for u in paid if exp.menus()[t]['forms'][u][1]>=0]
                    rows.append(dict(task=t,arm=k,n=len(z['ids']),booked=len(paid),follow=len(after),
                                  possible=int(q['continue_if'][after].any(1).sum())if after else 0))
                publish(g,dict(cfg=cfg,file=sha(p),rows=rows))
            a=read(g);assert a['cfg']==cfg and sha(p)==a['file']
            results[t]=sha(g);output+=a['rows']
            print(utc(),t,[(j['arm'],j['booked'],j['follow'])for j in a['rows']if j['arm']in (BOTH,WIDE)],flush=True)
        publish(f,dict(cfg=cfg,files=results,summary=table(f.with_suffix('.csv'),output),
            utc=utc(),seconds=monotonic()-tic))
    h=read(f)
    assert h['cfg']==cfg and h['summary']==sha(f.with_suffix('.csv'))
    return h


def issued(exp,t,s):
    g=booking(exp,s).parent/(t+'.json');p=g.with_suffix('.npz')
    assert reserve_all(exp,s)['files'][t]==sha(g)and read(g)['file']==sha(p)
    with np.load(p,allow_pickle=False)as z:return dict(z)
