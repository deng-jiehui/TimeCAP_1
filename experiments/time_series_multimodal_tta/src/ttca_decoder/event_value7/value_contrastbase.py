"""Two readings per question. The learner's fallback already includes the freely accessible automatic report."""
from value_localized import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,key,paths,marker,access,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,steps,LOW,BANK,VALUES,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,path,locate,partition,timeline,content,
    numbers,design,learn,predict,configuration,memory)
from value_localmenu import choose,forecast,menu
from value_supplements import (source,registered,added,extra,REGISTER,BENCHMARK,CLINIC)
from value_deliverytrial import MEAN,ADDED
from value_trials import mark,result,pick,absent,strict,posterior
from value_boundaryorders import amounts
from value_replyorder import evaluate_actions,price
from value_countertest import correct,deliver,TOP
from value_actionloss import control
from value_relationcheck import fisher
import value_localized,value_supplements,value_countertest,value_trials,value_relationcheck

from itertools import combinations
import value_deliverytrial,value_boundaryorders,value_replyorder

ROOT=OUTPUT/'within_report'
CACHE_=PRIVATE/'within_report'
FILES=ROOT/'basis'
SEAL=FILES/'completed.json'
PREVIOUS='PREVIOUS_RELEASE'
MECHANISM='same date or preceding distinct publication for a singleton'
LEDGER=('p','pred','request','stamp','modified','seen')
AUCTION='all'


def venues(t):return list(sources(t))+extra(t)


def fitted(t,s):
    return (menu()[t]['terms']if s not in extra(t)else added(t))


def know(t):
    mats=[];bank={}
    if t not in eligible():return [],bank
    with registered():
        for s in venues(t):
            d,x=memory(t,s)
            if not d['terms']:continue
            mats.append(x)
            bank[s]=d
    return mats,bank


def policy(z):
    # The first evaluation period has no historical returns from the new reports.
    # For all later times use only fully settled observations, including when an order lost money.
    for step,h,j in timeline(z):
        if step!=FIRST:yield h,j


def historical(t):
    z=combine(t);v,bank=know(t);n=len(z['times'])
    x=dict(p=z['p'].copy(),pred=z['pred'].copy(),stamp=np.full(n,-1),request=np.full(n,-1),
           modified=np.zeros(n,bool),seen=np.zeros(n,bool))
    if not v:return x
    idx=v[0]['index']
    assert len(idx)and z['end'][idx].max()<min(prior(t,CLOSE)['times'])
    for d in v:np.testing.assert_equal(d['index'],idx)
    through=v[0]['through']
    for d in v:np.testing.assert_equal(d['through'],through)
    u=select(z,idx)
    shift=np.concatenate([r[UNIFORM+'_delta']for r in v],axis=1)
    hit=np.column_stack([r['n']>0 for r in v])
    raw=pay(u,shift)
    for k in ('brier','net','active'):
        np.testing.assert_allclose(raw[k],np.column_stack([r[UNIFORM+'_'+k]for r in v]),rtol=0.,atol=1.e-13)
    assert shift.shape[1]==sum(len(a['terms'])for a in bank.values())
    for h,place in policy(z):
        pos=np.searchsorted(idx,place)
        np.testing.assert_equal(place,idx[pos])
        assert (through[pos]==z['end'][h].max()).all()
        mask=np.isin(idx,h)
        assert mask.any()and u['end'][mask].max()<z['times'][place].min()
        panel={k:v[mask]for k,v in raw.items()}
        active=dict(gain=panel['brier'],delta=panel['net'],active=panel['active'])
        cost=price(active,u['p'][:,pos].mean(0),panel['p'])
        r=choose(cost,np.ones_like(cost,bool))
        w=amounts(panel)
        rows=np.flatnonzero(r>=0)
        if len(rows):
            j=pos[rows];p=place[rows];a=r[rows]
            ok=hit[j,a]
            pulse=shift[j,a]
            assert not pulse[~ok].any()
            d,_=deliver(select(z,p),a,pulse,ok,w,TOP)
            for key in ('p','pred'):x[key][:,p]=d[key]
            x['request'][p]=a;x['seen'][p]=ok
            x['modified'][p]=(d['step']>0).any(0)
        x['stamp'][place]=u['end'][mask].max()
    assert np.all(x['stamp']<z['times'])
    assert not np.any(x['modified']&~x['seen'])
    for key in ('p','pred'):np.testing.assert_equal(x[key][:,~x['modified']],z[key][:,~x['modified']])
    return x


def new_prior(t,s):
    z=prior(t,s);v=result(ADDED,t,s)
    for k in ('ids','times','ix'):np.testing.assert_equal(z[k],v[k])
    a=pick(v,MEAN)
    strict(z,a)
    return z|dict(p=a['p'],pred=a['pred'])


def producer(s):
    # The service identifies what can be measured. It never chooses an action.
    return sha(marker(s))


def metadata():
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),data=sha(SETUP),
            registry=sha(REGISTER),parents=[sha(Path(m.__file__))for m in (value_localized,value_supplements,
              value_countertest,value_trials,value_deliverytrial,value_replyorder,value_boundaryorders)],
            starting=[sha(mark(ADDED,s))for s in (CLOSE,'review')],terms=MECHANISM,readings=2,
            sources={s:producer(s)for s in sorted({s for t in TASKS for s in venues(t)})})


def label(t):return FILES/(t+'.json'),CACHE_/'basis'/(t+'.npz')


def basis():
    tic=monotonic();cfg=metadata()
    reports=[]
    for t in TASKS:
        f,p=label(t)
        if not f.exists():
            assert not (OUT/'frozen.json').exists()
            z=combine(t)
            a=historical(t)
            write_file(p,a|dict(ids=z['ids'],times=z['times']))
            r=dict(task=t,support=len(z['times']),settled=int((a['stamp']>=0).sum()),
                 orders=int((a['request']>=0).sum()),hits=int(a['seen'].sum()),changes=int(a['modified'].sum()))
            publish(f,dict(cfg=cfg,row=r,sha=sha(p)))
        d=read(f)
        assert d['cfg']==cfg and d['sha']==sha(p)
        reports.append(d['row'])
        print(utc(),d['row'],flush=True)
    if not SEAL.exists():
        publish(SEAL,dict(cfg=cfg,artifacts=[sha(label(t)[0])for t in TASKS],utc=utc(),seconds=monotonic()-tic,
             table=table(SEAL.with_suffix('.csv'),reports)))
    r=read(SEAL)
    assert r['cfg']==cfg and r['artifacts']==[sha(label(t)[0])for t in TASKS]
    assert r['table']==sha(SEAL.with_suffix('.csv'))


@lru_cache(7)
def train(t):
    z=combine(t)
    d=read(SEAL)
    f,p=label(t)
    assert d['cfg']==metadata()and d['artifacts'][list(TASKS).index(t)]==sha(f)
    assert read(f)['sha']==sha(p)
    with np.load(p,allow_pickle=False)as h:
        for k in ('ids','times'):np.testing.assert_equal(z[k],h[k])
        assert np.all(h['stamp']<z['times'])
        np.testing.assert_equal(h['pred'],posterior(z,h['p']))
        return z|dict(p=h['p'],pred=h['pred'])


def code(s,f):return s+'_'+str(int(f))


def units_for(s,rows):
    # Include separately indexed constituents to compare with the exact benchmark, without
    # repeating constituent-only pairs already supplied by their own archive.
    units=sorted({r['unit']for r in rows})
    if len(units)==1:
        if s==BENCHMARK:
            return [(units[0],j)for j in rows[0]['members']if j!=units[0]]
        return [(units[0],-1)]
    return list(combinations(units,2))


def layout(s,terms):
    out=[]
    for j in dict.fromkeys(r['metric']for r in terms):
        g=[r for r in terms if r['metric']==j]
        for left,right in units_for(s,g):
            out.append(dict(index=len(out),service=s,metric=j,quantity=g[0]['quantity'],
                       key=code(s,j),left=left,right=right))
    return out


@lru_cache(16)
def options(t,s):
    if t not in eligible():return []
    with registered():
        return layout(s,memory(t,s)[0]['terms'])


def earlier(a,d,j):
    # Prior distinct publication in the archive. This is only used in single-series publications.
    known=np.flatnonzero((a['when'][:,j]>0)&(a['when'][:,j]<a['times']))
    if not len(known):return np.full(len(d),-1,int)
    stamps=a['when'][known,j]
    assert np.all(np.diff(stamps)>=0)
    here=a['when'][d,j]
    pos=np.minimum(stamps.searchsorted(here),known.searchsorted(d))-1
    prev=np.where(pos>=0,known[pos],-1)
    ok=prev>=0
    assert np.all(a['when'][prev[ok],j]<here[ok])and np.all(prev[ok]<d[ok])
    return prev


def compare(a,d,r):
    i,j,f=r['left'],r['right'],r['metric']
    assert i!=j
    other=d if j>=0 else earlier(a,d,i)
    h=j if j>=0 else i
    w=other.clip(min=0)
    prior=a['when'][w,h];now=a['when'][d,i]
    sa=a['span'][d,i,f];sb=a['span'][w,h,f]
    ready=(other>=0)&(now>0)&(prior>0)&(sa>0)&(sb>0)
    if j>=0:ready&=(sa==sb)&(now==prior)
    else:ready&=prior<now
    z=np.full(len(d),np.nan)
    left=a['x'][d,i,f];right=a['x'][w,h,f]
    ready&=np.isfinite(left)&np.isfinite(right)
    assert np.all(np.maximum(prior,now)[ready]<a['times'][d[ready]])
    z[ready]=left[ready]-right[ready]
    return z,ready,np.where(ready,now,0),np.where(ready,prior,0)


def view(t,s,z,rows,lag=0):
    d=locate(t,z);a=source(t,s,lag)
    n,m=len(d),len(rows)
    x=np.full((n,m),np.nan)
    for u,r in enumerate(rows):x[:,u]=compare(a,d,r)[0]
    return x


if __name__=='__main__':
    ArgumentParser(description=__doc__).parse_args()
    basis()
