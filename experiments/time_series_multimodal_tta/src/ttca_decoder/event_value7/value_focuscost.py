"""Use the historical acquisition tape as one intervention, and new decisions as another."""
from value_focusread import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,combine,prior,eligible,TRAIN,EARLY,CLOSE,PRIMARY,PRIOR,
    REDACT,ALWAYS,starting,strict,mark,freeze,review_calibration,evaluate,reserve,result,pick,
    SCOPE,CACHE,PLANS,PROFILE,CATALOG,TOPIC,TEXT,KEY,META,SCHEME,EXTRA,TAG,memory,archive,ready,
    vectors,prices,out,plan,DEPTH,LEVELS,BOTH,NEITHER,NO_TOPIC,NO_WORD,
    SHUFFLED,FLIPPED,CONTROL,LEVEL_A,WRONG,FIRST,ADAPTED,FIXED,SAME_CUE,QUERY,AUTO,
    TARGET,FULL,EVERY,WILD,TOPIC_ONLY,FIRST_FOUND,GENERAL,ALL_PROVIDERS,PERMUTE,UNIT_SET,
    DIRECTION,LEARNED,TYPES,DAY_AUTO,FIX,SIMPLE,FREE,FORCE,FORCE_ALL,LEARNED_DAY,CAP,CAP_AUTO,
    PLAIN_READ,NO_PAY,exact,MISSED,PREVIOUS,bids,possible,unique_int,reserve_force,time_table,read_reports,
    solve,method,serve,MAXIMUM,TOL,ENOUGH,PREMIUM,K,EPS)
from value_reachcontrast import similarities
from value_reachmenu import identity,ranked,maximal
import value_reachtrial as base,value_reachmenu as programs,value_reachcost as pricing
import value_reachread as model,value_reachcontrast as survey,value_reachwrite as writing
from value_refocus import (TRIAL,STOCK,MENU,menus,FIXED_RECEIPTS,FIX_REQUEST,FIX_NEGATE,FIX_FREE,FIX_CLASS,
          DIRECTED,SLOTS,ALSO)
from value_recurread import join
import value_refocus as choices
from value_focusread import PREPARED,ledger,training_data
import value_focusread as fits

FOLDER=STOCK/'reservations'
CARRY=(AUTO,QUERY,FULL,SIMPLE,UNIT_SET)
HISTORY='first_same_cost'
PERSISTED='first_hidden'
INDEPENDENT=(*SLOTS,DAY_AUTO,LEARNED_DAY,SIMPLE,FREE,FORCE,FORCE_ALL,*ADAPTED,*FIXED_RECEIPTS)
ASSIGN=(*INDEPENDENT,FIX)
REPLAY=(REDACT,ALWAYS,PLAIN_READ,NO_PAY,CAP,CAP_AUTO,MISSED)
ARMS=(*ASSIGN,*REPLAY)
assert len(set(ARMS))==len(ARMS)


def primary():
    return [','.join([BOTH,PRIOR,PRIMARY,FULL,SIMPLE,PREVIOUS,DAY_AUTO,FIX,FIXED,SAME_CUE,REDACT,
        AUTO,TARGET,QUERY,NO_TOPIC,NO_WORD,NEITHER,WILD,UNIT_SET,ALL_PROVIDERS,EVERY,MISSED,DIRECTED,FIX_REQUEST]),
        QUERY+','+AUTO,TARGET+','+AUTO,NO_TOPIC+','+NEITHER,NO_WORD+','+NEITHER,CAP+','+CAP_AUTO,EVERY+','+FULL,
        ','.join([FIX_REQUEST,DIRECTED,HISTORY,FIX_NEGATE,FIX_FREE,FIX_CLASS,PRIMARY])]


def further():
    return [','.join([BOTH,TOPIC_ONLY,FIRST_FOUND,GENERAL,FORCE,FORCE_ALL,NO_PAY,ALWAYS,PLAIN_READ,
          FREE,LEARNED_DAY,WRONG,FIRST,PERMUTE,LEVEL_A,CONTROL,SHUFFLED,FLIPPED]),
          ','.join([FULL,PRIMARY,SIMPLE,PREVIOUS]),','.join([ALL_PROVIDERS,FULL,PREVIOUS])]


def cfg(s):
    return dict(code=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),trial=TRIAL,source=sha(MENU),
        previous=sha(PREPARED),choices=list(ASSIGN),arms=list(ARMS),tests=primary(),extra=further(),
        original=sha(pricing.note(s)),previous_ids=sha(mark(base.TRIAL,s)),
        modules=[sha(Path(m.__file__))for m in (choices,fits,base,programs,pricing)])


def method(key):
    if key in FIXED_RECEIPTS:return key
    if key in (REDACT,ALWAYS,PLAIN_READ,CAP,MISSED):return BOTH
    if key==CAP_AUTO:return DAY_AUTO
    if key==NO_PAY:return FORCE
    assert key in ASSIGN
    return key


def price(t,z,kind=DIRECTION):
    h=ledger(t,kind)
    assert max(h['end'].max(),menus()[t]['end'])<z['times'].min()
    return bids(h,z['p'].mean(0))


def assign(t,s):
    z=prior(t,s);possible_=possible(z)
    meta=dict(ids=z['ids'],eligible=possible_)
    if t not in eligible():return {k:np.full(len(possible_),-1,int)for k in INDEPENDENT}|meta
    m=menus()[t]
    options=m['options']
    u,v=price(t,z);a,b=price(t,z,LEARNED)
    d={k:reserve(u,idx,possible_)for k,idx in options.items()}
    main=d[BOTH]
    d[DAY_AUTO]=reserve_force(u,v,options[FULL],main>=0)
    d[LEARNED_DAY]=reserve_force(a,b,options[FULL],main>=0)
    d[SIMPLE]=reserve(a,options[FULL],possible_)
    d[FREE]=reserve(a,options[BOTH],possible_)
    d[FORCE]=reserve_force(u,v,options[BOTH],possible_)
    d[FORCE_ALL]=reserve_force(u,v,options[BOTH],np.ones_like(possible_))
    for k,lookup in m['paired'].items():
        d[k]=np.asarray([lookup[str(x)]if x>=0 else -1 for x in main],int)
    earlier=pricing.paid(t,s)
    for k in CARRY:np.testing.assert_equal(earlier[k],d[k])
    for k,w in m['links'].items():
        d[k]=np.array([w[str(j)]if j>=0 else -1 for j in earlier[BOTH]],int)
        np.testing.assert_equal(d[k]>=0,earlier[BOTH]>=0)
    assert set(d)==set(INDEPENDENT)
    for k in (DAY_AUTO,LEARNED_DAY,WRONG,FIRST):
        np.testing.assert_equal(d[k]>=0,main>=0)
    return d|meta


def note(s):return FOLDER/s/'frozen.json'


@lru_cache(2)
def orders(s):
    f=note(s);tic=monotonic();settings=cfg(s)
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        keys={};rows=[]
        for t in TASKS:
            p=f.parent/(t+'.npz');g=p.with_suffix('.json')
            if not g.exists():
                d=assign(t,s)
                write_file(p,d)
                rec=[dict(task=t,arm=k,n=len(d[k]),paid=int((d[k]>=0).sum()),
                           distinct=len(np.unique(d[k][d[k]>=0])))for k in INDEPENDENT]
                publish(g,dict(cfg=settings,rows=rec,file=sha(p)))
            h=read(g);assert h['cfg']==settings and h['file']==sha(p)
            rows+=h['rows'];keys[t]=sha(g)
            print(utc(),t,[(v['arm'],v['paid'])for v in h['rows']if v['arm']in(BOTH,FULL,AUTO,TARGET,QUERY,WILD)],flush=True)
        publish(f,dict(cfg=settings,files=keys,table=table(f.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))
    h=read(f)
    assert settings==h['cfg']and h['table']==sha(f.with_suffix('.csv'))
    return h


def paid(t,s):
    f=note(s).parent/(t+'.json');p=f.with_suffix('.npz')
    assert sha(f)==orders(s)['files'][t]and sha(p)==read(f)['file']
    with np.load(p,allow_pickle=False)as d:h=dict(d)
    np.testing.assert_equal(h['ids'],prior(t,s)['ids'])
    return h


def fixed(t,s):
    d=paid(t,s);q=d[BOTH]
    if t not in eligible():return d|{FIX:q,'matched':q>=0}
    m=menus()[t]
    fees=time_table(t,prior(t,s),m['form'])['bill']
    a,b=price(t,prior(t,s))
    d[FIX],d['matched']=exact(q,fees,a,b,m['options'][FULL])
    return d


def union(d,n):
    mask=np.zeros((len(d[BOTH]),n),bool)
    for k in ASSIGN:
        if k in CARRY:continue
        q=d[k];r=np.flatnonzero(q>=0)
        mask[r,q[r]]=True
    return mask


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(CLOSE,'review'))
    orders(p.parse_args().stage)
