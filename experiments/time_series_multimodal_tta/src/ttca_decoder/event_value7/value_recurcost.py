"""Freeze decisions from settled histories before looking at the coming issues."""
from value_recurask import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,SETUP,
    ArgumentParser,digest,lru_cache,Counter,defaultdict,ROOT,BANK,TRACES,EARLY,TRAIN,CLOSE,MODES,FRESH,
    tag,inbox,match,title,spans,ref,FIRST_ID,eligible,combine,prior,
    batches,subset_,possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,FAKE_WORD,FACTOR,LEVELS,TOP,PREMIUM,probe,seen,
    AUTO,QUERY,TARGET,FULL,WILD,DIRECTION,LEARNED,TYPES,estimate,all_receipts,read_all,value,weights,
    bids,reserve_force,unique_int,measurement,replay,qualify,updated,WILD_NONE,index_,optimize,cue,
    SPANS,EVERY,EVERYTHING,PLAIN,FIXED,SAME_CUE,POSITIVE,WRONG,FIRST,LEVEL_A,CONTROL,ADAPTED,
    STAT,SCHEME,PAID,SPEC,plan,learn,LESSONS,AUTHORED,ROOM,DIR,outputs,headings)
from value_issuelexicon import WORD_LIMIT
from value_data import OUT
from value_issueread import write_file
import value_recurask,value_issueread,value_issuemenu,value_issuemissing,value_issuelexicon
from value_recurmenu import MENU,STOCK,METHOD,SLOTS,INCLUSIVE,menus
import value_recurmenu
from value_recurread import PREPARED,training_data,ledger
import value_recurread,value_soloarchive,value_crossoptions,value_singletest,value_topicvalue
from value_issuecost import (DAY_AUTO,FIX,SIMPLE,FREE,FORCE,FORCE_ALL,LEARNED_DAY,CAP,CAP_AUTO,
        PLAIN_READ,NO_PAY,exact)
import value_issuecost

TRIAL=METHOD
FOLDER=STOCK/'reservations'
OMIT='skip_nonmentions'
INDEPENDENT=(*SLOTS,DAY_AUTO,LEARNED_DAY,SIMPLE,FREE,FORCE,FORCE_ALL,*ADAPTED)
ASSIGN=(*INDEPENDENT,FIX)
REPLAY=(REDACT,ALWAYS,PLAIN_READ,NO_PAY,CAP,CAP_AUTO,OMIT)
ARMS=(*ASSIGN,*REPLAY)
assert len(set(ARMS))==len(ARMS)


def primary():
    return [','.join([BOTH,PRIOR,PRIMARY,FULL,SIMPLE,DAY_AUTO,FIX,FIXED,SAME_CUE,REDACT,
               AUTO,TARGET,QUERY,NO_TOPIC,NO_WORD,NEITHER,WILD,PLAIN,EVERY,OMIT,INCLUSIVE]),
            QUERY+','+AUTO,TARGET+','+AUTO,NO_TOPIC+','+NEITHER,NO_WORD+','+NEITHER,CAP+','+CAP_AUTO,INCLUSIVE+','+FULL]


def further():
    return [','.join([BOTH,EVERYTHING,FORCE,FORCE_ALL,NO_PAY,ALWAYS,PLAIN_READ,FREE,LEARNED_DAY,
             WRONG,FIRST,POSITIVE,LEVEL_A,CONTROL,FAKE_TOPIC,FAKE_WORD,WILD_NONE]),
             ','.join([FULL,PRIMARY,SIMPLE]),','.join([WILD,WILD_NONE,PRIMARY,DAY_AUTO])]


def cfg(s):
    return dict(code=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),trial=TRIAL,source=sha(MENU),
        previous=sha(PREPARED),choices=list(ASSIGN),arms=list(ARMS),tests=primary(),extra=further(),
        modules=[sha(Path(m.__file__))for m in (value_issuecost,value_recurread,value_recurmenu,value_crossoptions,
              value_topicvalue,value_soloarchive,value_singletest)])


def method(key):
    if key in (REDACT,ALWAYS,PLAIN_READ,CAP,OMIT):return BOTH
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
    fees=all_receipts(t,s,m['form'])['volume']
    a,b=price(t,prior(t,s))
    d[FIX],d['matched']=exact(q,fees,a,b,m['options'][FULL])
    return d


def union(d,n):
    mask=np.zeros((len(d[BOTH]),n),bool)
    for k in ASSIGN:
        q=d[k];r=np.flatnonzero(q>=0)
        mask[r,q[r]]=True
    return mask


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(CLOSE,'review'))
    orders(p.parse_args().stage)
