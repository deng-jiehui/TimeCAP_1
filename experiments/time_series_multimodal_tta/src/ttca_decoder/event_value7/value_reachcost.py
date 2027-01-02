"""Price before lookup. Compare autonomous polling to matched deliveries and unfettered controls."""
from value_reachread import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BULLETIN,LIVE,SERIES,PANEL,scope,calendar,
    TRAINED,MISPAIRED,AVERAGE,AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,
    estimates,inputs,regions,SPEC,combine,prior,TRAIN,EARLY,CLOSE,batches,subset_,possible,
    pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,
    freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,
    storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,
    prepare,question,fixed,LEVELS,FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,
    control,normal,shift,fit_step,initial,ROUTES,OBSERVED,query,canon,order,SUMMARY,run,credit,witnesses)
import value_crosscredit,value_casequestions,value_gaugeask
from value_crossproposal import display
from value_topiccredit import split_times
from value_issuelexicon import stable
from value_soloarchive import weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,unique_int
from value_crossoptions import bids
import value_crossforecast,value_crossproposal,value_issuelexicon,value_soloarchive
from value_reach import SCOPE,CACHE,PLANS,prepare_history,memory,avg,features,association,score
from value_crossproposal import intro,TOPICS as OLD,interpreted
from value_funnelask import descriptions,group
from value_crossproposal import code,cleanse
from value_crossconfirm import STATS,SCHEME,EXTRA
import value_reach,value_funnelask,value_crossconfirm
from value_reachask import TOPICS,TAG,topics,statements,vectors
from value_topicprobe import gradients
from value_actionloss import infer
import value_reachask,value_topicprobe,value_actionloss
from value_reachcontrast import PROFILE,EPS,projection,out,numerical,prices,catalog
from value_crosssearch import DEPTH
import value_reachcontrast
from value_reachwrite import GEN,CATALOG,KEY,ready
from value_issuemenu import (AUTO,TARGET,FULL,EVERY,FIXED,SAME_CUE,POSITIVE,WRONG,FIRST,CONTROL,LEVEL_A)
from value_issueread import DIRECTION,LEARNED,TYPES
from value_issuecost import (DAY_AUTO,FIX,SIMPLE,FREE,FORCE,FORCE_ALL,LEARNED_DAY,CAP,CAP_AUTO,
        PLAIN_READ,NO_PAY,exact)
import value_reachwrite,value_issuemenu,value_issueread,value_issuecost
from value_reachmenu import (STOCK,MENU,SLOTS,ADAPTED,TRIAL,QUERY,WILD,TOPIC_ONLY,FIRST_FOUND,
    GENERAL,ALL_PROVIDERS,PERMUTE,UNIT_SET,menus)
from value_issueread import vector
import value_reachmenu
from value_reachread import (PREPARED,training_data,ledger,time_table,read_reports,solve)
import value_reachread,value_topicvalue,value_singletest,value_crossoptions,value_countertest,value_trials

FOLDER=STOCK/'reserved'
MISSED='shuffled_outcomes'
PREVIOUS='previous_auto'
INDEPENDENT=(*SLOTS,DAY_AUTO,LEARNED_DAY,SIMPLE,FREE,FORCE,FORCE_ALL,*ADAPTED)
ASSIGN=(*INDEPENDENT,FIX)
REPLAY=(REDACT,ALWAYS,PLAIN_READ,NO_PAY,CAP,CAP_AUTO,MISSED)
ARMS=(*ASSIGN,*REPLAY)
assert len(set(ARMS))==len(ARMS)


def primary():
    return [','.join([BOTH,PRIOR,PRIMARY,FULL,SIMPLE,PREVIOUS,DAY_AUTO,FIX,FIXED,SAME_CUE,REDACT,
        AUTO,TARGET,QUERY,NO_TOPIC,NO_WORD,NEITHER,WILD,UNIT_SET,ALL_PROVIDERS,EVERY,MISSED]),
        QUERY+','+AUTO,TARGET+','+AUTO,NO_TOPIC+','+NEITHER,NO_WORD+','+NEITHER,CAP+','+CAP_AUTO,EVERY+','+FULL]


def further():
    return [','.join([BOTH,TOPIC_ONLY,FIRST_FOUND,GENERAL,FORCE,FORCE_ALL,NO_PAY,ALWAYS,PLAIN_READ,
          FREE,LEARNED_DAY,WRONG,FIRST,PERMUTE,LEVEL_A,CONTROL,SHUFFLED,FLIPPED]),
          ','.join([FULL,PRIMARY,SIMPLE,PREVIOUS]),','.join([ALL_PROVIDERS,FULL,PREVIOUS])]


def cfg(s):
    return dict(code=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),trial=TRIAL,source=sha(MENU),
        previous=sha(PREPARED),choices=list(ASSIGN),arms=list(ARMS),tests=primary(),extra=further(),
        modules=[sha(Path(m.__file__))for m in (value_issuecost,value_reachread,value_reachmenu,value_crossoptions,
              value_topicvalue,value_soloarchive,value_singletest)])


def method(key):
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
        q=d[k];r=np.flatnonzero(q>=0)
        mask[r,q[r]]=True
    return mask


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(CLOSE,'review'))
    orders(p.parse_args().stage)
