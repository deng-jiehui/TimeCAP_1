"""First-order decisions with optional contingent second enquiries. No current report values."""
from value_crosscredit import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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

from value_pricewire import BASE,ARCHIVE,START as LISTED,NEW,listings,indices,build
from value_assimilate import MIN,RIDGE as PENALTY,EPS
from value_actionloss import infer,REGULARIZATION
from value_crossproposal import intro
from value_crossconfirm import STATS,SCHEME,EXTRA
import value_pricewire,value_assimilate,value_actionloss,value_topiccredit

from value_wirelearn import (LEDGER,learn,memory,first_left,screen,name,groups,auto)
import value_wirelearn,value_crossproposal

from value_wireask import (TOPICS,FOLLOW,STEP,topics,vectors,find,texts)
import value_wireask

from value_wiremenu import (TRIAL,MENU,AUTO,TARGET,QUERY,WIDE,SINGLE,FIRST_ONLY,EARLIER,PEER,CPI,
             REPLACE,EACH,LEARNED,menus)
import value_wiremenu,value_topicvalue

from value_wireread import PREPARED,ledger,replay,adjust
import value_wireread

PREORDER=BASE/'requests'
FORCED='always_query'
UNFILTERED='any_margin'
FIRST_ARMS=(*LEARNED,FORCED,UNFILTERED)


def incremental(h,model):
    # The baseline for continuing is stopping now with that particular first answer.
    forms=np.asarray(model['forms'],int);link=np.asarray(model['single'],int)
    pairs=forms[:,1]>=0
    j=np.flatnonzero(pairs);f=link[j]
    count=len(forms)
    gain=h['gain'][:,j]-h['gain'][:,f]
    net=h['delta'][:,j]-h['delta'][:,f]
    seen=h['hit'][:,j]
    signal=seen&(h['active'][:,j]|h['active'][:,f])
    # Match the exact decision that would be made if the second reading were unavailable.
    # A missing field returns to the first reading, so earns no marginal correction.
    assert not np.any(seen&~h['hit'][:,f])
    eligible=np.zeros((count,3),bool)
    utility=np.zeros((count,3));size=np.zeros((count,3),int)
    for code in (-1,0,1):
        scope=(h['sign'][:,f]==code)&seen
        size[j,code+1]=(scope&signal).sum(0)
        price,_=value(gain*scope,net*scope,signal&scope,np.ones((1,len(gain))))
        utility[j,code+1]=price[0]
        eligible[j,code+1]=price[0]>0.
    return dict(continue_if=eligible,benefit=utility,support=size)


def choose(t,z):
    n=len(z['ix']);allowed=possible(z)
    meta=dict(ids=z['ids'],allowed=allowed)
    if t not in eligible():return meta|{k:np.full(n,-1,int)for k in FIRST_ARMS}
    model=menus()[t];h=ledger(t)
    assert h['end'].max()<z['times'].min()and model['through']<h['times'].min()
    primary,backup=bids(h,z['p'].mean(0))
    order={k:reserve(primary,cols,allowed)for k,cols in model['options'].items()}
    cols=model['options'][BOTH]
    order[FORCED]=reserve_force(primary,backup,cols,np.ones(n,bool))if cols else np.full(n,-1,int)
    order[UNFILTERED]=reserve(primary,cols,np.ones(n,bool))
    assert set(order)==set(FIRST_ARMS)
    for arm,j in order.items():
        if arm not in (FORCED,UNFILTERED):assert np.all(allowed[j>=0])
        if arm!=FORCED:
            i=np.flatnonzero(j>=0)
            assert (primary[i,j[i]]>0).all()
    return meta|order|incremental(h,model)|dict(primary=primary,backup=backup)


def spec(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),source=sha(PREPARED),stage=s,
         primary=list(FIRST_ARMS),cost=PREMIUM,minimum=ENOUGH,parents=[sha(Path(m.__file__))for m in
         (value_wireread,value_wiremenu,value_soloarchive)])


def note(s):return PREORDER/s/'complete.json'


@lru_cache(2)
def order(s):
    f=note(s);tic=monotonic();cfg=spec(s)
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        rows=[];files={}
        for t in TASKS:
            g=f.parent/(t+'.json');p=g.with_suffix('.npz')
            if not g.exists():
                z=prior(t,s);d=choose(t,z);write_file(p,d)
                stats=[]
                for k in FIRST_ARMS:
                    u=d[k][d[k]>=0]
                    after=[int(j)for j in u if menus()[t]['forms'][j][1]>=0]
                    stats.append(dict(task=t,arm=k,assigned=len(z['ix']),booked=len(u),
                     planned=len(after),contingent=int(d['continue_if'][after].any(1).sum())if after else 0,
                     distinct=len(set(u))))
                publish(g,dict(cfg=cfg,digest=sha(p),rows=stats))
            h=read(g);assert h['cfg']==cfg and h['digest']==sha(p)
            rows.extend(h['rows']);files[t]=sha(g)
            print(utc(),t,[(r['arm'],r['booked'],r['planned'],r['contingent'])for r in h['rows']
                if r['arm']in (BOTH,WIDE,AUTO,SINGLE)],flush=True)
        publish(f,dict(cfg=cfg,table=table(f.with_suffix('.csv'),rows),files=files,
              seconds=monotonic()-tic,utc=utc()))
    h=read(f)
    assert cfg==h['cfg']and h['table']==sha(f.with_suffix('.csv'))
    return h


def requested(t,z,s):
    g=note(s).parent/(t+'.json');p=g.with_suffix('.npz')
    assert sha(g)==order(s)['files'][t]and sha(p)==read(g)['digest']
    with np.load(p,allow_pickle=False)as v:a=dict(v)
    np.testing.assert_equal(a['ids'],z['ids'])
    return a


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review'))
    print(utc(),order(p.parse_args().stage)['seconds'])
