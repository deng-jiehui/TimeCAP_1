"""Freeze positive-value research orders against both abstention actions, without consulting today's returns."""
from value_data import (np,Path,read,sha,digest,monotonic,utc,publish,save_npz,table,ArgumentParser,
   SEED,SEEDS,TASKS,SPEC,OUT,CACHE,DAY,lru_cache,Counter,defaultdict,data,SETUP,
   training,vote,stats,prefix,input_path,limits)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_pricedesk import (SHELF,AREA_,SIGNED,PREVIOUS,CASH,OPTION,ADDED,EARLY,TRAIN,CLOSE,
       PHASES,ALL,catalogue,get,DELIVERY)
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_purchases import weights,value,ENOUGH,post_value
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_firmness import origin,PRIOR,PRIMARY
from value_backcast import delivery,absent,moved
from value_reachability import band,possible
import value_entrant,value_pricedesk,value_actionloss,value_purchases,value_assimilate
from value_wager import COST,PAID,setup,prices,joined,utility,frames
from value_seek import (write,request,REVISION,SYSTEM,LIMIT,w)
from value_recipe import verify
from value_topicviews import stemming
from value_speechbank import BLOCK as STOPWORDS
import value_wager,value_seek,value_recipe,value_topicviews
import re,json
from value_briefdesk import (CASES,SUBJECT,GROUND,PROPOSE,SHIFT,NOSCORE,UNTOLD,SIMPLE,WROTE,NUM,PAGES,
           caption,context,first,proposals,cases,show)
from value_fundindex import ASSETS
from itertools import product
import value_briefdesk
from value_marketlink import (TARGET,OPEN,WORDS,OPTIONS,assigned,resolve,SYMBOL)
from value_livebid import TRIAL as PREMIUM,GRANDFATHER,RESEARCH
import value_marketlink,value_livebid

PLAN=AREA_/'orders'
CLOUD='event'
MODE=(PRIMARY,CLOUD)
OPTIONAL='choose'
GENERATED=(*OPTIONS,OPTIONAL)
SAME='same'
BASE='rank'
POOL='machine'
FLAT='global'
EARLIER='previous'
NEW='extension'
FUND='fund'
CONTRACT='option'
PRIORITY=PROPOSE+'_'+OPTIONAL
SUBJECT_ONLY=PROPOSE+'_'+OPEN
REWRITE_ONLY=PROPOSE+'_'+WORDS
AFFIRMATIVE='purchase'
AGGREGATE='listed'
MEASURE='identified'
SHARED='team'
MAXP=1.e-8


def base(t,s,mode):
    assert mode in MODE
    z=origin(t,s,PRIMARY)
    if mode==CLOUD:
        u=pick(result(PREMIUM,t,s),RESEARCH+'_'+GRANDFATHER)
        z=z|dict(p=u['p'],pred=u['pred'])
    return z


def source(t,s,mode):
    # No answer or time-of-return at s appears in the selector state.
    z=base(t,s,mode)
    p=z['p'].mean(0)
    prev,x,y,ids,meta=setup(t)
    prior=prev['p'].mean(0)[ids]
    record=prices(t)
    assert max(prev['end'][ids])<z['times'].min()
    assert max(record['settled'])<z['times'].min()
    h=dict(pre=prior,truth=y[ids],readings=x[ids])
    conditions=weights(p,record['p'])
    return dict(z=z,p=p,h=h,w=conditions,meta=meta,credit=record)


def rank(c,kind='both'):
    g=c['credit'];weights_=c['w'];block=g['block']
    board=[]
    for segment in (0,1):
        samples=block==segment
        triplet=tuple(g[v][samples]for v in ('brier','net','active'))
        local=weights_[:,samples]
        fixed=value(*triplet,np.ones((1,int(samples.sum()))))[0]
        sensitive=value(*triplet,local)[0]
        board.append(np.broadcast_to(fixed,sensitive.shape)if kind==FLAT else np.sqrt(sensitive*fixed))
    return np.sqrt(board[0]*board[1])


def routes(t):
    packages=assigned(t)
    out={k+'_'+v:[]for k,v in product(WROTE,GENERATED)}
    for r in packages:
        a=r['index'];k=r['tag']
        if a<0:continue
        for v in (r['query_type'],OPTIONAL):
            out[k+'_'+v].append((a,r['aim'],r['opponent']))
    leads=cases()[t].values()
    out[BASE]=[(r['topic'],r['a'],r['b'])for r in leads]
    out[AGGREGATE]=[(j,r['a'],r['b'])for r in leads for j in r['candidates']]
    return out


def choices(c,scores,items,prior=True):
    p=c['p'];n=len(p)
    if not len(items):return np.full(n,-1,int)
    ix,focus,alt=map(np.array,zip(*items))
    risk=np.sqrt(p[:,focus]*p[:,alt])if prior else 1.
    rank=scores[:,ix]*risk
    # For identical values prefer the stable archive ordering, not a lucky wording.
    max_=rank.max(1)
    ids=np.where(rank>=max_[:,None]-EPSILON,ix[None],len(c['meta'])).min(1)
    return np.where(max_>EPSILON,ids,-1)


def order(t,c):
    z=c['z'];score=rank(c);fixed=rank(c,FLAT)
    relevant=np.flatnonzero(np.any((score>EPSILON)|(fixed>EPSILON),axis=0))
    allow=np.zeros_like(score,bool)
    if len(relevant):
        h=c['h']|dict(readings=c['h']['readings'][:,relevant])
        lo,hi=band(h,c['p'])
        allow[:,relevant]=possible(z,lo,hi)
    accepted=score*allow
    portfolio=routes(t)
    out={k:choices(c,accepted,v)for k,v in portfolio.items()}
    menu=[(j,0,1)for j in range(len(c['meta']))]
    for name in (POOL,EARLIER,NEW,FUND,CONTRACT):
        permitted=lambda x:(name==POOL or name==NEW and x in ADDED or name==EARLIER and x==PREVIOUS or
                   name==FUND and x==CASH or name==CONTRACT and x==OPTION)
        valid=[u for u in menu if permitted(c['meta'][u[0]]['family'])]
        out[name]=choices(c,accepted,valid,False)
    out[FLAT]=choices(c,fixed*allow,menu,False)
    out[SHARED]=choices(c,accepted,[(j,0,1)for j in sorted({a for a,_,_ in portfolio[PRIORITY]})],False)
    out[AFFIRMATIVE]=choices(c,score,portfolio[PRIORITY])
    # The two matched pools include every agent field, ensuring real inquiries on the same dates.
    act=out[PRIORITY]
    fam=np.asarray([r['family']for r in c['meta']])
    service=np.asarray([r['service']for r in c['meta']])
    bucket=(service[act,None]==service[None])
    out[SAME]=np.where(act>=0,choices(c,accepted*bucket,menu,False),-1)
    assert np.all(act<0)or np.all(out[SAME][act>=0]>=0)
    # Additional control with all the same objects and aggregation directions available.
    valid=[(i,0,1)for i in set(np.flatnonzero(fam!=''))]
    out[MEASURE]=np.where(act>=0,choices(c,accepted,sorted(valid),False),-1)
    for name in (SAME,MEASURE):np.testing.assert_array_equal(act>=0,out[name]>=0)
    return out


def settings(s):
    return dict(code=sha(Path(__file__)),purchases=sha(TARGET),basis=sha(PAID),baseline=sha(snapshot(PREMIUM,s)),
            seed=SEED,seeds=list(SEEDS),anchor=list(MODE),support=ENOUGH,price='early x late x prior overlap',
            parents=[sha(Path(m.__file__))for m in(value_marketlink,value_wager,value_livebid,
               value_purchases,value_actionloss)])


def stamp(s):return PLAN/s/'complete.json'


def plan(t,s):
    both={}
    for which in MODE:
        before=source(t,s,which)
        a=order(t,before)
        if t not in informative():assert not any((q>=0).any()for q in a.values())
        both[which]={k:v.tolist()for k,v in a.items()}
    return both


def build(s):
    cfg=settings(s);f=stamp(s);tic=monotonic()
    if f.exists():assert read(f)['spec']==cfg;return
    files={}
    for t in TASKS:
        m=f.parent/(t+'.json')
        if not m.exists():publish(m,dict(spec=cfg,orders=plan(t,s)))
        assert read(m)['spec']==cfg
        files[t]=sha(m)
        x=read(m)['orders'][CLOUD]
        print(utc(),t,*[sum(j>=0 for j in x[k])for k in (PRIORITY,POOL,SAME)],round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,files=files,seconds=monotonic()-tic,utc=utc()))


@lru_cache(16)
def assigned_orders(t,s):
    f=stamp(s);m=f.parent/(t+'.json');d=read(f);x=read(m)
    assert d['spec']==settings(s)and d['files'][t]==sha(m)and x['spec']==d['spec']
    return {l:{k:np.array(v,int)for k,v in rows.items()}for l,rows in x['orders'].items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);build(p.parse_args().stage)
