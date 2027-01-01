"""Select within the current prediction conflict. Compare free access to overlap- and expense-matched alternatives."""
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

from value_measurement import (stamp as orders_done,assigned_orders,base,source,PLAN,CLOUD,MODE,OPTIONAL,
       GENERATED,SAME,BASE as RANK,POOL,FLAT,EARLIER,NEW,FUND,CONTRACT,PRIORITY,SUBJECT_ONLY,REWRITE_ONLY,
       AFFIRMATIVE,AGGREGATE,MEASURE,SHARED,choices,rank)
import value_measurement
from value_waiter import (gather,previous,readout,replay,invoice,CHARGE,SILENT,FORCED,LAGGED,PRIOR_QUERY)
import value_waiter
from value_reconsiderseq import (PATH,VIEW,CHOICE,MATCHED,LEARN,NOFEED,PERMUTE,NONE,GEN,INDIRECT,ORDERED,
         OFFERS,POSITION,alias,address,gains,records,answers)
import value_reconsiderseq

TRIAL='renewseq'
LEDGER=PATH/'orders'
BILLS=PATH/'receipts'
BOTH='pooled'
CYCLE='wrong_pair'
UNRESTRICTED='charge'
AUTO='same_dates'
CONTROL='same_service'
EXACT='same_item'
FLIPPED='rotated'
WITHHOLD='stop_removed'
NO_HINT='unrevised'


def board(c):
    score=rank(c)
    index=np.flatnonzero(np.any(score>EPSILON,axis=0))
    use=np.zeros_like(score,bool)
    if len(index):
        context=c['h']|dict(readings=c['h']['readings'][:,index])
        lo,hi=band(context,c['p'])
        use[:,index]=possible(c['z'],lo,hi)
    return score,use


def lead(c):
    order=np.argsort(-c['p'],kind='stable')
    return order[:,:2]


def first(scores,available):
    valid=np.where(available,scores,0.)
    return np.where(valid.max(1)>EPSILON,valid.argmax(1),-1)


def decision(t,c):
    score,ok=board(c)
    n,m=score.shape
    q=lead(c)
    visible=np.zeros_like(ok)
    authored={k:np.zeros_like(ok)for k in (*GEN,CYCLE,BOTH)}
    for r in records()[t].values():
        ix=np.flatnonzero((q[:,0]==r['a'])&(q[:,1]==r['b']))
        visible[np.ix_(ix,r['eligible'])]=True
    for r in answers(t):
        j=r['index'];k=r['method']
        if j<0:continue
        pair=(q[:,0]==r['a'])&(q[:,1]==r['b'])
        authored[k][pair,j]=True
        if k==LEARN:
            authored[BOTH][:,j]=True
            authored[CYCLE][(q[:,1]==r['a'])&(q[:,0]==r['b']),j]=True
    orders={k:first(score,ok&v)for k,v in authored.items()}
    orders[ORDERED]=first(score,ok&visible)
    orders[UNRESTRICTED]=first(score,authored[LEARN])
    orders[POOL]=first(score,ok)
    # Counterfactual search in every viable conflict whenever the author abstains.
    idx=orders[LEARN];act=idx>=0
    orders[WITHHOLD]=np.where(act,idx,orders[POOL])
    orders[AUTO]=np.where(act,orders[POOL],-1)
    service=np.array([r['service']for r in c['meta']])
    publisher=np.array([r['source']+' '+r['title']for r in c['meta']])
    for k,field in [(CONTROL,service),(EXACT,publisher)]:
        same=field[idx,None]==field[None]
        orders[k]=np.where(act,first(score,ok&same),-1)
    for k in (AUTO,CONTROL,EXACT):np.testing.assert_array_equal(orders[k]>=0,act)
    return orders


def spec(s):
    return dict(code=sha(Path(__file__)),source=sha(MATCHED),menu=sha(VIEW),seeds=list(SEEDS),
           seed=SEED,control=sha(orders_done(s)),primary=LEARN,
           files=[sha(Path(m.__file__))for m in (value_measurement,value_waiter,value_reconsiderseq)])


def stamp(s):return LEDGER/s/'complete.json'


def prepare(s):
    tic=monotonic();f=stamp(s);cfg=spec(s)
    if f.exists():assert read(f)['spec']==cfg;return
    bank={};counts=Counter()
    for t in TASKS:
        bank[t]={}
        for k in MODE:
            c=source(t,s,k)
            orders=decision(t,c)
            old=assigned_orders(t,s)[k]
            orders[NO_HINT]=old[PRIORITY]
            # Machines share the pool of accepted offers with the original reader.
            comparable=orders[POOL]!=old[POOL]
            if comparable.any():
                v,_=board(c);i=np.flatnonzero(comparable)
                assert np.all(old[POOL][i]>=0) and np.all(orders[POOL][i]>=0)
                assert np.max(abs(v[i,old[POOL][i]]-v[i,orders[POOL][i]]))<=EPSILON
            if t not in informative():assert all((r==-1).all()for r in orders.values())
            bank[t][k]={name:r.tolist()for name,r in orders.items()}
            if k==CLOUD:counts.update({name:int((r>=0).sum())for name,r in orders.items()})
    publish(f,dict(spec=cfg,orders=bank,seconds=monotonic()-tic,utc=utc()))
    print(utc(),dict(counts),flush=True)


@lru_cache(2)
def lookup(s):
    x=read(stamp(s))
    assert x['spec']==spec(s)
    return x['orders']


def purchase(t,s,k):
    return {name:np.array(v,int)for name,v in lookup(s)[t][k].items()}


def build(t,s):
    rows=[];out={PRIOR:absent(state(t,s))}
    for k in MODE:
        c=source(t,s,k);z=c['z']
        out[k]=absent(z)
        plan=purchase(t,s,k)
        out.update(replay(t,s,c,plan,LEARN,k,rows))
        # Same price schedules need not fetch the same raw observations. Verify each.
        primary=out[k+'_'+LEARN]
        for name in (AUTO,CONTROL,EXACT):
            np.testing.assert_array_equal(out[k+'_'+name]['asked'],primary['asked'])
    invoice(BILLS,t,s,rows)
    return out


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=('orders','pay'))
    p.add_argument('stage',choices=PHASES);a=p.parse_args();s=a.stage
    if a.mode=='orders':prepare(s)
    else:
        freeze(TRIAL,s,spec(s)|dict(signed=sha(stamp(s))),build,False)
        if s==CLOSE:review_calibration(TRIAL)
