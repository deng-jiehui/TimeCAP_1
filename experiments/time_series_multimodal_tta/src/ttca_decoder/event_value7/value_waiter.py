"""Replay signed one-request orders only. Evidence refusal is distinct from search abstention."""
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

TRIAL='waiter'
SILENT='hidden'
FORCED='forced'
LAGGED='slow'
PRIOR_QUERY='outdated'
CHARGE='one inquiry, including misses'
LOGS=AREA_/'receipts'


def gather(c,a,requests):
    n,k=c['p'].shape
    m=len(c['meta'])
    mask=np.zeros((n,m),bool)
    for r in requests:
        i=np.flatnonzero(r>=0)
        assert np.all(r[i]<m)
        mask[i,r[i]]=True
    v=np.zeros((n,m,k));active=np.zeros((n,m),bool)
    j=np.flatnonzero(mask.any(0))
    if len(j):
        h=c['h']
        assert min(h['truth'])>=0
        x=np.where(mask[:,j],a['x'][:,j],np.nan)
        v[:,j],active[:,j]=infer(h['pre'],h['truth'],h['readings'][:,j],c['p'],x)
    assert not np.any(v[~mask]) and not active[~mask].any()
    return v,active


def previous(c,a):
    # Delayed reader cannot see today. First query can use only previous training observations.
    clock=c['z']['times']
    assert (np.diff(clock)>=0).all()
    previous_row=np.searchsorted(clock,clock,side='left')
    rows=np.vstack([c['h']['readings'][-1:],a['x']])
    x=rows[previous_row]
    used=previous_row>0
    assert (clock[previous_row[used]-1]<clock[used]).all()
    return dict(a,x=x)


def readout(c,a,r,extracted,rule='both',body=None):
    z=c['z'];n=len(r)
    seek=r>=0;i=np.arange(n)
    arrived=seek&(a['bill'][i,r]>0)
    observed=np.where(arrived,a['n'][i,r],0)
    cost=np.where(arrived,a['bill'][i,r],0)
    if body is None:body=a
    v,active=extracted
    u=v[i,r]
    ready=arrived&np.isfinite(body['x'][i,r])&active[i,r]
    strength=post_value(dict(memo=c['credit'],keys=c['meta']),dict(w=c['w']),r,u)
    approve=ready&(strength>EPSILON)
    if rule==FORCED:approve=ready
    elif rule==SILENT:approve=np.zeros(n,bool)
    else:assert rule=='both'
    item=delivery(z,r,seek,arrived,np.where(approve[:,None],u,0.))
    altered=(item['step']!=0).any(0)
    counts=dict(n=n,no_request=int((~seek).sum()),asked=int(seek.sum()),miss=int((seek&~arrived).sum()),
          receipt=int(arrived.sum()),unusable=int((arrived&~ready).sum()),decline=int((ready&~approve).sum()),
          neutral=int((approve&~altered).sum()),changed=int(altered.sum()),
          changed_class=int((item['pred']!=z['pred']).any(0).sum()),
          response_cost=int(cost.sum()),records=int(observed.sum()))
    assert counts['n']==sum(counts[k]for k in ('no_request','miss','unusable','decline','neutral','changed'))
    return item,counts


def replay(t,s,c,orders,target,level,rows,checks=True):
    assert target in orders
    meta,a=get(t,s)
    assert meta==c['meta']
    shared=gather(c,a,orders.values())
    suite={}
    def record(name,idx,measure=a,look=shared,rule='both',body=None):
        item,metrics=readout(c,measure,idx,look,rule,body)
        arm=level+'_'+name
        assert arm not in suite
        suite[arm]=item
        rows.append(dict(task=t,arm=arm,**metrics))
    for name,r in orders.items():record(name,r)
    if checks:
        r=orders[target]
        record(FORCED,r,rule=FORCED)
        record(SILENT,r,rule=SILENT)
        delayed=get(t,s,True)[1]
        record(LAGGED,r,delayed,gather(c,delayed,[r]))
        old=previous(c,a)
        record(PRIOR_QUERY,r,look=gather(c,old,[r]),body=old)
    return suite


def settings(s):
    return dict(code=sha(Path(__file__)),plan=sha(orders_done(s)),seed=SEED,seeds=list(SEEDS),cost=CHARGE,
            primary=PRIORITY,source=sha(SIGNED),post=ENOUGH,sorted=sha(PAID),
            base=sha(snapshot(PREMIUM,s)),parents=[sha(Path(m.__file__))for m in
                (value_measurement,value_purchases,value_pricedesk,value_actionloss)])


def invoice(folder,t,s,entries):
    path=folder/s/(t+'.csv')
    if not path.exists():table(path,entries)
    with open(path,newline='')as f:
        import csv
        assert list(csv.DictReader(f))==[{k:str(v)for k,v in r.items()}for r in entries]


def build(t,s):
    suite={PRIOR:absent(state(t,s))};rows=[]
    orders=assigned_orders(t,s)
    for mode in MODE:
        c=source(t,s,mode)
        suite[mode]=absent(c['z'])
        suite.update(replay(t,s,c,orders[mode],PRIORITY,mode,rows))
    invoice(LOGS,t,s,rows)
    return suite


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);s=p.parse_args().stage
    freeze(TRIAL,s,settings(s),build,False)
    if s==CLOSE:review_calibration(TRIAL)
