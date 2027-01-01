"""One optional keyword selected by forward changes in loss, without extra query dates."""
from value_amend import (ROOT,REGISTER,EVENT,RESPONSE,REAL,PLACEBO,BLIND,ASSOC,TARGET,STAT,ORIGINAL,
     EDITS,ALL as MODES,ASK,edited,cases,TRAIN,CLOSE,PHASES,T1,SOURCES)
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote)
from value_lexfetch import (retrieve as inventory,phase as acquired,address,parent,SLICES,STAGES,
                            check_result,from_cache,fingerprint)
from value_lexprice import (ledger as ability,TRAINED,prepare as prior_data,observe as prior_read,VARS)
from value_topicviews import (PLAIN,zeros,open_terms,DESK,CROWD,DIGITS,USUAL,LEN)
from value_assimilate import state,history,posterior
from value_actionloss import infer,measure,UNIT,EPSILON,evaluate
from value_reachability import band,possible
from value_firmness import origin,PRIOR,PRIMARY
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_purchases import plans as priced,DYNAMIC,ENOUGH,post_value,act,weights
from value_lexbid import (TRIAL as BASELINE,MAIN,BRIDGE,LEXICAL,truncate,billed,matched,restricted,service_count)
from value_backcast import delivery,absent,moved
from contextlib import ExitStack
from unittest.mock import patch
import value_lexbid,value_lexprice,value_lexfetch,value_amend,value_topicviews,value_actionloss
from value_amendindex import (STORE,DONE,phase,archive,ledger,prepare,observe)
import value_amendindex

TRIAL='amendbid'
AUDIT=ROOT/'bids'
JOINT='joint'
SEARCH='choose'
FORCE='force'
SLOT='matched'
CONFIRM='responsible'
CROSS='switch'
COMMON=(ORIGINAL,REAL,BLIND,PLACEBO,STAT,TARGET,ASSOC)
SHARED=(*COMMON,CROSS,JOINT)
OTHERS=tuple('rank_'+m for m in MODES)
RAW=tuple('force_'+m for m in MODES)


def edited_index(left,table):
    result_=left.copy()
    ids=np.flatnonzero(left>=0)
    if len(ids):result_[ids]=table[left[ids]]
    return result_


def incremental(h,meta,first,second):
    # For *the same original proposal* both estimates see exactly the same days and prior.
    # A missing reader return has zero gain and zero class change, including unilateral misses.
    active=np.flatnonzero((first>=0)&(second!=first))
    approve=np.zeros(len(first),bool)
    if not len(active):return approve
    a,b=first[active],second[active]
    data=h['memo']
    delta=data['brier'][:,b].T-data['brier'][:,a].T
    action=data['net'][:,b].T-data['net'][:,a].T
    conditional=meta['w'][active]
    support=data['active'][:,b].sum(0)>=ENOUGH
    outcome=(delta.sum(1)>EPSILON)&((delta*conditional).sum(1)>EPSILON)
    protect=(action.sum(1)>=-EPSILON)&((action*conditional).sum(1)>=-EPSILON)
    approve[active]=outcome&protect&support
    return approve


def plans(h,meta,reach,left,unrestricted):
    n=len(left);i=np.arange(n)
    orders={ORIGINAL:left}
    # Do not convert a replaced question into an additional request.
    same=np.where((left>=0)&(unrestricted>=0),unrestricted,left)
    orders[CROSS]=same
    strength=meta[DYNAMIC]
    bidding=[left]
    for mode in MODES:
        proposal=edited_index(left,h['edit'][mode])
        if not len(h['keys']):
            rank=keep=np.zeros(n,bool)
        else:
            rank=(left>=0)&reach[i,proposal]&(strength[i,proposal]>strength[i,left]+EPSILON)
            keep=(left>=0)&reach[i,proposal]&(strength[i,proposal]>EPSILON)
            keep&=incremental(h,meta,left,proposal)
        orders[mode]=np.where(keep,proposal,left)
        orders['rank_'+mode]=np.where(rank,proposal,left)
        orders['force_'+mode]=proposal
        bidding.append(orders[mode])
    if len(h['keys']):
        matrix=np.array(bidding).T
        top=strength[i[:,None],matrix].argmax(1)
        orders[JOINT]=matrix[i,top]
    else:orders[JOINT]=left
    for k,a in orders.items():
        np.testing.assert_array_equal(a>=0,left>=0)
        for j,x in zip(a,left,strict=True):
            if x>=0:assert h['keys'][x]['channel']==h['keys'][j]['channel']
    return orders


def all_orders(orders,spent):
    # Separate two-way matches avoid dropping a successful pair if a third control has a miss.
    orders=orders.copy();spent=spent.copy();allow=spent.copy()
    for k in SHARED:
        if k==REAL:continue
        fee=matched(spent,[REAL,k])
        for tag,key in (('left_',REAL),('right_',k)):
            orders[tag+k]=orders[key]
            spent[tag+k]=spent[key]
            allow[tag+k]=fee
    return orders,spent,allow


def settings(s):
    return dict(code=sha(Path(__file__)),price=sha(DONE),data=sha(phase(s)),
         orders=sha(snapshot(BASELINE,s)),seed=SEED,seeds=list(SEEDS),prior=PRIMARY,
         dependencies=[sha(Path(m.__file__))for m in (value_lexbid,value_amendindex,
               value_lexprice,value_amend,value_actionloss)])


def apply(t,s):
    z=origin(t,s,PRIMARY);earlier=result(BASELINE,t,s)
    np.testing.assert_array_equal(z['ids'],earlier['ids'])
    old=pick(earlier,MAIN);joined=pick(earlier,BRIDGE)
    history_,reach=prepare(t,s,z);meta=priced(history_,z)
    actions=plans(history_,meta,reach,old['request'][0],joined['request'][0])
    # Lock addresses without touching current measurements or hit counts.
    root=AUDIT/s;order=root/(t+'_orders.json')
    note=dict(config=settings(s),mapping={k:v.tolist()for k,v in actions.items()})
    if order.exists():assert read(order)==note
    else:publish(order,note)
    h=observe(t,s,z,history_)
    costs=billed(h,actions)
    actions,costs,allow=all_orders(actions,costs)
    views=truncate(z,h,actions,costs,allow)
    outputs={k:pick(earlier,k)for k in (PRIOR,PRIMARY,LEXICAL,'with_model_bank',BRIDGE)}
    cache={}
    for key,item in actions.items():
        address=digest([item.tolist(),allow[key].tolist()])
        if address not in cache:
            cache[address]=restricted(z,h,meta,item,costs[key],allow[key],views)
        outputs[key]=cache[address]
    for k,v in old.items():
        np.testing.assert_allclose(outputs[ORIGINAL][k],v,rtol=1.e-10,atol=1.e-12)
    data={};rows=[]
    for k,items in actions.items():
        same=items==actions[ORIGINAL]
        amount=allow[k];equivalent=same&(amount==allow[ORIGINAL])
        for field in ('p','pred'):
            np.testing.assert_array_equal(outputs[k][field][:,equivalent],outputs[ORIGINAL][field][:,equivalent])
        rows.append(dict(task=t,n=len(items),method=k,asks=int((items>=0).sum()),altered=int((~same).sum()),
                    got=int((amount>0).sum()),original=int(costs[k].sum()),consumed=int(amount.sum()),
                    truncated=int((amount<costs[k]).sum()),**service_count(h,items,amount)))
        for tag,v in (('order',items),('bill',costs[k]),('paid',amount)):data[tag+'_'+k]=v
    f=root/(t+'.json');blob=f.with_suffix('.npz')
    if not blob.exists():save_npz(blob,**data)
    else:
        with np.load(blob,allow_pickle=False)as hist:
            for k,v in data.items():np.testing.assert_array_equal(v,hist[k])
    log=dict(spec=settings(s),blob=sha(blob),orders=sha(order),rows=rows)
    if f.exists():assert read(f)==log
    else:publish(f,log)
    return outputs


def run(s):
    freeze(TRIAL,s,settings(s),apply,False)
    f=AUDIT/s/'complete.json'
    if not f.exists():
        rows=[r for t in TASKS for r in read(f.parent/(t+'.json'))['rows']]
        publish(f,dict(spec=settings(s),files={t:sha(f.parent/(t+'.json'))for t in TASKS},
                   predictions=sha(snapshot(TRIAL,s)),cost=table(f.with_suffix('.csv'),rows)))
    else:assert read(f)['spec']==settings(s)
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);run(p.parse_args().stage)
