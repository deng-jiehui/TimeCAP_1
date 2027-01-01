"""Counterfactual opportunity-matched search. One opportunity, with the same reader for a changed query."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY)
from value_topicviews import (press,open_terms,DESK,CROWD,DIGITS,frequencies,stemming,PLAIN,subset,
       zeros,issued)
from value_lexfetch import retrieve as inventory,phase as acquired,address,STAGES,check_result
from value_lexprice import (ledger as ability,TRAINED,prepare as prior_data,observe as prior_read,VARS)
from value_actionloss import infer,measure,UNIT,EPSILON,evaluate,TRAIN,CLOSE,PHASES
from value_assimilate import state,posterior
from value_firmness import origin,PRIOR,PRIMARY
from value_purchases import plans as priced,DYNAMIC,act
from value_backcast import delivery,absent
from value_reachability import band,possible
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from unittest.mock import patch
import value_topicviews,value_lexprice,value_lexfetch,value_actionloss
from value_liveissue import combine,ledger as recent,path as fresh,versions
from value_purchases import value as credibility
from value_lexbid import T0,T1,T2,ALL as POST
from value_topicviews import (clean_terms,open_terms,match,participants,USUAL,LEN,ALL as LATEST,
                     panel,tokenized,lexical)
from value_beats import book
from value_streamtext import MARK as INDEX,scope
from value_forumposts import connection
from value_seek import write,request,w,REVISION,LIMIT,SYSTEM
from value_recipe import verify
import value_liveissue,value_purchases,value_seek,value_recipe,value_streamtext
import re
from value_demands import (BASE,HINTS,SUGGESTIONS,CASES,RANK,PERM,BLIND,COUNTS,RARE,COMMON,RESIDUAL,
    POLICIES,LEARNED,ACCEPT,bindings,hints)
from value_liveissue import update as active
from value_lexfetch import check_result,parent as billing
import value_demands,value_actionloss,value_assimilate
from value_requireindex import (index as stamp,load as material,postings)
from value_livebid import TRIAL as FIXED,GRANDFATHER,RESEARCH,SEEDLING,BASE as OTHER
from value_purchases import post_value,weights,ENOUGH
from value_actionloss import partitions
from value_backcast import moved
import value_requireindex,value_livebid
from value_needprice import FIT,history_,earns,pairs
from value_lexbid import billed,service_count,matched
from value_lexfetch import address
from value_exposure import identify
import value_needprice

TRIAL='needbid'
RESULT=BASE/'bids'
ACTIVE='bound'
MANDATORY='demand'
ROOT='original'
AUTO='degrees'
PREFERRED=ACTIVE+'_'+RANK
CANDIDATES=(PREFERRED,MANDATORY+'_'+RANK)
REFS=(ROOT,*(MANDATORY+'_'+k for k in (PERM,BLIND,COUNTS,COMMON,RARE,RESIDUAL)))
COMPARISONS=[(CANDIDATES[0],ROOT),*((CANDIDATES[1],k)for k in REFS)]


def pin(a,decisions,price,route):
    table={(int(i),int(j)):v for v,(i,j)in enumerate(zip(price['parent'],price['child']))}
    actions={ROOT:a}
    for key,m in route.items():
        desired=np.full_like(a,-1)
        yes=np.flatnonzero(a>=0)
        desired[yes]=m[a[yes]]
        changed=a.copy();active=(desired>=0)&(desired!=a)
        for i in np.flatnonzero(active):
            pos=table[a[i],desired[i]]
            if decisions[i,pos]:changed[i]=desired[i]
        actions[ACTIVE+'_'+key]=changed
        actions[MANDATORY+'_'+key]=desired
    return actions


def fees(h,choices):
    cost=billed(h,choices);allow=cost.copy()
    for j,(a,b) in enumerate(COMPARISONS):
        left='l'+str(j);right='r'+str(j)
        pay=matched(cost,(a,b))
        for key,orig in ((left,a),(right,b)):
            choices[key]=choices[orig]
            cost[key]=cost[orig];allow[key]=pay
    return cost,allow


def truncated(h,t,choices,cost,amounts):
    actual=set()
    for k,a in choices.items():
        for i in np.flatnonzero((amounts[k]>0)&(amounts[k]<cost[k])):
            actual.add((int(i),int(a[i]),int(amounts[k][i])))
    if not actual:return {}
    values={};d=h['evidence']
    with open_terms()as(c,q):
        for i,j,n in sorted(actual):
            row=h['keys'][j]
            assert row['channel']==CROWD
            cut=int(t[i]);words=tuple(row['words'])
            if 'anchor'in row:
                ids=postings(c,q,cut,row['anchor'],words,n)
            else:
                ids=match(c,q,cut,None if words==LATEST else ' '.join(words),cap=n)
            assert len(ids)==n and ids[0]==d['latest'][i,j]and ids[-1]>d['id'][i,j]
            values[i,j,n]=float(panel(q['at'][ids],q['vote'][ids],cut)[2])
    return values


def read_actions(z,h,old,a,choices,cost,amounts,views,initial):
    # Binding changes retrieval only. Apply exactly the original topic reader and its
    # post-retrieval reward gate. A changed question with the same receipt gets the same result.
    d=h['evidence'];p=z['p'].mean(0)
    w=weights(p,old['prob']);r=measure(d,h['keys'])if h['keys']else np.empty((len(a),0))
    i=np.arange(len(a))
    def evaluate_one(local,live_rows):
        move,_=infer(old['pre'],old['truth'],old['readings'],p,local)
        rows=move[i,a]
        gain=post_value(dict(memo=old,keys=h['keys']),dict(w=w),a,rows)
        return np.where((live_rows&(gain>EPSILON))[:,None],rows,0.)
    out={};memo={}
    for key,proposal in choices.items():
        charges=amounts[key];obs=charges>0
        spec=digest([proposal.tolist(),charges.tolist()])
        if spec in memo:out[key]=memo[spec];continue
        if key==ROOT:item=initial
        elif not np.any(proposal>=0):item=absent(z)
        else:
            assert np.all((proposal<0)|(a>=0))
            assert np.all((~obs)|(proposal>=0))
            parent=np.full_like(old['readings'][:1],np.nan)
            values=np.broadcast_to(parent,(len(a),parent.shape[1])).copy()
            for u in np.flatnonzero(obs):
                j=int(proposal[u]);fee=int(charges[u])
                values[u,a[u]]=views[u,j,fee]if fee<cost[key][u]else r[u,j]
            before=(charges==cost[ROOT])&(proposal==a)
            delta=evaluate_one(values,obs)
            item=delivery(z,proposal,proposal>=0,obs,delta)
            np.testing.assert_allclose(item['p'][:,before],initial['p'][:,before],rtol=1.e-10,atol=1.e-11)
            for name in ('p','pred','step'):item[name][:,before]=initial[name][:,before]
        strict(z,item);out[key]=item;memo[spec]=item
    return out


def settings(s):
    return dict(code=sha(Path(__file__)),feedback=sha(FIT),data=sha(stamp(s)),
           origin=sha(snapshot(FIXED,s)),seed=SEED,seeds=list(SEEDS),pairs=[list(q)for q in COMPARISONS],
           links=[sha(Path(m.__file__))for m in(value_purchases,value_needprice,value_livebid,
                 value_lexprice,value_actionloss,value_requireindex)])


def apply(t,s):
    ref=result(FIXED,t,s);z=origin(t,s,PRIMARY)
    selected=pick(ref,RESEARCH+'_'+GRANDFATHER)
    keys,route,_,d,old_n=material(t,s)
    sample=material(t,TRAIN)
    assert old_n==sample[4] and len(keys)==len(sample[0])
    for x,y in zip(keys,sample[0]):
        assert address(x)==address(y)and x.get('anchor')==y.get('anchor')
    for k,a in route.items():np.testing.assert_array_equal(a,sample[1][k])
    old=ability(t);g=history_(t)
    assert old['settled'].max()<z['times'].min()
    pricing=earns(g,weights(z['p'].mean(0),old['prob']))
    a=selected['request'][0]
    actions=pin(a,pricing,g,route)
    root=RESULT/s;start=root/(t+'_plan.json')
    declaration=dict(spec=settings(s),actions={k:x.tolist()for k,x in actions.items()})
    if start.exists():assert read(start)==declaration
    else:publish(start,declaration)
    h=dict(keys=keys,evidence=d)
    cost,amounts=fees(h,actions)
    observed=truncated(h,z['times'],actions,cost,amounts)
    out=read_actions(z,h,old,a,actions,cost,amounts,observed,selected)
    for j,_ in enumerate(COMPARISONS):
        left,right=out['l'+str(j)],out['r'+str(j)]
        np.testing.assert_array_equal(left['observed'],right['observed'])
    rows=[];details={}
    for k,v in actions.items():
        n=amounts[k]
        rows.append(dict(task=t,arm=k,n=len(n),asked=int((v>=0).sum()),changed_query=int(((a!=v)&(v>=0)).sum()),
           received=int((n>0).sum()),paid=int(n.sum()),truncated=int((n<cost[k]).sum()),
           altered=int((out[k]['p']!=selected['p']).any((0,2)).sum()),
           different=int((out[k]['pred']!=selected['pred']).any(0).sum()),**service_count(h,v,n)))
        details[k+'_paid']=n
    f=root/(t+'.json');p=f.with_suffix('.npz')
    if not p.exists():save_npz(p,**details)
    else:
        with np.load(p,allow_pickle=False)as q:
            for k,v in details.items():np.testing.assert_array_equal(v,q[k])
    data=dict(plan=sha(start),cost=sha(p),rows=rows)
    if not f.exists():publish(f,data)
    else:assert read(f)==data
    return {PRIOR:pick(ref,PRIOR),PRIMARY:pick(ref,PRIMARY),AUTO:pick(ref,OTHER+'_'+GRANDFATHER)}|out


def run(s):
    freeze(TRIAL,s,settings(s),apply,False)
    f=RESULT/s/'complete.json'
    if not f.exists():
        rows=[r for t in TASKS for r in read(f.parent/(t+'.json'))['rows']]
        publish(f,dict(spec=settings(s),forecasts=sha(snapshot(TRIAL,s)),cost=table(f.with_suffix('.csv'),rows)))
    else:assert read(f)['spec']==settings(s)
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
