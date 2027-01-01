"""Body contribution after the order and receipts are fixed. Preserve every charged failure."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY)
from value_topicviews import (DESK,DIGITS,CROWD,HEADER_ONLY,press,frequencies,stemming,panel,
                open_terms,match,ALL as LATEST)
from value_liveissue import (inventory,ability,origin,state,ledger as latest_memo,combine,TRAIN,
    CLOSE,STAGES,PHASES,PRIMARY,PRIOR,priced,DYNAMIC,EPSILON,strict,snapshot,freeze,
    UNIT,review_calibration,result,pick,delivery,measure,path as archive)
from value_livepair import (PLACE,MEASURE,FREE,EVEN,EARLIER,exposure,load_ as source,mark as acquired)
from value_lexprice import TRAINED
from value_lexfetch import phase
from value_assimilate import normal,RIDGE
from value_actionloss import (partitions,control,REGULARIZATION,MAXIMUM,evaluate)
from value_purchases import post_value
import value_lexprice,value_livepair,value_liveissue,value_assimilate,value_actionloss,value_purchases
from value_bylineseq import (ROOT,FIELDS,PUB,META,ALL,SURPRISE,TIME,VIEWS,TRAINED_ON,EMPTY,
          metadata,read_views,truncate,standardize,standard,innovations,offset,learn,subset,learned)
import value_bylineseq

TRIAL='contentscope'
BASES=tuple(a+'_'+b for a in ('autonomous','statistical','original') for b in (FREE,EVEN))
RAW='body'


def context(t,s):
    z=origin(t,s,PRIMARY)
    keys,_,_,d,_=combine(t,s);old=ability(t);trained=learned(t)
    past,_,_,material,_=inventory(t,TRAIN)
    assert len(keys)==len(past) and old['settled'].max()<z['times'].min()
    source_=source(s);lines=source_['orders'][t]
    receipts={name:[source_['record'][k]['receipt']if k else ''for k in lines[name]]for name in BASES}
    ts=state(t,TRAIN)['times']
    original=subset(read_views(keys,ts,material),old['episodes'])
    now=read_views(keys,z['times'],d)
    np.testing.assert_allclose(original[2],old['readings'],equal_nan=True)
    h={k:dict(keys=keys,memo=old|{field:trained[k+'_'+field]for field in
           ('active','brier','net','delta')})for k in VIEWS}
    return dict(z=z,keys=keys,history=original,current=now,archive=d,receipts=receipts,models=h,
         weight=priced(h[TIME],z)['w'],prior=old,task=t,phase=s)


def predict(u,item,cost,group,cache):
    z=u['z'];a=item['request'][0];seen=item['observed'][0];ask=item['asked'][0]
    np.testing.assert_array_equal(seen,cost>0)
    if not ask.any():return {mode:item for mode in VIEWS}
    assert not np.any(seen&~ask)
    ids=np.arange(len(a));i=ids[ask];h=u['prior']
    full=u['archive']['bill'][i,a[i]]
    edits=i[(cost[i]>0)&(cost[i]<full)]
    token=tuple((int(j),int(a[j]),int(cost[j])) for j in edits)
    if token not in cache:
        views=truncate(u['task'],u['phase'],u['keys'],z['times'],u['archive'],u['current'],a,cost,
                       u['receipts'][group])
        cache[token]=learn(h['pre'],h['truth'],u['history'],z['p'].mean(0),views)
    result_={}
    for k,(delta,valid)in cache[token].items():
        shift=delta[ids,a]
        worth=post_value(u['models'][k],dict(w=u['weight']),a,shift)>EPSILON
        moves=np.where((worth&seen&valid[ids,a])[:,None],shift,0.)
        result_[k]=delivery(z,a,ask,seen,moves)
        for col in ('observed','asked','request'):np.testing.assert_array_equal(result_[k][col],item[col])
    return result_


def settings(s):
    return dict(phase=s,seed=SEED,seeds=list(SEEDS),fit=sha(TRAINED_ON),
         algorithm=sha(Path(__file__)),new=sha(archive(s)),receipts=sha(acquired(s)),groups=list(BASES),
         program=[sha(Path(m.__file__))for m in (value_bylineseq,value_purchases,value_livepair)])


def apply(t,s):
    d,methods,fees=exposure(t,s)
    u=context(t,s);res={k:methods[k]for k in (PRIOR,PRIMARY)}
    cache={}
    for group in BASES:
        old=methods[group]
        res[group+'_'+RAW]=old
        for k,v in predict(u,old,fees[group],group,cache).items():
            strict(u['z'],v);res[group+'_'+k]=v
    return res


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    s=p.parse_args().stage;freeze(TRIAL,s,settings(s),apply,False)
    if s==CLOSE:review_calibration(TRIAL)
