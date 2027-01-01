"""Only new observations from the original paid document may modify its already signed forecast."""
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
from value_renewseq import (BOTH,CYCLE,UNRESTRICTED,AUTO,CONTROL,EXACT,WITHHOLD,NO_HINT,
              board,lead,first,TRIAL as SHORT,stamp as incomplete,purchase as prior_order)
import value_renewseq
from value_fullreply import (TRIAL as PAID_PRICED,stamp as full_stamp,purchase as renewed,parsed)
from value_cardsheet import (load as sheets,MARK as BULLETINS,WORDS,GUIDANCE,WEATHER,PUBLIC,QUOTE,VX,SPC)
import value_cardsheet,value_fullreply
from value_pricedesk import (summarize,BASE as REDUCTIONS)
from value_recipe import SOURCE
from value_reconsiderseq import normalized
from value_reasons import PROOF
import value_reasons
from value_qualification import (HOME,SEEN,WRITTEN,COMPILED,TRACE,FOIL,ZERO,CONCEPT,TYPES,COUNT,EARLIEST,
               documents,candidate,columns,schema,compiled)
from value_actionloss import condition,control,REGULARIZATION,ZOOM
from value_assimilate import normal,fit_step,shift,RIDGE
import value_qualification
from value_concurrent import (TREE,LEDGER,BOOK,MATCH,DECOY,INSTANCE,RANGE,CROSS,FEATURES,COMMON,TERM,COLLECT,
        BASELINE,DELAYED,FILLED,MODES,passage,together,matrix,explain,design,fisher,clip,read_pairs,keyword,
        item_key,instructions,rank as compete,trial as paired_reader,history as record_fit,quantities,logs)
import value_concurrent

TRIAL='conditionalbid'
ROOT=HOME/'delivery'
TRUTH=MATCH+'_'+TRACE
EXECUTE='revise'
TIE='veto'
FILTER='must_verify'
EXTRA='additional'
ALONE='replacement'
ALWAYS='joint'
ORIGINAL='original'
CHECKS=(EXECUTE,TIE,FILTER,EXTRA,ALONE,ALWAYS)
TOKENS=tuple(MATCH+'_'+k for k in MODES)+(DECOY+'_'+TRACE,)
MACHINE='control'
DIRECT='actual'
TWO=(DIRECT,MACHINE)
SOURCE={DIRECT:LEARN,MACHINE:AUTO}
PROBES=(TRACE,FOIL,ZERO,CONCEPT)


def improve(history):
    active=history['active']
    if active.sum()<ENOUGH:return False
    gain=(history['joint_brier']-history['base_brier']).sum()
    net=(history['joint_net']-history['base_net']).sum()
    return bool(gain>EPSILON and net>=-EPSILON)


def verify(t,s,c,orders):
    z=c['z'];idx=orders;called=idx>=0
    meta,a=get(t,s)
    assert meta==c['meta']
    v,o=gather(c,a,[idx])
    i=np.arange(len(idx))
    arrived=called&(a['bill'][i,idx]>0)
    main=v[i,idx]
    strength=post_value(dict(memo=c['credit'],keys=c['meta']),dict(w=c['w']),idx,main)
    ready=arrived&o[i,idx]&(strength>EPSILON)
    update=np.where(ready[:,None],main,0.)
    return arrived,update


def combined(t,s,c,idx,received):
    z=c['z'];n,k=c['p'].shape
    values={key:dict(step=np.zeros((n,k)),seen=np.zeros(n,bool),worth=np.zeros(n,bool),
         width=np.zeros(n,int))for key in TOKENS}
    anchor=np.zeros(n,bool);h=c['h']
    legacy=joined(t);prior=legacy['ix'][:len(h['truth'])]
    assert np.all(legacy['end'][:len(prior)]<z['times'].min())
    assert max(prior)<min(z['ix'])
    for j in np.unique(idx[received]):
        if j not in candidate(t):continue
        use=np.flatnonzero((idx==j)&received)
        archive={a:matrix(t,j,a)for a in BOOK}
        anchor[use]=np.isfinite(archive[MATCH][1][z['ix'][use]])
        shots=paired_reader(t,j,z,prior,z['ix'][use],h['pre'],c['p'][use],h['truth'],archive)
        cache=logs(t,j)
        for key,(moves,ok,selected)in shots.items():
            item=values[key]
            item['step'][use]=moves
            item['seen'][use]=ok
            item['worth'][use]=improve(quantities(cache,key))
            item['width'][use]=len(selected)
            assert not np.any(ok&~anchor[use])
    return anchor,values


def revise(main,a,how):
    confirm=a['step'];paid=a['seen']
    assert not np.any(confirm[~paid])
    evidence=paid&(np.max(abs(confirm),axis=-1)>EPSILON)
    accept=evidence&a['worth']
    agree=np.sum(main*confirm,axis=1)>EPSILON
    neither=np.max(abs(main),axis=1)<=EPSILON
    if how==EXECUTE:return np.where(accept[:,None],clip(main+confirm),main)
    if how==ALWAYS:return clip(main+confirm)
    if how==EXTRA:return np.where(accept[:,None],confirm,0.)
    if how==ALONE:return confirm
    if how==TIE:return np.where((evidence&~agree&~neither)[:,None],0.,main)
    if how==FILTER:return np.where((evidence&agree)[:,None],main,0.)
    raise KeyError(how)


def attempt(t,s,c,layer,role):
    z=c['z'];hints=SOURCE[role]
    d=pick(result(PAID_PRICED,t,s),layer+'_'+hints)
    index=d['request'][0]
    proposed=index>=0
    arrived,delta=verify(t,s,c,index)
    duplicate=delivery(z,index,proposed,arrived,delta)
    for k,v in duplicate.items():np.testing.assert_allclose(v,d[k],atol=1.e-12)
    title=layer+'_'+role+'_'
    suite={title+ORIGINAL:d}
    valid,extra=combined(t,s,c,index,arrived)
    main=np.where(valid[:,None],delta,0.)
    suite[title+BASELINE]=delivery(z,index,proposed,arrived,main)
    rows=[]
    for tag in TOKENS:
        a=extra[tag]
        methods=CHECKS if tag==TRUTH else (EXECUTE,TIE,FILTER,ALWAYS)
        for how in methods:
            u=revise(main,a,how)
            name=title+tag+'_'+how
            pred=delivery(z,index,proposed,arrived,u)
            suite[name]=pred
            known=a['seen'];eff=a['worth']&known
            rows.append(dict(task=t,arm=name,orders=int(proposed.sum()),returned=int(arrived.sum()),
                 usable=int(valid.sum()),qualifier=int((a['width']>0).sum()),paid_fields=int(a['width'].sum()),
                 present=int(known.sum()),admitted=int(eff.sum()),
                 adjusted=int((pred['step']>0).any(0).sum()),
                 changed_main=int((pred['pred']!=d['pred']).any(0).sum())))
    return suite,rows


def apply(t,s):
    out={PRIOR:absent(state(t,s))}
    rows=[]
    for k in MODE:
        c=source(t,s,k)
        out[k]=absent(c['z'])
        for role in TWO:
            suite,counts=attempt(t,s,c,k,role)
            out.update(suite);rows+=counts
    invoice(ROOT,t,s,rows)
    return out


def settings(s):
    return dict(code=sha(Path(__file__)),first=sha(snapshot(PAID_PRICED,s)),second=sha(LEDGER),scenario=list(TWO),
        seed=SEED,seeds=list(SEEDS),support=ENOUGH,policies=list(CHECKS),base=list(MODE),price=CHARGE,
        choice=sha(Path(value_qualification.__file__)),reader=sha(Path(value_concurrent.__file__)),
        prior=sha(Path(value_fullreply.__file__)))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);s=p.parse_args().stage
    freeze(TRIAL,s,settings(s),apply,False)
    if s==CLOSE:review_calibration(TRIAL)
