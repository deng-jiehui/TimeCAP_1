"""Fit one disambiguating read per distinct choice, reusing identical histories from the original prompts."""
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
from value_qualification import row_view
from value_conditionalbid import (TRIAL as QUALIFIED,TOKENS,TRUTH,EXECUTE,TIE,FILTER,EXTRA,ALONE,
      ALWAYS,ORIGINAL,CHECKS,PROBES,MACHINE,DIRECT,TWO,SOURCE as ANCHORS,improve,verify as verify_first,revise)
import value_conditionalbid
from value_falsealarm import (RISK,MENU,ACTION,BOUND,ACTION_ERROR,REVERSE,UNPAID,UNLEARNED,OLD,ALTERNATE,
     CHECKLIST,LEADS,requests_for)
import value_falsealarm

COSTS=RISK/'records'
SIGN=COSTS/'complete.json'
CONTROLLED='identical_width'
POSITION='offset'
LEX='overlap'
COMPARE=(*LEADS,CONTROLLED,LEX,POSITION)


def authored(t,j,keys):
    out={}
    for k in LEADS:
        prompt=requests_for(t).get((j,k),())
        out[k]=tuple(sorted(keys.index(a)for a in prompt))
    width=len(out[ACTION_ERROR])
    out[LEX]=tuple(sorted(keyword(t,j,keys,width)))
    out[CONTROLLED]='learn'+str(width)
    out[POSITION]=out[ACTION_ERROR]
    return out


def lookup(t,j,keys):
    presets=instructions(t,j,keys)
    legacy={(MATCH,tuple(sorted(v))):MATCH+'_'+k for k,v in presets.items()}
    legacy[DECOY,tuple(sorted(presets[TRACE]))]=DECOY+'_'+TRACE
    legacy[MATCH,'learn'+str(len(presets[TRACE]))]=MATCH+'_'+COMMON
    selections=authored(t,j,keys)
    return {k:legacy.get((DECOY if k==POSITION else MATCH,v))for k,v in selections.items()}


def current(t,j,p,u,y,train,apply,materials,require=COMPARE):
    keys=materials[MATCH][0]
    options=authored(t,j,keys);width=len(options[ACTION_ERROR])
    result={}
    for when in BOOK:
        wanted=[k for k in require if (k==POSITION)==(when==DECOY)]
        if not wanted:continue
        if not len(keys):
            for tag in wanted:result[tag]=(np.zeros_like(u),np.zeros(len(u),bool),[])
            continue
        _,main,x=materials[when]
        samples,valid=design(p,u,main,x,train,apply)
        if CONTROLLED in wanted:
            options[CONTROLLED]=tuple(sorted(compete(p,y,samples,valid,width)))
        reused={}
        for tag in wanted:
            subset=options[tag]
            if subset not in reused:
                reused[subset]=read_pairs(p,u,y,samples,valid,list(subset))
            result[tag]=(*reused[subset],list(subset))
    return result


def serial(t,j):
    z=joined(t);g=prices(t);material={a:matrix(t,j,a)for a in BOOK}
    p=z['p'].mean(0)
    prev,_,truth,keep,_=setup(t)
    np.testing.assert_array_equal(z['ix'],prev['ix'])
    mapping=lookup(t,j,material[MATCH][0])
    acquired=logs(t,j)
    missing=[k for k,v in mapping.items()if v is None]
    output={k:quantities(acquired,v)for k,v in mapping.items()if v is not None}
    if not missing:return output,mapping
    records=[];ids=[]
    for segment,old,now in frames(z,keep):
        if segment==0:continue
        fresh=current(t,j,p[old],p[now],truth[old],z['ix'][old],z['ix'][now],material,missing)
        records.append(fresh);ids.extend(now)
    select=np.flatnonzero(g['block']==1)
    np.testing.assert_array_equal(g['index'][select],ids)
    ids=np.array(ids)
    for label in missing:
        delta=np.concatenate([d[label][0]for d in records])
        ok=np.concatenate([d[label][1]for d in records])
        primary=g['delta'][select,j];base=clip(delta+primary)
        isolated=evaluate(z,ids,delta[:,None,:],truth)
        total=evaluate(z,ids,base[:,None,:],truth)
        output[label]=dict(change=delta,active=ok,main=primary,new=base,
            base_brier=g['brier'][select,j],base_net=g['net'][select,j],
            verify_brier=isolated[0][:,0],verify_net=isolated[1][:,0],
            joint_brier=total[0][:,0],joint_net=total[1][:,0])
    return output,mapping


def settings():
    return dict(code=sha(Path(__file__)),reader=sha(Path(value_concurrent.__file__)),old=sha(LEDGER),
         prompts=sha(BOUND),price=sha(PAID),seed=SEED,seeds=list(SEEDS),policies=list(COMPARE))


def build():
    start=monotonic();f=SIGN;cfg=settings()
    if f.exists():assert read(f)['spec']==cfg;return
    hashes={};records=[]
    for t in TASKS:
        for j in candidate(t):
            name=t+'_'+str(j)
            file=COSTS/(name+'.json')
            bank=file.with_suffix('.npz')
            if not file.exists():
                d,cache=serial(t,j)
                pack={k+'__'+u:v for k,a in d.items()for u,v in a.items()if cache[k]is None}
                if bank.exists():
                    with np.load(bank,allow_pickle=False)as z:
                        for k,v in pack.items():np.testing.assert_array_equal(z[k],v)
                else:save_npz(bank,**pack)
                publish(file,dict(reuse=cache,hash=sha(bank),spec=cfg))
            meta=read(file)
            assert meta['hash']==sha(bank)and meta['spec']==cfg
            hashes[name]=sha(file)
            with np.load(bank,allow_pickle=False)as z:paid=dict(z)
            for k,source in meta['reuse'].items():
                series=quantities(logs(t,j),source)if source else quantities(paid,k)
                records.append(dict(task=t,index=j,method=k,prior=source or '',enabled=improve(series),
                                 **{a:float(b.sum())for a,b in series.items()if b.ndim==1}))
        print(utc(),t,len(records),round(monotonic()-start,1),flush=True)
    print('reused',sum(bool(r['prior'])for r in records))
    publish(f,dict(spec=cfg,files=hashes,reports=table(f.with_suffix('.csv'),records),seconds=monotonic()-start,utc=utc()))


@lru_cache(84)
def approved(t,j):
    spec=read(SIGN);name=t+'_'+str(j);file=COSTS/(name+'.json');bank=file.with_suffix('.npz')
    assert spec['spec']==settings()and spec['files'][name]==sha(file)
    meta=read(file);assert meta['hash']==sha(bank)and meta['spec']==spec['spec']
    with np.load(bank,allow_pickle=False)as z:paid=dict(z)
    return {k:improve(quantities(logs(t,j),a)if a else quantities(paid,k))for k,a in meta['reuse'].items()}


if __name__=='__main__':ArgumentParser().parse_args();build()
