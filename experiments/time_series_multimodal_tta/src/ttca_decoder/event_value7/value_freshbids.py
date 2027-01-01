"""Is item repetition causing the damage? Restrict current delivery then relearn on equally fresh experience."""
from value_topicviews import (SEED,SEEDS,SPEC,TASKS,OUT,Path,sha,digest,read,publish,table,np,training,monotonic,
    utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,state,history,controls,posterior,normal,
    residual,informative,strict,freeze,result,pick,snapshot,review_calibration,absent,delivery,vote,stats,metrics,
    good,re,SPACE,FIND,ISSUE,book,DESK,CROWD,press,layout,connection,tokenized,lexical,open_terms,word_index,
    scope,match,SOCIAL,RELEASES,SETUP,write,w,REVISION,SYSTEM,LIMIT,request,decode,benchmark,USUAL,PLAIN,
    HEADER_ONLY,zeros,FIELDS,clean_terms,stemming,records,csr_matrix,sha256,STAMP)
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
import value_topicviews,value_actionloss,value_speechbank,value_streamtext
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from itertools import product,chain
from value_specimens import (AREA,PROOF,FIELDSHOWN,COST,SAMPLES,DISAGREE,GROUPS,SERVICE,PANEL,EARLY,
     MAXIMUM_AGE,selection,params,documents)
import value_specimens,value_seek
from value_counterwords import (TOLD,BLIND,PLACEBO,LITERAL,ASSISTED,EXPERIMENT,SIDES,COUNT,TERMS,ticket,entries,
      previous as priors)
import value_counterwords
from contextlib import ExitStack
from value_topicviews import lookup
from value_speechbank import tokens as published_words
from value_twosided import (TOPIC,TRANSLATED,MODES,TRAINING,VERSIONS,arms,receipts,target as executed)
from value_purchases import (plans,weights,post_value,ENOUGH,POST,DYNAMIC,AUTO,act)
from value_actionloss import partitions
from value_reachability import band,possible
from value_decisiontree import response_map
import value_twosided,value_reachability,value_purchases,value_decisiontree
from value_teachviews import (TRACE,READER,POSSIBLE,mark as settled,memory,application)
from value_purchasestudy import TRIAL as LEGACY
from value_repoll import INCUMBENTS
import value_teachviews,value_repoll
from value_stipulate import TRIAL as AUTO_TRIAL
from value_wordbids import (baseline,TITLE,AGE,BASE,HISTORY,OLDER,FINISHED,MASK,ATTEMPT,STRONG,
     designs,spec as first_params,TRIAL as FIRST_PASS,selection_,eliminate,freeze_on)
from unittest.mock import patch
from value_assimilate import previous as consecutive
import value_wordbids
from value_neweditions import (ROOT,marker as observed,mem as interim,mask as fresh,available,apply as applied)
import value_neweditions

TRIAL='freshbids'
PRIOR='old'
LIMIT='current_only'
LEDGER=ROOT/'agenda'
ORDERS=(ATTEMPT,STRONG,BLIND,PLACEBO,'literal','expanded')
FRESH='fresh_'
DEPRECATED='old_'
IMMEDIATE='filter_'


def discard(z,out,t,s):
    fee=out['request'][0];paid=fee>=0
    seen=np.zeros(len(fee),bool)
    i=np.flatnonzero(paid)
    if i.size:seen[i]=fresh(t,s)[i,fee[i]]
    item={k:v.copy()for k,v in out.items()}
    for k in ('p','pred'):item[k][:,~seen]=z[k][:,~seen]
    item['step'][:,~seen]=0.
    item['observed'][:,~seen]=False
    strict(z,item)
    return item


def suite(t,s):
    z=baseline(t,s,BASE)
    log=result(FIRST_PASS,t,s)
    out={k:pick(log,k)for k in HISTORY}
    for n in ORDERS:
        x=pick(log,n)
        strict(z,x)
        out[DEPRECATED+n]=x
        out[IMMEDIATE+n]=discard(z,x,t,s)
    # Cache the original memos before substituting a version restricted to newly issued records.
    for k in (READER,AGE,TITLE):memory(t,k)
    with patch.object(value_wordbids,'application',applied):
        items,bills=value_wordbids.simulate(t,s,z,BASE)
    out.update({FRESH+k:v for k,v in items.items()})
    path=LEDGER/s/(t+'.json');f=path.with_suffix('.npz')
    rows={k:np.stack([v[k]for v in bills.values()])for k in next(iter(bills.values()))}
    if not f.exists():save_npz(f,**rows)
    else:
        with np.load(f,allow_pickle=False)as old:
            for k,v in rows.items():np.testing.assert_array_equal(v,old[k])
    data_=dict(spec=config(s),digest=sha(f),order=list(bills))
    if path.exists():assert read(path)==data_
    else:publish(path,data_)
    return out


def config(s):
    return dict(code=sha(Path(__file__)),baseline=sha(snapshot(FIRST_PASS,s)),fees=sha(observed()),
        inputs=sha(executed(s)),stage=s,seed=SEED,seeds=list(SEEDS),orders=list(ORDERS),
        methods=[sha(Path(x.__file__))for x in (value_wordbids,value_neweditions)])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    s=p.parse_args().stage
    freeze(TRIAL,s,config(s),suite,False)
    if s==CLOSE:review_calibration(TRIAL)
