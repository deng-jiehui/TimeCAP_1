"""Attach the same forward reader to every additional query. Do not refit legacy columns."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_last import receipt as records
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_partition import (load as terms,mark as inventory,inventory as sources,brief)
from value_purchasestudy import TRIAL as OLDER
from value_stipulate import TRIAL as AUTOMATIC
from value_skills import logits
from scipy.special import softmax
from itertools import product,chain
import value_assimilate,value_trials,value_last,value_partition,value_repoll,value_backcast
from value_actionloss import apply as current,returns,measure
from value_topicviews import (CROWD,DESK,DIGITS,PLAIN,HEADER_ONLY,FIND,ISSUE,ALL,
     mark as searched,load as topics,press,open_terms,USUAL)
from value_purchases import (KERNEL,ENOUGH,EQUALIZATION,weights,paired,post_value,
    plans as priced,act,schedule as policy,historical_age,AUTO,DYNAMIC,RAW,WRITTEN,COLD,FREE)
from value_releaseunit import share
from value_firmness import origin,PRIMARY,PRIOR
from value_offerdesk import best,match
from value_invoice import TRIAL as BILL
import value_actionloss,value_purchases,value_topicviews,value_releaseunit,value_invoice
from value_gatesample import TRIAL as COMPRESSED
from value_reachability import read_ as bound,seal as limits
from value_paidgate import AGENT as ISSUED,ENDOGENOUS,prospective,mask
from value_purchases import BETTER,POST,SEPARATE
import value_gatesample,value_paidgate,value_reachability
from value_specimens import experiences,PANEL,pairs as matched_pairs
from value_briefing import good,language,rewrite,ticket
from value_beats import book,reword
from value_topicviews import (clean_terms,send,zeros,FIELDS,LEN,issued,participants,observed)
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from value_voices import token_score
from value_streamtext import MARK as STREAM
from value_speechbank import SIGN as ARCHIVE
from value_editor import context as description
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from datetime import datetime,timezone
import value_specimens,value_briefing,value_beats,value_seek,value_recipe
import json,re,os
from value_linguist import (ZONE,INVENTORY,T0,T1,T2,WRITERS,WORDS,CONCEPT,BASE,PRF,LLM,
                     METHODS,SOURCES,ingredients,archive_counts,offers,neighbors)
import value_linguist
from value_authorship import DRAFTS,FIRST,SECOND,ASK,load as authored,manifest
from value_topicviews import subset,stemming,frequencies
import value_authorship
from value_lexfetch import (INDEX,SELECT,BASELINE,PEOPLE,STAGES,address,phase as search_done,
          retrieve as purchased,taskfile)
from value_actionloss import partitions as rounds_
from value_reachability import band,possible
import value_lexfetch

PRICE=ZONE/'payoff'
TRAINED=PRICE/'complete.json'
VARS=('readings','delta','active','brier','net','hits')


def settings():
    return dict(code=sha(Path(__file__)),original=sha(payoff()),new=sha(search_done(TRAIN)),
       dependencies=[sha(Path(m.__file__))for m in (value_actionloss,value_assimilate,
          value_topicviews,value_lexfetch)],seed=SEED,seeds=list(SEEDS),threshold=sha(STAMP),block=UNIT)


def assist(t):
    h=training_log(t);z=state(t,TRAIN)
    keys,_,_,e,cut=purchased(t,TRAIN)
    use=h['episodes'];later=h['example']
    np.testing.assert_array_equal(use,np.arange(len(use)))
    extra=len(keys)-cut
    x=measure(e,keys)[:,cut:]if extra else np.empty((len(z['ix']),0))
    y=np.zeros(len(z['ix']),int)
    y[use]=h['truth'];p=z['p'].mean(0)
    if extra:assert t in informative()and np.all(y>=0)
    records=[];trace=[]
    for older,ids in rounds_(z,use):
        shift,active=infer(p[older],y[older],x[older],p[ids],x[ids])
        assert z['end'][older].max()<z['times'][ids].min()
        g,f=evaluate(z,ids,shift,y)
        records.append(dict(brier=g,net=f,delta=shift,active=active,hits=e['hit'][ids,cut:]))
        trace.extend(ids)
    np.testing.assert_array_equal(later,trace)
    out={k:np.concatenate([b[k]for b in records],axis=0)for k in records[0]}
    out['readings']=x[use]
    assert np.all(~out['active']|out['hits'])
    return out


def run():
    cfg=settings();start=monotonic()
    if TRAINED.exists():assert read(TRAINED)['spec']==cfg;return
    hashes={}
    for t in TASKS:
        sig=PRICE/(t+'.json');f=sig.with_suffix('.npz')
        if not sig.exists():
            v=assist(t)
            if not f.exists():save_npz(f,**v)
            else:
                with np.load(f,allow_pickle=False)as prev:
                    for k,d in v.items():np.testing.assert_array_equal(prev[k],d)
            publish(sig,dict(spec=cfg,file=sha(f),traces=list(v['brier'].shape)))
        s=read(sig);assert s['spec']==cfg and s['file']==sha(f)
        hashes[t]=sha(sig)
        print(utc(),t,s['traces'],round(monotonic()-start,2),flush=True)
    publish(TRAINED,dict(spec=cfg,files=hashes,seconds=monotonic()-start,utc=utc()))


@lru_cache(7)
def ledger(t):
    a=read(TRAINED);b=PRICE/(t+'.json');f=b.with_suffix('.npz')
    assert a['spec']==settings()and a['files'][t]==sha(b)and read(b)['file']==sha(f)
    old=training_log(t)
    with np.load(f,allow_pickle=False)as z:
        out={k:np.concatenate([old[k],z[k]],axis=1)for k in VARS}
    return old|out


def prepare(t,s,z):
    keys,grid,tags,d,offset=purchased(t,s)
    earlier,ix,other,_,count=purchased(t,TRAIN)
    assert count==offset and tags==other and [address(a)for a in keys]==[address(a)for a in earlier]
    for k,v in grid.items():np.testing.assert_array_equal(ix[k],v)
    past=ledger(t)
    assert past['settled'].max()<z['times'].min()
    memory=dict(memo=past,keys=keys,grid=grid,tags=tags,offset=offset)
    live=bound(t,s,PRIMARY)['reachable']
    extra=past|dict(readings=past['readings'][:,offset:])
    if len(keys)>offset:
        low,high=band(extra,z['p'].mean(0))
        live=np.hstack((live,possible(z,low,high)))
    return memory,live


def observe(t,s,z,h):
    keys,_,_,d,offset=purchased(t,s)
    x=measure(d,keys) if keys else np.zeros((len(z['ix']),0))
    q=current(t,s,z)
    train=h['memo']
    m,a=infer(train['pre'],train['truth'],train['readings'][:,offset:],z['p'].mean(0),x[:,offset:])
    delta=np.concatenate([q['moves'],m],axis=1)
    active=np.concatenate([q['active'],a],axis=1)
    assert not (active&~d['hit']).any() and not np.any(delta[~active])
    return h|dict(moves=delta,active=active,evidence=d,x=x)


if __name__=='__main__':
    ArgumentParser().parse_args();run()
