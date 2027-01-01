"""Charge a public issue once per distinct forecast horizon since the preceding cutoff. Audit stale actions."""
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

ROOT=AREA/'fresh'
CACHE=ROOT/'gains'
FRAME='intervening'


def past_clock(earlier,current):
    all_times=np.concatenate([earlier,current])
    assert np.all(np.diff(all_times)>=0)
    pos=all_times.searchsorted(current,'left')-1
    assert (pos>=0).all()and np.all(all_times[pos]<current)
    return all_times[pos]


@lru_cache(21)
def mask(t,s):
    rows,a,d=receipts(t,s)
    z=state(t,s)
    all_prev=consecutive(s)
    prior=np.concatenate([state(t,stage)['times']for stage in all_prev])
    earlier=past_clock(prior,z['times'])
    issued=d['at']
    keep=d['hit']&(issued>=earlier[:,None])
    # A capped panel contains records other than its newest entry. Require the entire panel to be fresh.
    keep&=(d['span']<=z['times'][:,None]-earlier[:,None])
    assert not (keep&~d['hit']).any()
    return keep


@lru_cache(21)
def available(t,s):
    rows,keys,b=receipts(t,s)
    keep=mask(t,s)
    d={k:v.copy()for k,v in b.items()}
    for name,fill in dict(at=0,id=-1,latest=-1,bill=0,hit=False,span=np.nan,raw=np.nan,members=-1).items():
        d[name][~keep]=fill
    # No treatment can use the offline inventory size.
    d['available'][:]=0
    value_twosided.validate(t,s,d)
    return rows,keys,d


def record(t,s,method):
    old=result(FIRST_PASS,t,s);z=state(t,s)
    q=pick(old,method);origin=pick(old,BASE);request=q['request'][0]
    assert np.all(request==q['request'])
    asked=request>=0
    hit=q['observed'][0]
    count=np.zeros(len(asked),bool)
    terms=np.zeros(len(asked),int)
    pub=set()
    if np.any(asked):
        _,keys,d=receipts(t,s);ix=np.flatnonzero(hit);j=request[ix]
        np.testing.assert_array_equal(d['hit'][ix,j],np.ones(len(ix),bool))
        count[ix]=mask(t,s)[ix,j]
        terms[ix]=d['bill'][ix,j]
        pub={(keys[b][0],int(d['id'][a,b]))for a,b in zip(ix,j,strict=True)}
    older=hit&~count
    moved=q['step'].max(0)>0.
    record_=dict(task=t,method=method,n=len(hit),asked=int(asked.sum()),hit=int(hit.sum()),
       stale=int(older.sum()),publications=len(pub),units=int(terms.sum()),applied=int(moved.sum()),
       stale_applied=int((moved&older).sum()))
    if s==CLOSE:
        p=z['p'].shape[-1]
        y=training(t)[z['ix']]
        old=vote(origin['pred'],p);now=vote(q['pred'],p)
        net=(now==y).astype(int)-(old==y).astype(int)
        for k,i in (('stale',older),('new',count)):
            record_[k+'_fix']=int(np.sum(i&(net==1)));record_[k+'_harm']=int(np.sum(i&(net==-1)))
    return record_


def spec():
    return dict(alg=sha(Path(__file__)),inputs=sha(executed(TRAIN)),regular=sha(settled()),
          old=sha(snapshot(FIRST_PASS,CLOSE)),seed=SEED,seeds=list(SEEDS),rule=FRAME,
          history=sha(Path(value_teachviews.__file__)),guard=sha(Path(value_twosided.__file__)))


def marker():return CACHE/'complete.json'


def run():
    tic=monotonic();f=marker();cfg=spec()
    if f.exists():
        assert read(f)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    issues=[];files={}
    for t in TASKS:
        note=CACHE/(t+'.json');path=note.with_suffix('.npz')
        for k in (ATTEMPT,'literal',STRONG,BLIND,PLACEBO):issues.append(record(t,CLOSE,k))
        if not note.exists():
            start=monotonic()
            with patch.object(value_teachviews,'receipts',available):info=value_teachviews.train(t)
            if not path.exists():save_npz(path,**info)
            else:
                with np.load(path,allow_pickle=False)as d:
                    for key,v in info.items():np.testing.assert_array_equal(d[key],v)
            publish(note,dict(spec=cfg,sha=sha(path),utc=utc(),seconds=monotonic()-start))
        assert read(note)['spec']==cfg and read(note)['sha']==sha(path)
        files[t]=sha(note)
        print(t,issues[-5])
    publish(f,dict(spec=cfg,files=files,digest=table(f.with_suffix('.csv'),issues),utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def read_log(t):
    f=marker();b=read(f)
    note=CACHE/(t+'.json');q=note.with_suffix('.npz')
    item=read(note)
    assert b['spec']==item['spec']==spec()and b['files'][t]==sha(note)and item['sha']==sha(q)
    with np.load(q,allow_pickle=False)as d:return dict(d)


@lru_cache(49)
def mem(t,reader=READER):
    h=memory(t,reader)
    metrics=read_log(t)
    data=available(t,TRAIN)[2]
    ix=MODES.index(reader)
    result_={k:v[:,:,ix]for k,v in metrics.items()}
    return h|result_|dict(hits=data['hit'][h['example']],readings=data['raw'][h['episodes'],:,ix])


def apply(t,s,z,reader=READER):
    with patch.object(value_teachviews,'receipts',available),patch.object(value_teachviews,'memory',mem):
        row=application(t,s,z,reader)
    return row


if __name__=='__main__':ArgumentParser().parse_args();run()
