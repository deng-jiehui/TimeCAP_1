"""Estimate the usefulness of a question from later, strictly sequential answers after its design date."""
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

TRACE=AREA/'signals'
READER=MODES[0]
POSSIBLE=(READER,*MODES[1:])
UNIVERSE=(*PHASES,)


def data_for(t,s,reader):
    keys,roles,db=receipts(t,s)
    return db['raw'][:,:,MODES.index(reader)]


def mark():return TRACE/'complete.json'


def spec():
    return dict(seed=SEED,seeds=list(SEEDS),readers=list(POSSIBLE),unit=UNIT,max_shift=MAXIMUM,
        old=sha(payoff()),inputs=sha(executed(TRAIN)),program=sha(Path(__file__)),config=sha(PROOF),
        code=[sha(Path(v.__file__))for v in (value_twosided,value_actionloss)])


def train(t):
    z=state(t,TRAIN);ref=training_log(t)
    r,a,d=receipts(t,TRAIN);eligible=ref['episodes'];q=priors()[t]
    assert not q['negative']or len(a)==0
    if not q['negative']:
        assert q['settled']<q['start']==int(ref['clock'].min())
    raw=d['raw'][eligible].reshape(len(eligible),-1)
    y=np.full(len(z['times']),-1,int)
    y[eligible]=ref['truth'];p=z['p'].mean(0)
    assert np.all(np.isfinite(p))
    rows=[]
    for old,dates in partitions(z,eligible):
        assert (z['end'][old]<z['times'][dates].min()).all()
        assert np.array_equal(old,eligible[old])
        delta,active=infer(p[old],y[old],raw[old],p[dates],raw[dates])
        if delta.shape[1]:
            gain,net=evaluate(z,dates,delta,y)
        else:gain=net=np.zeros(active.shape)
        rows.append(dict(delta=delta,active=active,brier=gain,net=net,idx=dates))
    x={k:np.concatenate([v[k]for v in rows])for k in rows[0]}
    np.testing.assert_array_equal(x.pop('idx'),ref['example'])
    return {k:v.reshape(len(v),len(a),len(MODES),*v.shape[2:])for k,v in x.items()}


def run():
    f=mark();cfg=spec();log={};tic=monotonic()
    if f.is_file():
        assert read(f)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    for t in TASKS:
        path=TRACE/(t+'.json');q=path.with_suffix('.npz')
        if not path.is_file():
            start=monotonic();stats_=train(t)
            if not q.exists():save_npz(q,**stats_)
            else:
                with np.load(q,allow_pickle=False)as c:
                    for k,v in stats_.items():np.testing.assert_array_equal(c[k],v)
            n,a,_=stats_['net'].shape
            gains=stats_['brier'].sum(0)
            both=(gains>EPSILON)&(stats_['net'].sum(0)>EPSILON)
            publish(path,dict(spec=cfg,sha=sha(q),n=n,actions=a,both=both.sum(0).tolist(),
                positive=(gains>EPSILON).sum(0).tolist(),utc=utc(),seconds=monotonic()-start))
        info=read(path)
        assert info['spec']==cfg and sha(q)==info['sha']
        log[t]=sha(path)
        print(utc(),t,info['n'],info['actions'],info['both'],round(monotonic()-tic,1))
    publish(f,dict(spec=cfg,hashes=log,utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def validated(t):
    q=TRACE/(t+'.npz');path=q.with_suffix('.json')
    stamp=read(mark());r=read(path)
    assert sha(path)==stamp['hashes'][t]and r['spec']==stamp['spec']==spec()and sha(q)==r['sha']
    with np.load(q,allow_pickle=False)as d:return dict(d)


@lru_cache(56)
def memory(t,reader=READER):
    ref=training_log(t)
    older=validated(t);m=MODES.index(reader)
    cases,roles,d=receipts(t,TRAIN)
    x=d['raw'][ref['episodes'],:,m]
    hits=d['hit'][ref['example']]
    detail={k:v[:,:,m]for k,v in older.items()}
    assert np.all(~detail['active']|hits)
    return ref|dict(readings=x,hits=hits)|detail


def application(t,s,z,reader=READER):
    memo=memory(t,reader)
    cases,keys,d=receipts(t,s)
    assert memo['settled'].max()<z['times'].min()
    assert s in UNIVERSE and arms(t)==(cases,keys)
    x=data_for(t,s,reader);p=z['p'].mean(0)
    delta,active=infer(memo['pre'],memo['truth'],memo['readings'],p,x)
    previous_=np.r_[memo['dates'],z['times']]
    assert np.all(np.diff(previous_)>=0)
    delayed=previous_.searchsorted(z['times'],'left')-1
    assert np.all(previous_[delayed]<z['times'])
    prior=np.vstack((memo['readings'],x))[delayed]
    was,_=infer(memo['pre'],memo['truth'],memo['readings'],p,prior)
    assert np.all(~active|d['hit']) and np.all(delta[~active]==0.)
    return dict(cases=cases,keys=keys,evidence=d,memo=memo,moves=delta,delayed=was,active=active)


if __name__=='__main__':ArgumentParser().parse_args();run()
