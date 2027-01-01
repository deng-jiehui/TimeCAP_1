"""Logged feedback for each earlier answer, on its original decision date. No loss duplicated at fit time.

The index of possible hits is private to the simulator. A caller outside the reader only gets the
requested cell, the training reward history or an aggregate count. Never the live alternatives.
"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY,CACHE)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_purchasestudy import TRIAL as STUDY
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_invoice import TRIAL as PAIR,ROOTPAY,TESTS,FACTOR,STRONG
from value_topicviews import (ALL,USUAL,DESK,CROWD,DIGITS,PLAIN,load as topics,mark as searched,press,
                panel,stemming,match,open_terms)
from value_streamtext import verify as word_index,MARK as INDEX
from value_speechbank import articles,SIGN as RELEASES,signature
from value_forumposts import connection
from value_skills import logits
from scipy.special import softmax
from itertools import combinations,chain,product
from hashlib import sha256
import csv,re,json
import value_assimilate,value_trials,value_invoice,value_topicviews,value_streamtext,value_actionloss
from value_exposure import (profile,identify,context,action,EQUAL,DIRECT,CELLS,LOCK as WITNESSES)
from value_leadjudge import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,MODEL_CACHE)
import value_exposure,value_leadjudge
from datetime import datetime,timezone
from value_samecopy import (ROOT,WIDTH,load as archive,manifest,signed,survey,ANGLE,TEXT,EMBARGO,FIT)
from value_pairs import align,reference as interval,save_summary,REPS,BLOCKS,time_blocks,evaluator,CLOCK
from value_data import matrices
from value_factorials import comparisons
import value_samecopy,value_pairs,value_factorials
from value_actionloss import partitions,control
from value_pagefit import gain as regression
from value_speechbank import BLOCK as STOPWORDS
import value_pagefit
from value_commonread import (AGE,WORDS,LEARNED,SEMANTIC,FULL,SOFT,RESIDUAL,BASIC,NEURAL,NAMES,
     PENALTY,SMALL,NEUTRAL,PLAN,approval,prior_log,propose,label)
import value_commonread
from value_samecopy import public as collect,social as comments,HIDDEN as PRIVATE
from value_precursor import vi,storage,Vectors,META,DB
from value_index import signature as vec_sig
from value_exposure import LOCK as FORENSIC
import value_index,value_precursor
from value_copyspace import (vectors,bound as embedded,stamp as index_map,SHORT,LONG,
           narrow,wide,unpack,FEATURES,eligible)
import value_copyspace
from value_corpusfit import (MEAN,SAMPLED,BOTH as SCHEMAS,CENTER,MINIMUM,aggregate,samples,
    isolate,score,learn,audit)
from value_purchases import (plans,paired,weights,value,schedule,act,RAW,WRITTEN,BETTER,SEPARATE,
      AUTO,DYNAMIC,COLD,DIRECT as TAUGHT,OLDER as COLD_DRAFT,ENOUGH,POST,FREE,SHUFFLED)
import value_corpusfit,value_purchases

HOME=ROOT/'action_value'
SCHEMA=MEAN
STAGES=(TRAIN,*PHASES)
LEGAL=(DESK,CROWD)


def note(s):return HOME/s/'complete.json'


def config(s):
    return dict(read=sha(embedded(s,LONG)),training=sha(embedded(TRAIN,LONG)),seed=SEED,seeds=list(SEEDS),
      support=sha(STAMP),forecast=sha(SETUP),history=sha(payoff()),code=sha(Path(__file__)),phase=s,
      initial=sha(snapshot(STUDY,s))if s!=TRAIN else '',schema=SCHEMA,
      ops=[sha(Path(v.__file__))for v in (value_actionloss,value_copyspace,value_corpusfit,value_assimilate)],
      batch=UNIT,maximum=MAXIMUM,ridge=PENALTY,method='shared response on the historical mean of unique texts')


def records(t,s,z):
    d=unpack(s);meta=d['lines'][t]
    assert len(z['ids'])==meta['n'] and digest(z['ids'].tolist())==meta['uid']
    v=wide(s);items=d['items']
    h=context(t,s);questions=h['keys'];e=h['material']
    parts={key:defaultdict(list)for key in LEGAL}
    y=np.zeros((len(z['ix']),len(questions)),bool)
    code=np.full_like(y,-1,int);unique={}
    for i,j,k in meta['rows']:
        rec=items[k];stream=rec['channel']
        assert eligible(questions[j])and stream==questions[j]['channel']and e['hit'][i,j]
        assert len(rec['ids'])==int(e['bill'][i,j]) and e['at'][i,j]<z['times'][i]
        if k not in v:continue
        y[i,j]=True
        h_=sha256(v[k].tobytes()).hexdigest()
        distinct=unique.setdefault((stream,h_),len(unique))
        code[i,j]=distinct
        parts[stream][i].append((j,k))
    return parts,code,y,e


def reply(phase,t,z,a,b,parts,v,code,u,chosen,info):
    c=controls(z)
    for stream in LEGAL:
        pairs=[(i,j,key)for i in b for j,key in parts[stream].get(i,[])]
        if not pairs:continue
        source=samples(t,stream,SCHEMA)
        cut=int(z['times'][b[0]])
        fit=learn(source,a,cut)
        if fit is None:continue
        issues={}
        for i,j,key in pairs:
            candidate=int(code[i,j])
            issues.setdefault((int(i),candidate),key)
        items=list(issues)
        m=np.stack([v[issues[k]]for k in items]).astype(float)
        dates=np.array([i for i,k in items])
        delta=score(fit,m,c[dates],u.shape[-1])
        allowed={k:r for r,k in enumerate(items)}
        for i,j,_ in pairs:
            u[i,j]=delta[allowed[int(i),int(code[i,j])]]
            chosen[i,j]=True
        stop=int(source['z']['end'][a].max())
        assert stop<cut
        info.append(dict(service=stream,phase=phase,start=cut,settled=stop,n=int(len(a)),predicted=len(b),
               entries=len(pairs),signals=len(issues),distinct_episodes=len(set(int(i)for i in dates))))


def build(t,s):
    z=state(t,s)if s==TRAIN else origin(t,s,PRIMARY)
    n=len(z['times']);k=z['p'].shape[-1]
    rows,code,ok,obs=records(t,s,z)
    u=np.zeros((*ok.shape,k));chosen=np.zeros_like(ok)
    source=training_log(t)
    ix=source['episodes'];out=[];history_=[]
    if s==TRAIN:
        for a,b in partitions(z,ix):
            reply(s,t,z,a,b,rows,wide(s),code,u,chosen,history_)
            out.extend(b)
        ids=np.asarray(out,int)
        np.testing.assert_equal(ids,source['example'])
    else:
        ids=np.arange(n)
        reply(s,t,z,ix,ids,rows,wide(s),code,u,chosen,history_)
    assert np.all(~chosen|ok)and not np.any(u[~chosen])and np.max(abs(u),initial=0.)<=MAXIMUM+EPSILON
    if t not in informative():assert ok.shape[1]==0
    d=dict(ix=ids,ids=z['ids'][ids],time=z['times'][ids],end=z['end'][ids],
      prob=z['p'][:,ids].mean(0),hit=ok[ids],raw=code[ids],active=chosen[ids],delta=u[ids],
      cost=obs['bill'][ids],route=obs['at'][ids])
    if s==TRAIN:
        if ok.shape[1]:
            y=np.full(n,-1,int);y[ix]=source['truth']
            gain,net=evaluate(z,ids,u[ids],y)
        else:gain=net=np.zeros((len(ids),0))
        d.update(brier=gain,net=net)
    return d,history_


def run(s):
    tick=monotonic();cfg=config(s);end=note(s)
    if end.exists():
        for t in TASKS:load(t,s)
        return
    assert not(OUT/'frozen.json').exists()
    parts={}
    for t in TASKS:
        m=end.parent/(t+'.json');f=m.with_suffix('.npz')
        if not m.exists():
            start=monotonic();d,r=build(t,s)
            if f.exists():
                with np.load(f,allow_pickle=False)as previous_:
                    for k,y in d.items():np.testing.assert_array_equal(y,previous_[k])
            else:save_npz(f,**d)
            active=d['active']
            positive=int(((d['brier'].sum(0)>0.)&(d['net'].sum(0)>=0.)).sum())if s==TRAIN else None
            publish(m,dict(spec=cfg,digest=sha(f),folds=r,n=len(active),opportunities=int(active.sum()),
                forward_positive=positive,seconds=monotonic()-start,utc=utc()))
        assert read(m)['spec']==cfg and read(m)['digest']==sha(f)
        parts[t]=sha(m)
        record=read(m)
        print(utc(),t,s,record['opportunities'],record['forward_positive'],round(monotonic()-tick,2),flush=True)
    publish(end,dict(spec=cfg,files=parts,seconds=monotonic()-tick,utc=utc()))


@lru_cache(21)
def load(t,s):
    e=note(s);m=e.parent/(t+'.json');f=m.with_suffix('.npz')
    a=read(e)
    assert a['spec']==config(s) and a['files'][t]==sha(m) and read(m)['digest']==sha(f)
    with np.load(f,allow_pickle=False)as v:d=dict(v)
    assert ('net'in d)==(s==TRAIN)
    return d


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    for s in p.parse_args().stages:run(s)
