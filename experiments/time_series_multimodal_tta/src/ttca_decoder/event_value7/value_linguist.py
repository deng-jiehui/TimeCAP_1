"""Automatic lexical competition without reusing the agent's words.

The slot, service, outcome, and term counts are fixed before comparing writers.
Vocabulary, document support, and correlations use only pre-practice records.
"""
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

ZONE=OUT/'lexical_control'
INVENTORY=ZONE/'slot.json'
T0='paired'
T1='authored'
T2='revised'
WRITERS=(T0,T1,T2)
WORDS='expand'
CONCEPT='concept'
BASE='literal'
PRF='associated'
LLM='query'
METHODS=(BASE,PRF,LLM)
SOURCES=(DESK,CROWD)
CAPACITY=4096
CUTOFF=6
CLIP=1.e-9
TOP=9


def slots(t):
    cases,keys,_=topics(t,TRAIN)
    info={(r['item'],r['source']):r for r in cases}
    result_=[]
    for a,b,c,u in paired(cases):
        raw=info[u,ISSUE];expanded=info[u,FIND]
        channel=keys[a]['channel']
        assert a==raw[PLAIN]and b==expanded[PLAIN] and channel==keys[b]['channel']
        result_.append(dict(raw=int(a),expanded=int(b),side=int(c),entry=int(u),service=channel,
             anchor=raw['search'],proposal=expanded['search'],style=raw['method'],
             n=len(keys[a]['words']),m=len(keys[b]['words'])))
    return result_


def archive_counts(h,arrays):
    freq=Counter()
    for ids,terms,m,_ in arrays:
        u=m.getnnz(axis=0)
        for i in np.flatnonzero(u>0):
            x=str(terms[i])
            if good(x)and clean_terms(x)==(x,):freq[x]+=int(u[i])
    vocab=sorted((k for k,v in freq.items()if v>=CUTOFF),key=lambda k:(-freq[k],k))[:CAPACITY]
    ranked={v:j for j,v in enumerate(vocab)}
    out=np.zeros((len(h['ix']),len(vocab)))
    available=np.zeros(len(out),int)
    for ids,names,m,length in arrays:
        cols=np.array([i for i,v in enumerate(names)if v in ranked],int)
        active=np.asarray([ranked[str(names[i])]for i in cols],int)
        x=m[:,cols].toarray().astype(float)
        out[np.ix_(ids,active)]+=np.log1p(x/(1.+length[:,None]/1000.))
        available[ids]+=1
    valid=available>0
    data_=out[valid]/available[valid,None]
    tf=TfidfTransformer(norm='l2').fit_transform(csr_matrix(data_)).toarray()
    return vocab,tf,valid


def association(x,p,y,target):
    a,b,weight=matched_pairs(p,y,target)
    if not len(a):return np.zeros(x.shape[1])
    z=(x[a]-x[b])*weight[:,None]
    return z.sum(0)/np.sqrt((z*z).sum(0)+CLIP)


def topics_for(score,unit,number):
    # Use both risks and missed outcomes. Encourage diversity across proposed queries.
    rank=np.abs(score)
    similarity=np.zeros(len(rank))
    for _ in range(number):
        rating=rank*(1.-similarity.clip(0.,1.))
        order=np.argsort(-rating,kind='stable')
        j=next(int(k)for k in order if rank[k]>=0.)
        rank[j]=-1.
        proximity=unit.T@unit[:,j]
        similarity=np.maximum(similarity,proximity)
        yield j


def neighbors(words,vocab,unit,n,omit=True,seed=None):
    chosen=set(words);idx=[j for j,w_ in enumerate(vocab)if w_ in chosen]
    if not idx and seed is not None:idx=[seed]
    if not idx:return ()
    profile=unit[:,idx].mean(1)
    score=unit.T@profile
    order=np.argsort(-score,kind='stable')
    return tuple(vocab[j]for j in order if score[j]>CLIP and(not omit or vocab[j]not in chosen))[:n]


@lru_cache(14)
def ingredients(t):
    h,cut=value_specimens.selection(t)
    assert h['end'].max()<cut and not np.isin(h['ix'],state(t,TRAIN)['ix'][training_log(t)['example']]).any()
    by_service=defaultdict(list)
    for source,idx,terms,x,length in experiences(t,h):
        family=CROWD if source==PANEL else DESK
        by_service[family].append((idx,terms,x,length))
    return h,by_service


def construct(t):
    ready=slots(t)
    if not ready:return [],{}
    h,arrays=ingredients(t)
    sizes={}
    for service in SOURCES:
        block=[q for q in ready if q['service']==service]
        if not block:continue
        assert service in arrays
        vocab,x,use=archive_counts(h,arrays[service])
        unit=x/np.maximum(np.sqrt((x*x).sum(0)),CLIP)
        sizes[service]=[int(use.sum()),len(vocab)]
        for c in sorted({q['side']for q in block}):
            group=[q for q in block if q['side']==c]
            w_=association(x,h['p'][use],h['y'][use],c)
            for q,j in zip(group,topics_for(w_,unit,len(group)),strict=True):
                root=[vocab[j]]
                auto=root+list(neighbors(root,vocab,unit,q['n']-1))
                expand=neighbors(auto,vocab,unit,q['m'])
                guided=neighbors(clean_terms(q['anchor']),vocab,unit,q['m'])
                nearby=neighbors(root,vocab,unit,TOP)
                q.update(seed=vocab[j],direction=float(w_[j]),nearby=list(nearby),unassisted=auto,
                     alternative=list(expand),associated=list(guided))
    return ready,sizes


def setup():
    return dict(code=sha(Path(__file__)),prior=sha(payoff()),practice=sha(searched(TRAIN)),service=sha(STREAM),
        articles=sha(ARCHIVE),stability=sha(STAMP),width=CAPACITY,frequency=CUTOFF,
        seed=SEED,seeds=list(SEEDS),input=sha(SETUP),deps=[sha(Path(x.__file__))for x in
        (value_specimens,value_topicviews,value_briefing,value_assimilate)])


def prepare():
    tic=monotonic();cfg=setup()
    if INVENTORY.exists():assert read(INVENTORY)['spec']==cfg;return
    tasks={};size={}
    for t in TASKS:
        tasks[t],size[t]=construct(t)
        group=[a for a in tasks[t]if a['service']in SOURCES]
        print(utc(),t,len(group),size[t],sum(not a['associated']for a in group),
              sum(a['m']!=len(a['alternative'])for a in group),round(monotonic()-tic,2),flush=True)
    publish(INVENTORY,dict(spec=cfg,tasks=tasks,sizes=size,utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def offers(t):
    a=read(INVENTORY);assert a['spec']==setup()
    return a['tasks'][t]


if __name__=='__main__':
    ArgumentParser().parse_args();prepare()
