"""Second-turn answers with the first support expression held fixed.

Reuse signed response models, including the original single-search comparison. The
unseen part of a trial never decides whether two historical regressors can be shared.
"""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap
from value_atlas import (HOUSE,BOOK,POWER,LANG,DEPTH,HARMONIC,ISSUE,PRESS,bank,STAMP,softmax,rankdata,ndtri,
               sha256,expit,logit,brier,metrics)
import value_atlas
from value_assimilate import normal,residual as orthogonal
import value_assimilate

from value_witnesses import (OPTIONS,FIRST,REG,SMALL,GAP,SHARE,estimate,pairwise,class_covariance,mark as quotes,
        shared,witnesses,entries,trends)
import value_witnesses
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from itertools import permutations,combinations

from value_facets import (ROOM,NOTE,POINT,AERO,TAPE,PAPER,DATES,POINTS,NAMES,SPAN,HALF,LENS,EXTRA,TRACE,SAMPLE,
        LIMITED,MONEY,AGE,collection)
import value_facets
from value_antecedent import prepare
from value_assembly import fit as joint

from value_sense import (AREA,QUERIES,RECIPE,TRIALS,SLOTS,EXAMPLES,MIN_EVENTS,MAX_TERMS,FIRST,
          choices,statistics_,norm,identifier,selected,parse)
from value_antecedent import project as regress
import value_sense

from value_qualifier import (PANEL,INDEX,TYPED,AUTOMATIC,COMPETITORS,SPLIT,FACETS,CODES,BASE,
     SCALE,GOAL,listed,receipts,assignment,regress)
import value_qualifier

from value_subtype import (LEDGER,CELLS,SMOOTH,RISK,TOLERANCE,SCENES,METHODS,METHOD,BASIS,CHOSEN,
       adjust,measure,allowed,multiplier,couple,payout,plan,extract,mark as priced,load_,opportunity,issued)
import value_subtype

from value_counsel import (STYLE,CONDITIONS,SCOPE,QUEST,ALLOW,ROOMLOG,history_,merit,
             rewards,fee,keep,charges,permitted,scores,schedule,apply)
import value_counsel

from value_sense import tasks,term
from value_qualifier import available,ordered as prioritize,peak,response
from value_antecedent import residual as expected

from value_resubmit import (SECOND,WRITTEN,MATCHED,METHODS_,ONE,LIMITED_,COUNTER,YES,K,positive,feedback,new_words)
from value_stipulate import TRIAL as PREVIOUS
import value_resubmit,value_stipulate

INTENT='conditional'
PICKS=(*METHODS_,'skip','drop','stat','front','auto','gather','wrong_first','plain_first','reverse_first')
BALLOT=SECOND/'policies.json'
SEQUENCE=SECOND/'second_read'
GROUPS=tuple((v,BASE)for v in PICKS)+tuple((INTENT,v)for v in SPLIT[1:])


def literals(t,j,c,v):
    r=collection(t)[j];k=r['kind'];names=r['vocab']
    key_=identifier(k,c,COUNTER)
    q='plain'if v=='plain_first'else'wrong'if v=='wrong_first'else ONE
    a=positive(t,k,c,q)
    prior=selected()[t].get(key_,{}).get(ONE,())
    extra=new_words()[t].get(key_,{})
    b=extra.get(v if v in METHODS_ else INTENT,())
    if v=='skip':b=()
    elif v=='drop':b=prior
    elif v in ('stat','front'):
        scored=sorted(feedback(t,k,c),key=lambda x:x[-1])
        b=[name for name,*_,s in scored if s<-EPS][:K if v=='stat'else 1]
    elif v=='auto':
        ids=assignment(t,j,c,AUTOMATIC)[1]
        b=[names[i]for i in ids]
    elif v=='gather':b=(*prior,*b)
    elif v=='reverse_first':a,b=b,a
    # The first decision remains signed. Repeat mentions cannot serve as counterexamples.
    return tuple(available(r,a)),tuple(available(r,[w for w in b if w not in a]))


def build():
    tic=monotonic();f=BALLOT;cfg=parameters()
    if f.exists():programs();return
    assert not (OUT/'frozen.json').exists()
    records=[];policies={}
    for t in TASKS:
        raw=collection(t)
        entries_=listed(t)[0]
        policies[t]={}
        for v in PICKS:
            actions=[]
            for j,r in enumerate(entries_):
                n,c=r['j'],r['claim'];row=raw[n]
                a,b=literals(t,n,c,v)
                assert not set(a)&set(b)
                actions.append([list(a),list(b)])
                records.append(dict(task=t,rule=v,j=j,claim=c,source=n,issuer=row['issuer'],
                    support=';'.join(row['vocab'][i]for i in a),exceptions=';'.join(row['vocab'][i]for i in b)))
            policies[t][v]=actions
    publish(f,dict(cfg=cfg,programs=policies,table=table(f.with_suffix('.csv'),records),
             seconds=monotonic()-tic,utc=utc()))
    print('policies',len(records),Counter(x['rule']for x in records if x['support']and x['exceptions']))


def parameters():
    return dict(code=sha(Path(__file__)),source=sha(MATCHED),first=sha(INDEX),arms=list(PICKS),
        seed=SEED,seeds=list(SEEDS),terms=sha(Path(value_resubmit.__file__)))


@lru_cache(1)
def programs():
    m=read(BALLOT);assert m['cfg']==parameters()and m['table']==sha(BALLOT.with_suffix('.csv'))
    return m['programs']


@lru_cache(260)
def reactions(t,v,mode):
    if v in FACETS:return receipts(t,v,mode)
    r=collection(t);actions=listed(t)[0]
    return np.column_stack([value_qualifier.issued(r[act['j']],a,b,mode)
                for act,(a,b)in zip(actions,programs()[t][v],strict=True)])


def train(t,s):
    previous=load_(t,s)
    c=previous['c']
    h,z=history(t,s);ix=h['ix']
    k=len(c);result_=dict(ids=z['ids'],ix=z['ix'],c=c)
    if t not in informative():return result_
    # The same response on the fit prefix and same focus imply the same fitted sufficient statistics.
    seen={};nms=('mu','beta','count','score','truth','expected','n')
    def column(a,j,key_):return a[:,j]if key_=='mu'else a[j]
    def token(col,focus):return (int(focus),col.tobytes())
    for i,(v,mode)in enumerate(CHOSEN):
        x=receipts(t,v,mode)[ix]
        for j in range(k):
            seen.setdefault(token(x[:,j],c[j]),{key_:column(previous[key_][i],j,key_)for key_ in nms})
    known=len(seen)
    keys=[];missing={}
    for v,mode in GROUPS:
        x=reactions(t,v,mode)[ix];index=[]
        for j in range(k):
            alias=token(x[:,j],c[j])
            index.append(alias)
            if alias not in seen:missing.setdefault(alias,x[:,j])
        keys.append(index)
    if missing:
        x=np.stack(list(missing.values()),1)
        raw=measure(h,z,x,np.array([a[0]for a in missing]))
        for j,a in enumerate(missing):seen[a]={k:column(raw[k],j,k)for k in nms}
    for name in nms:
        result_[name]=np.stack([np.stack([seen[item][name]for item in row],int(name=='mu'))for row in keys])
    print(t,s,'historical expressions reused',known,'new',len(missing))
    return result_


def mark(s):return SEQUENCE/s/'complete.json'


def cfg(s):
    return dict(code=sha(Path(__file__)),initial=sha(priced(s)),plans=sha(BALLOT),
        seed=SEED,seeds=list(SEEDS),phase=s,roles=[list(u)for u in GROUPS],
        estimator=sha(Path(value_subtype.__file__)))


def learn(s):
    f=mark(s);tic=monotonic();params=cfg(s)
    if f.exists():
        for t in TASKS:prepared(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        q=f.parent/(t+'.json');p=q.with_suffix('.npz')
        if not q.exists():
            start=monotonic();results=train(t,s)
            if not p.exists():save_npz(p,**results)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k,v in results.items():np.testing.assert_equal(src[k],v)
            publish(q,dict(cfg=params,signature=sha(p),seconds=monotonic()-start,utc=utc()))
        m=read(q);assert m['cfg']==params and m['signature']==sha(p);files[t]=sha(q)
    publish(f,dict(cfg=params,files=files,seconds=monotonic()-tic,utc=utc()))


@lru_cache(21)
def prepared(t,s):
    f=mark(s);m=read(f);q=f.parent/(t+'.json');p=q.with_suffix('.npz');item=read(q)
    assert item['cfg']==m['cfg']==cfg(s)and m['files'][t]==sha(q)and item['signature']==sha(p)
    with np.load(p,allow_pickle=False)as src:d=dict(src)
    np.testing.assert_array_equal(d['ids'],state(t,s)['ids'])
    return d


@lru_cache(360)
def appraisal(t,s,v,g,rule,prior_name=BASIS):
    if v in FACETS:return opportunity(t,s,v,g,rule,prior_name)
    d=prepared(t,s);i=GROUPS.index((v,g))
    params={k:d[k][i]for k in ('mu','beta')}
    return plan(base(t,s,prior_name),d['c'],params,rule)


def answers(t,s,v,g,when='now'):
    if v in FACETS:return issued(t,s,v,g,when)
    m=load_(t,s)
    return reactions(t,v,g)[m['old'if when=='past'else'ix']]


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',choices=SCENES,nargs='+')
    a=p.parse_args();build()
    for s in a.stages:learn(s)
