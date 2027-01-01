"""Executable contrasts. Protect distinct hypotheses when near misses coexist with direct support."""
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

PANEL=ROOM/'responses'
INDEX=PANEL/'verified.json'
TYPED='taught'
AUTOMATIC='global'
COMPETITORS=('global','local','single','all','simple','frequency')
SPLIT=('separate','trigger','duration','strict','affirm','contrast','combined','inverted','coarse')
FACETS=(*TRIALS,*COMPETITORS)
CODES=('none','weak','strong','alternative','marked alternative','both')
BASE='separate'
SCALE=.5
GOAL='global'


def available(row,words):
    return [i for i,w in enumerate(row['vocab'])if w in words]


def ordered(weights,size=MAX_TERMS):
    return [int(i)for i in np.argsort(-weights,kind='stable')[:size]if weights[i]>EPS]


def automated(t,r,c,v):
    words,score,n,_,_=statistics_(t)[r['kind']]
    x=score[np.array([words.index(w)for w in r['vocab']]),c]
    names=r['vocab']
    if v=='simple':
        tokens=set(re.findall('[a-z]{3,}',(SPEC[t]['question']+' '+SPEC[t]['classes'][c]).lower()))
        x=np.array([len(tokens&set(re.findall('[a-z]{3,}',a.lower())))for a in names],float)
    if v in ('local','frequency'):
        h=earlier(t);z=r['current_peak'][h['ix']]
        _,stats_=prepare(z,h['context'],h['p'],h['y'])
        x=stats_[:,c]if v=='local'else (z>0.).sum(0)
    if v=='all':return list(range(len(names))),[]
    m=1 if v=='single'else MAX_TERMS
    return ordered(x,m),ordered(-x,m)


@lru_cache(7)
def earlier(t):return history(t,FIRST)[0]


@lru_cache(4096)
def assignment(t,j,c,v):
    r=collection(t)[j]
    if v in TRIALS:
        d=selected()[t]
        a,b=(available(r,d.get(identifier(r['kind'],c,q),{}).get(v,[]))for q in SLOTS)
    else:a,b=automated(t,r,c,v)
    # A phrase included on both sides does not identify either outcome.
    return tuple(i for i in a if i not in b),tuple(i for i in b if i not in a)


def peak(x,ids):
    if not ids:return np.where(np.isfinite(x).any(1),0.,np.nan)
    d=x[:,ids];observed=np.isfinite(d)
    u=np.max(np.where(observed,d,0.),axis=1)
    # Never transform incomplete coverage to a verified absence.
    return np.where((u>0.)|observed.all(1),u,np.nan)


def response(a,b,q='separate'):
    assert a.shape==b.shape
    seen=np.isfinite(a)&np.isfinite(b)
    if q=='affirm':b=np.zeros_like(b);seen=np.isfinite(a)
    elif q=='combined':a=np.maximum(a,b);b=np.zeros_like(b)
    elif q=='inverted':a,b=b,a
    elif q=='contrast':a,b=np.maximum(0.,a-b),np.maximum(0.,b-a)
    elif q not in SPLIT:raise ValueError(q)
    direct=a>0.;other=b>0.
    high=(a>SCALE)&(q!='trigger')
    strong=(b>SCALE)&(q!='trigger')
    return np.where(seen,np.select([direct&other,direct,other],[5,1+high,3+strong],0),-1).astype(np.int8)


def issued(r,pos,neg,mode):
    layer='target'if mode=='strict'else'current'
    x=r[layer+('_length'if mode=='duration'else'_peak')]
    if mode=='coarse':
        a=r[layer+'_gain'];b=np.zeros_like(a)
    elif not pos and not neg:return np.full(len(x),-1,np.int8)
    else:a,b=peak(x,pos),peak(x,neg)
    codes=response(a,b,mode)
    assert np.all(codes[r['at']==0]==-1)
    return codes


def compile_(t):
    k=len(SPEC[t]['classes']);raw=collection(t);n=len(data(t)['ids'])
    theories=[];arms=[];summary=[]
    assert raw
    h=earlier(t)
    for j,r in enumerate(raw):
        for c in range(k):
            paths=[];traces=[]
            for v in FACETS:
                pos,neg=assignment(t,j,c,v)
                card=np.stack([issued(r,pos,neg,g)for g in SPLIT])
                trace=dict(support=[r['vocab'][i]for i in pos],exceptions=[r['vocab'][i]for i in neg])
                paths.append(card);traces.append(trace)
                training_=card[0,h['ix']]
                summary.append(dict(task=t,j=j,kind=r['kind'],issuer=r['issuer'],claim=c,writer=v,
                  direct=';'.join(trace['support']),counter=';'.join(trace['exceptions']),
                  records=int((training_>=0).sum()),**{k:int((training_==l).sum())for l,k in enumerate(CODES)}))
            theories.append(dict(j=j,claim=c,records=traces,kind=r['kind'],issuer=r['issuer'],cost=r['cost']))
            arms.append(np.stack(paths))
    data_=np.stack(arms,-1)
    assert data_.shape==(len(FACETS),len(SPLIT),n,len(arms))
    return theories,dict(codes=data_,ids=data(t)['ids']),summary


def cfg():
    return dict(code=sha(Path(__file__)),vocab=sha(RECIPE),issuer=sha(NOTE),scale=SCALE,codes=list(CODES),
         writers=list(FACETS),editions=list(SPLIT),question=sha(Path(value_sense.__file__)),
         preflight=sha(STAMP),seed=SEED,seeds=list(SEEDS))


def build():
    f=INDEX;spec=cfg();tic=monotonic()
    if f.exists():
        for t in TASKS:listed(t)
        return
    assert not (OUT/'frozen.json').exists()
    files={};rows=[]
    for t in TASKS:
        note=f.parent/(t+'.json');p=note.with_suffix('.npz')
        if not note.exists():
            a=monotonic();meta,pack,text=compile_(t)
            if not p.exists():save_npz(p,**pack)
            else:
                with np.load(p,allow_pickle=False)as src:
                    for k,v in pack.items():np.testing.assert_equal(src[k],v)
            publish(note,dict(cfg=spec,meta=meta,text=text,output=sha(p),utc=utc(),seconds=monotonic()-a))
        d=read(note);assert d['cfg']==spec and d['output']==sha(p)
        files[t]=sha(note);rows+=d['text']
        print(t,len(d['meta']),round(monotonic()-tic,1))
    publish(f,dict(cfg=spec,files=files,ledger=table(f.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def listed(t):
    root=read(INDEX);q=INDEX.parent/(t+'.json');p=q.with_suffix('.npz')
    m=read(q);assert m['cfg']==root['cfg']==cfg()and root['files'][t]==sha(q)and m['output']==sha(p)
    with np.load(p,allow_pickle=False)as f:
        np.testing.assert_array_equal(f['ids'],data(t)['ids'])
        return m['meta'],f['codes']


def receipts(t,v,mode=BASE):return listed(t)[1][FACETS.index(v),SPLIT.index(mode)]


if __name__=='__main__':ArgumentParser().parse_args();build()
