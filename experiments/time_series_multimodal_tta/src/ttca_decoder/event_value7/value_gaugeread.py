"""Find a focal object and a distinct comparison for one event and read their forecast probabilities.

The focal residual is conditioned both on the current benchmark forecast and on the comparator.
The comparator itself is measured simultaneously. No independence or causal identification is assumed.
"""
from value_gaugeask import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,H,MINUTE,write_file,
    SPEC,WEATHER,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,aligned,stop,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,
    note,model,query,statements,order,combinations,permutations,pair,infer,trial_readings,evaluate_actions,ask_price,
    weights,value,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,BOTH,reserve_force,TOP,probe,seen,
    history,features,path,feed,numeric,sync,expit)
from value_casebook import CONTRACT,frequency
import value_witnessmodel,value_witnesssync,value_witnessask,value_actionloss,value_casereturn
import value_casebooks,value_casequestions,value_incrementask,value_casebook,value_countertest,value_trials
from value_gaugetape import ROOT,VAULT,MONITORS,PAIRS,marker,asset,monitor
import value_gaugetape
from value_gaugeask import (DRAFT,SENT,ROUTES,TAG,OBSERVED,BASIC,PLAIN,TASK,EXACT,question,
      compose,queries,strings,encode,canon,ranking,resolve,index,initial)
import value_gaugeask
from value_actionloss import control,normal,shift,fit_step
import value_assimilate

RESIDUAL='conditional'
FOCUS='focal'
REFERENCE='comparison'
AVERAGED='average'
SUBTRACT='subtract'
BEFORE='reference_only'
MOVES=(RESIDUAL,FOCUS,REFERENCE,AVERAGED,SUBTRACT,MISPAIRED,AVERAGE)
CHUNK=96


def key(event,x,y):
    a,b=tuple(map(int,x)),tuple(map(int,y))
    assert len(a)==len(b)==len(set(a)) and len(a)>=2 and set(a)==set(b)
    assert min(a)>=0 and event>=0
    return int(event),a,b


def case(d):
    if not d or d['blocked']:return None
    return key(d['event'],d['focus'],d['reference'])


def ranked(d,i):
    vals=[int(i),*(int(v)for v in d if v!=i)]
    assert len(vals)==len(d)
    return tuple(vals)


def canonical(t,j,x,y):
    assert x!=y
    u=scope(t)
    return key(j,ranked(u,x),ranked(u,y))


def executable(t,p):
    # An actual action is a topic plus two ordered searches. The best available distinct result of
    # each search is returned in focal-first order. A returned neighbor is logged as a substitution.
    q=case(p)
    if q is None:return None
    assert set(q[1])==set(scope(t))
    return q


def slice_rows(n):
    for j in range(0,n,CHUNK):yield slice(j,min(j+CHUNK,n))


def first_valid(flag,rank):
    x=rank[None,:,:]
    ok=np.take_along_axis(flag,x,axis=2)
    idx=ok.argmax(2)
    chosen=rank[np.arange(len(rank))[None],idx]
    return np.where(ok.any(2),chosen,-1)


def match_support(available,a,b):
    # Both positions of a successful matched query must have a supported forecast.
    first=first_valid(available,a)
    remaining=available&(np.arange(available.shape[2])[None,None,:]!=first[:,:,None])
    second=first_valid(remaining,b)
    found=(first>=0)&(second>=0)
    return np.where(found,first,-1),np.where(found,second,-1)


def readings(t,menu,ix,include=AXES):
    c=calendar(t);z=catalog(c);p=monitor(c)
    u=aligned(t,ix);i=np.maximum(u,0)
    before=data(t)['times'][ix];n=len(u);m=len(menu)
    assert np.all(z['time'][i[u>=0]]==before[u>=0])
    ordered=set(scope(t))
    assert all(len(m1)==len(m2)==len(ordered)and set(m1)==set(m2)==ordered for v,m1,m2 in menu)
    d={k:np.full((n,m,PAIRS),np.nan)for k in include}
    d.update(focal=np.full((n,m),-1,int),reference=np.full((n,m),-1,int),
             bill=np.zeros((n,m),int),latest=np.zeros((n,m),int),clean=np.zeros((n,m),bool))
    eligible_=np.isfinite(p[TRAINED][i])
    for sl in slice_rows(m):
        pack=menu[sl];j=np.array([v[0]for v in pack],int)
        a,b=(np.asarray([v[k]for v in pack],int)for k in (1,2))
        usable=eligible_[:,:,j].transpose(0,2,1)&(u>=0)[:,None,None]
        first,second=match_support(usable,a,b);ok=first>=0
        assert np.array_equal(ok,second>=0)and not np.any(ok&(first==second))
        d['focal'][:,sl]=first;d['reference'][:,sl]=second
        d['clean'][:,sl]=ok&(first==a[:,0])&(second==b[:,0])
        costs=[];when=[]
        for role,e in enumerate((first,second)):
            lookup=(i[:,None],e)
            costs.append(np.where(ok,p['charge'][lookup],0))
            when.append(np.where(ok,p['when'][lookup],0))
            for name in include:
                d[name][:,sl,role]=np.where(ok,p[name][(*lookup,j[None])],np.nan)
        assert np.array_equal(*costs)
        d['bill'][:,sl]=sum(costs)
        d['latest'][:,sl]=np.where(ok,np.maximum(np.maximum(*when),p['through'][i,None]),0)
    assert np.all(d['latest']<before[:,None])
    for k in include:
        assert np.all(np.isfinite(d[k])==(d['bill']>0)[:,:,None])
    return d


def forecast(train,y,cards,apply,fresh,versions=MOVES):
    n=len(train);m=cards[TRAINED].shape[1]
    assert m
    out={}
    def components(key):
        q=[]
        for role in range(PAIRS):
            rank,ok=normal(cards[key][:,:,role],fresh[key][:,:,role])
            u=control(train,apply,rank,ok)
            q.append((u,ok))
        return q
    def delta(x,ok):
        beta=fit_step(train,x[:n],y)
        update=shift(x[n:],beta)
        update=update/np.maximum(1.,np.max(np.abs(update),axis=-1,keepdims=True)/MAXIMUM)
        assert not np.any(update[~ok[n:]])
        return update,ok[n:]
    def conditional(x,a,b,c):
        joint=a&c
        w=(x[:n]*b[:n]*joint[:n]).sum(0)/((b[:n]**2*joint[:n]).sum(0)+RIDGE)
        # If the reference is constant, it has no explanatory weight. No focal signal means no change.
        u=np.where(a,x-w*b,0.)
        return delta(u,a)
    for origin,version in zip(AXES,(RESIDUAL,MISPAIRED,AVERAGE)):
        if origin!=TRAINED and version not in versions:continue
        (x,a),(b,c)=components(origin)
        if version in versions:out[version]=conditional(x,a,b,c)
        if origin==TRAINED:
            if FOCUS in versions:out[FOCUS]=delta(x,a)
            if REFERENCE in versions:out[REFERENCE]=delta(b,c)
            for kind,sign in ((SUBTRACT,-1.),(AVERAGED,1.)):
                if kind in versions:
                    out[kind]=delta(np.where(a&c,(x+sign*b)/np.sqrt(2.),0.),a&c)
    assert set(versions)==set(out)
    return out


def split(x,index):return {k:v[index]for k,v in x.items()if k in AXES}


def batches_(z,readings_,phase,versions):
    p=z['p'].mean(0);events=[]
    for history_,i in batches(z):
        if z['phase'][i[0]]!=phase:continue
        through=int(z['end'][history_].max())
        assert through<z['times'][i].min()and np.all(z['phase'][i]==phase)
        stage=forecast(p[history_],z['y'][history_],split(readings_,history_),p[i],split(readings_,i),versions)
        events.append((i,through,stage))
    results={}
    for label in versions:
        rows=[]
        for i,through,step in events:
            correction,known=step[label]
            q=subset_(z,i)
            rows.append(pay(q,correction)|dict(index=i,ids=q['ids'],shift=correction,
                    through=np.full(len(i),through),hit=known))
        d={k:np.concatenate([x[k]for x in rows])for k in rows[0]}
        assert np.all(d['through']<z['times'][d['index']])
        results[label]=d
    return results
