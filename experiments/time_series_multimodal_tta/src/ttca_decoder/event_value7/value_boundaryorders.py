"""Commit to no search, one explicit observation or a matched statistical bid before returning any value."""
from value_boundaryfeedback import (SEED,SEEDS,TASKS,SPEC,SETUP,OUT,np,sha,read,Path,publish,table,utc,DAY,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,data,save_npz,informative,ROOT,state,
    MAXLEN,OBSERVER,REFERENCE,CLOCKS,PHASES,EARLY,TRAIN,CLOSE,FITSTAGES,PRIOR,PRIMARY,CLOUD,ROUTES,base,
    MAXIMUM,TOL,EPSILON,ENOUGH,UNIT,REGULARIZATION,cutoff,start,result,note,INDEPENDENT,COMBINED,UNIQUE,
    TITLE,training,stats,vote,moved,posterior,coefficient,passage,score,correct,bids,possible,FIX,PURCHASE,
    weights,value,signature,normalize,query,storage,vi,META,CONTRACT,frequency,fixed,AREA,INDEX,registry,
    marker,vectors,matrix,locations,assignments,book,history,slice_,disclosed,VERSIONS,write,
    SYSTEM,REVISION,LIMIT,request,clean,verify,READY,IDLE,embed,embeddings,receipt,FIRST,WORDS,STEPS,
    FRONT,DISPLAY,EXTRACT,REFORM,FACTUAL,HIDDEN,BACKWARD,decode,current,opportunity,history_costs,spread,
    samples,evidence,context,series,folder,file,examples,rephrase,initial,merge,text,label,lexicon,
    POINTS,VERTICAL,issued,bound,SECOND,OUTCOMES,FRESH,TERMS,REPLAY,SHARDS,dest,learn,handle,certificate2,decisions)
from value_boundaryask import metadata
import value_boundaryfeedback,value_boundaryterms,value_boundaryunits

TRIAL='boundaryreader'
ROOT2=AREA/'orders'
DAILY=(FIRST,*OUTCOMES)
NAMES=tuple(k+v for k in DAILY for v in ('',WORDS))
MAIN=FACTUAL+WORDS
AUTO='automatic'
MATCH='matched'
FALLBACK='replace_stop'
RAW='remove_cost'
FORCE='remove_check'
ORIGINAL='if_initial'
UNCAPPED='maximum'
HARD='unanimous'
TOGETHER='common_'
ALWAYS='full_'
ACCEPT='policy_'
ANCHOR='strict_'
TWO=(MAIN,FACTUAL,FIRST+WORDS,FIRST)
CALENDARS=(ACCEPT,TOGETHER)
BASELINE=ANCHOR+ACCEPT+MAIN


def bid(score,raw):
    n=len(score)
    if score.shape[1]==0:return np.full(n,-1,int),np.zeros(n,bool)
    positive=score.max(1)>0.
    return np.where(positive,score.argmax(1),raw.argmax(1)),positive


def amounts(h):
    # After seeing a response, estimate its usable fraction for each direction. No current labels.
    if not h:return np.empty((0,2))
    result_=[]
    for j in (-1,1):
        a=h['active']&(h['sign']==j)
        gain=(h['numerator']*a).sum(0);cost=(h['denominator']*a).sum(0)
        result_.append(np.where((a.sum(0)>=ENOUGH)&(cost>TOL),
                        np.clip(gain/np.maximum(cost,TOL),0.,1.),0.))
    return np.stack(result_,axis=-1)


def prompts(t,s):
    left,right=bound(s)[t],decisions(s)[t]
    assert set(left)==set(right)==set(learn(s)[t])
    return {int(i):left[i]|right[i]for i in left}


def assemble(allowed,queries,score,raw):
    n=len(allowed)
    assert len(queries)==int(allowed.sum())and set(queries)==set(np.flatnonzero(allowed))
    assert score.shape==raw.shape and len(score)==n
    top,pays=bid(score,raw)
    ops={};log=[];claimed={};offered={};paused={};verified={}
    for k in NAMES:
        j=np.full(n,-1,int);ok=np.zeros(n,bool);pause=ok.copy();strong=ok.copy();afford=ok.copy()
        for i,r in queries.items():
            u=r[k]
            assert (u['status']==READY)==(u['term']>=0)
            j[i]=u['term'];pause[i]=u['status']==IDLE;ok[i]=u['yes'];strong[i]=u['hard']
            if j[i]>=0:afford[i]=score[i,j[i]]>0.
            log.append(dict(position=i,arm=k,attempted=j[i]>=0,paused=pause[i],action=u['action'],
                  status=u['status'],accepted=ok[i],direct=strong[i],term=int(j[i]),cause=u['reason'],
                  valuable=afford[i],scheduled=bool(afford[i]and ok[i])))
        assert np.all(~ok|(j>=0))and np.all(~strong|ok)
        ops[ACCEPT+k]=np.where(ok&afford,j,-1)
        offered[k]=j;claimed[k]=np.where(ok,j,-1);paused[k]=pause;verified[k]=strong
    # Never filter by a returned value or actual hit. Common opportunities are fixed from the words alone.
    # A rejected field here uses up a slot but no signal. Count this separately from a physical retrieval.
    shared=np.logical_and.reduce([offered[k]>=0 for k in TWO])
    for k in TWO:ops[TOGETHER+k]=np.where(shared,claimed[k],-1)
    ask=ops[ACCEPT+MAIN]>=0
    ops[AUTO]=np.where(allowed&pays,top,-1)
    ops[MATCH]=np.where(ask,top,-1)
    ops[UNCAPPED]=np.where(allowed,top,-1)
    ops[RAW]=claimed[MAIN]
    ops[FORCE]=offered[MAIN]
    ops[HARD]=np.where(verified[MAIN],ops[ACCEPT+MAIN],-1)
    # Intervene only on actual STOPs. Invalid drafts and subsequent price vetoes keep their usual result.
    ops[FALLBACK]=np.where(paused[MAIN],ops[AUTO],ops[ACCEPT+MAIN])
    ops[ORIGINAL]=np.where(paused[MAIN],ops[ACCEPT+FIRST+WORDS],ops[ACCEPT+MAIN])
    assert np.array_equal(ops[MATCH]>=0,ask)
    assert not np.any(ask&~pays)
    for k,j in ops.items():assert not np.any((j>=0)&~allowed)
    return ops,log,shared


def reserve(t,s):
    z=current(t,s);p=z['p'].mean(0)
    h=disclosed(t,s)
    if h:assert max(h['end'])<min(z['times'])
    score=bids(h,p,PURCHASE);raw=bids(h,p,FIX)
    assert score.shape==(len(p),len(registry()[t]))
    enabled=opportunity(t,s)
    signatures={int(i):x for i,x in learn(s)[t].items()}
    queries=prompts(t,s)
    for i in queries:assert signatures[i]['id']==str(z['ids'][i])and signatures[i]['cut']==z['times'][i]
    ops,rows,shared=assemble(enabled,queries,score,raw)
    counts=[]
    for k in NAMES:
        a=[r for r in rows if r['arm']==k]
        total=lambda column:int(sum(x[column]for x in a))
        n=len(a);good=total('attempted');direct=total('accepted')
        counts.append(dict(task=t,arm=k,n=len(p),opportunities=n,precluded=len(p)-n,
           stop=total('paused'),invalid=n-total('paused')-good,available=good,unmatched=good-direct,
           matched=direct,price_veto=direct-total('scheduled'),scheduled=total('scheduled'),
           novel=len(set(queries[j][k]['query']for j in queries if queries[j][k]['status']==READY)),
           common=int(shared.sum())))
    d=dict(ids=digest(z['ids'].tolist()),choices={k:x.tolist()for k,x in ops.items()},
             strengths=amounts(h).tolist(),common=shared.tolist())
    return d,counts,[dict(task=t,**v)for v in rows]


def docket(s):return ROOT2/s/'complete.json'


def spec(s):
    return dict(seeds=list(SEEDS),seed=SEED,phase=s,source=sha(Path(__file__)),extra=metadata(s),
          entry=sha(issued(s)),updated=sha(certificate2(s)),past=[sha(book(k))for k in FITSTAGES],
          question=sha(dest(s,REPLAY)),catalog=sha(INDEX),minimum=ENOUGH,price=PURCHASE,
          treatment=BASELINE,slots=list(TWO),orders=[sha(Path(m.__file__))for m in
              (value_boundaryfeedback,value_boundaryterms,value_boundaryunits)])


def run(s):
    tic=monotonic();f=docket(s);cfg=spec(s)
    if f.exists():checked(s);return
    output={};reports=[];dec={}
    for t in TASKS:
        data_,counts,rows=reserve(t,s)
        reports+=counts;output[t]=data_;dec[t]=rows
        print(utc(),t,counts[3],flush=True)
    publish(f,dict(spec=cfg,orders=output,hash=digest(output),table=table(f.with_suffix('.csv'),reports),
       log=table(f.parent/'records.csv',sum(dec.values(),[])),seconds=monotonic()-tic,utc=utc()))


@lru_cache(2)
def checked(s):
    f=docket(s);d=read(f)
    assert d['spec']==spec(s)and d['hash']==digest(d['orders'])
    assert d['table']==sha(f.with_suffix('.csv'))and d['log']==sha(f.parent/'records.csv')
    return d['orders']


def orders(t,s):
    u=checked(s)[t]
    assert u['ids']==digest(current(t,s)['ids'].tolist())
    return ({k:np.asarray(j,int)for k,j in u['choices'].items()},
        np.asarray(u['strengths'],float).reshape(-1,2),np.asarray(u['common'],bool))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES)
    run(p.parse_args().phase)
