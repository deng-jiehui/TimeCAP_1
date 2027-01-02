"""Charge all requests before reading. Compare the direction gate with no update and forced update."""
from value_incrementorder import (np,Path,read,sha,save_npz,digest,publish,table,utc,monotonic,ArgumentParser,
    TASKS,SEED,SEEDS,OUT,lru_cache,Counter,defaultdict,training,stats,vote,SPEC,SETUP,informative,STAMP,
    state,posterior,base,PRIOR,PRIMARY,CLOUD,EARLY,TRAIN,CLOSE,PHASES,UNIT,EPSILON,SPACE,MATCHED,
    entrance,ledger,cuts,subset,MAXIMUM,moved,bids,PURCHASE,TOL,possible,ENOUGH,weights,amounts,
    HOME,SOURCES,PREPARED,OLDER,NEWER,ROLES,PAST,PRESENT,VIEWS,TRAINED,catalog,pay,pool,past,
    load_signals,target,profile,now,metadata,
    READY,IDLE,FIRST,WORDS,decode,rephrase,merge,verify,request,write,embed,SYSTEM,REVISION,LIMIT,
    receipt,embeddings,signature,query,vi,storage,META,GOAL,trace,funds,take,prices,working,display,
    summarise,show,conditions,submit,settings,parsed,confirm,accepted,rewrite,questions,file,label,
    STEPS,MATRIX,AUTOMATIC,STANDARD,RETRIEVED,SETTLED,LABELS,Engine,encoded,task,accounts,report,
    EVOLUTION,ASSIGNMENTS,FACTUAL,HIDDEN,BACKWARD,TREAT,dest,identity,load,updated,vectors2,
    TRIAL,STORAGE,DRAFTS,AGENT,CONTROL,TASK_QUERY,RECOVER,OPEN,OLD,COMMON,TWO,ORDERS,path,orders)
from value_trials import freeze,review_calibration,absent,pick,mark,result,strict
from value_boundaryreader import receipt as count
from value_pressreader import deliver
from value_family import evaluate
from unittest.mock import patch
import value_incrementorder,value_boundaryfactor as factor,value_pressreader,value_trials

FOLDER=SPACE/'audit'
ALWAYS='ungated'
REDACT='masked'
DELAY='stale'
COMP='tworeceipts'
BENCH='open_aa'
AUTOREPORT='open_mm'
OTHER=(ALWAYS,REDACT,DELAY)
CHECKS=(CONTROL,TASK_QUERY,AUTOMATIC,STANDARD,PRIMARY,PRIOR,CLOUD,BENCH,AUTOREPORT,*OTHER,RECOVER,OPEN,OLD,
        HIDDEN+WORDS,BACKWARD+WORDS,FIRST+WORDS,FACTUAL)


def effects():
    return [','.join([AGENT,*CHECKS]),','.join([CONTROL,AUTOMATIC,PRIMARY]),
          ','.join([AUTOMATIC,PRIMARY]),','.join([FACTUAL,FIRST]),','.join([FIRST+WORDS,FIRST]),
          ','.join([COMMON+AGENT,COMMON+FIRST+WORDS,COMMON+FACTUAL])]


def read_value(q,g,version):
    requested=q>=0
    i=np.flatnonzero(requested);j=q[i]
    assert not np.any(j>=g['seen'].shape[1])
    hit=np.zeros(len(q),bool)
    x=np.zeros((len(q),g['x'].shape[-1]))
    if version==DELAY:
        clock=g['times']
        assert len(clock)==len(q)and np.all(np.diff(clock)>=0)
        previous=np.searchsorted(clock,clock[i],side='left')-1
        valid=previous>=0
        i,j,i0=i[valid],j[valid],previous[valid]
        assert np.all(clock[i0]<clock[i])
    else:i0=i
    hit[i]=g['seen'][i0,j]
    if version!=REDACT:x[i]=g['x'][i0,j]
    assert not np.any(x[~hit])
    return hit,x


def prediction(z,q,g,a,version):
    ok=q>=0
    hit,x=read_value(q,g,version)
    coef=np.zeros((len(q),2))
    coef[ok]=1. if version==ALWAYS else a[q[ok]]
    d=deliver(z,q,dict(hit=hit),x,coef)
    strict(z,d)
    if version==REDACT:np.testing.assert_array_equal(z['p'],d['p'])
    return d,x


def sources(s):
    f=mark(COMP,s)
    return sha(f)if f.exists()else None


def starting(t,s):
    refs={r:absent(base(t,s,r))for r in (PRIOR,PRIMARY,CLOUD)}
    if sources(s):
        d=result(COMP,t,s)
        np.testing.assert_array_equal(d['ids'],entrance(t,s)['ids'])
        for k in (PRIMARY,PRIOR):np.testing.assert_array_equal(pick(d,k)['p'],refs[k]['p'])
        for k in (BENCH,AUTOREPORT):refs[k]=pick(d,k)
    return refs


def forecast(t,s):
    q,shared,a=orders(t,s);g=now(t,s)
    z=entrance(t,s)
    assert np.all(np.diff(z['times'])>=0)
    g=dict(g,times=z['times'])
    assert not np.any(g['x'][~g['seen']])
    arms=starting(t,s);rows=[]
    for k in (*ORDERS,*OTHER):
        order=q[AGENT if k in OTHER else k]
        d,x=prediction(z,order,g,a,k)
        if k.startswith(COMMON):np.testing.assert_array_equal(order>=0,shared)
        rows.append(count(t,z,k,d,(None,None,x)))
        arms[k]=d
    for k in (CONTROL,TASK_QUERY,REDACT,ALWAYS,DELAY):
        np.testing.assert_array_equal(arms[k]['asked'],arms[AGENT]['asked'])
    for k in (REDACT,ALWAYS):
        np.testing.assert_array_equal(arms[k]['observed'],arms[AGENT]['observed'])
    records={}
    for k in (CONTROL,AUTOMATIC,TASK_QUERY,FACTUAL,FIRST+WORDS,FIRST,HIDDEN+WORDS,BACKWARD+WORDS):
        l,r=arms[AGENT],arms[k];both=l['asked'][0]&r['asked'][0]
        records[k]=dict(common=int(both.sum()),same=int(((q[AGENT]==q[k])&both).sum()),
           changed=int((l['pred']!=r['pred']).any(0).sum()),different=int((l['p']!=r['p']).any((0,2)).sum()),
           added=int((l['asked'][0]&~both).sum()),withheld=int((r['asked'][0]&~both).sum()))
    f=FOLDER/s/(t+'.json')
    item=dict(rows=rows,records=records)
    if f.exists():assert read(f)==item
    else:publish(f,item)
    return arms


def config(s):
    return dict(spec=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),phase=s,plan=sha(path(s)),
       observations=sha(target(s)),history=sha(PREPARED),other=sources(s),base=metadata(s),effects=effects(),
       factors=list(TWO),main=AGENT,checks=[sha(Path(m.__file__))for m in
          (value_incrementorder,value_pressreader,value_trials,factor)])


def run(s):
    tic=monotonic();f=FOLDER/s/'complete.json'
    if s==CLOSE:assert sources(s)
    freeze(TRIAL,s,config(s),forecast,False)
    if not f.exists():
        files={};counts=[];swaps=[]
        for t in TASKS:
            p=f.parent/(t+'.json');files[t]=sha(p);m=read(p)
            counts+=m['rows'];swaps.extend(dict(task=t,other=k,**r)for k,r in m['records'].items())
        publish(f,dict(trial=sha(mark(TRIAL,s)),files=files,counts=table(f.with_suffix('.csv'),counts),
            swaps=table(f.parent/'swaps.csv',swaps),utc=utc(),seconds=monotonic()-tic))
    m=read(f);assert m['trial']==sha(mark(TRIAL,s))
    assert m['counts']==sha(f.with_suffix('.csv'))and m['swaps']==sha(f.parent/'swaps.csv')
    if s==CLOSE:review_calibration(TRIAL)


def components():
    with patch.multiple(factor,TRIAL=TRIAL,LEDGER=FOLDER,TOGETHER=COMMON,ORDER=TWO,
                       AVAILABILITY=('',COMMON),ANCHOR=''):factor.run()


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(*PHASES,'components','inference'))
    s=p.parse_args().stage
    if s=='components':components()
    elif s=='inference':evaluate(TRIAL,'mechanism',effects())
    else:run(s)
