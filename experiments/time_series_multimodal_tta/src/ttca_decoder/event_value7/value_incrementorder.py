"""Lock all dates, instrument assignments and direction coefficients before reading any new observation."""
from value_incrementevolve import (np,Path,read,sha,save_npz,digest,publish,table,utc,monotonic,ArgumentParser,
    TASKS,SEED,SEEDS,OUT,lru_cache,Counter,defaultdict,training,stats,vote,SPEC,SETUP,informative,STAMP,
    state,posterior,base,PRIOR,PRIMARY,CLOUD,EARLY,TRAIN,CLOSE,PHASES,UNIT,EPSILON,SPACE,MATCHED,
    entrance,ledger,cuts,subset,MAXIMUM,moved,bids,PURCHASE,TOL,possible,ENOUGH,weights,amounts,
    HOME,SOURCES,PREPARED,OLDER,NEWER,ROLES,PAST,PRESENT,VIEWS,TRAINED,catalog,pay,pool,past,
    load_signals,target,profile,now,metadata,
    READY,IDLE,FIRST,WORDS,decode,rephrase,merge,verify,request,write,embed,SYSTEM,REVISION,LIMIT,
    receipt,embeddings,signature,query,vi,storage,META,GOAL,trace,funds,take,prices,working,display,
    summarise,show,conditions,submit,settings,parsed,confirm,accepted,rewrite,questions,file,label,
    STEPS,MATRIX,AUTOMATIC,STANDARD,RETRIEVED,SETTLED,LABELS,Engine,encoded,task,accounts,report,
    EVOLUTION,ASSIGNMENTS,FACTUAL,HIDDEN,BACKWARD,TREAT,dest,identity,load,updated,vectors2)
import value_incrementevolve,value_incrementsearch,value_incrementask

TRIAL='incrementcontrol'
STORAGE=SPACE/'orders'
DRAFTS=(*STEPS,*(arm+term for arm in ASSIGNMENTS for term in ('',WORDS)))
AGENT=TREAT
CONTROL='same_dates'
TASK_QUERY='original_question'
RECOVER='replace_stop'
OPEN='accept_top'
OLD='routine_bids'
COMMON='common_'
TWO=(TREAT,FACTUAL,FIRST+WORDS,FIRST)
ORDERS=(*DRAFTS,AUTOMATIC,STANDARD,CONTROL,TASK_QUERY,RECOVER,OPEN,OLD,*(COMMON+k for k in TWO))


def schedule(draft,choice,price,orig,alternate):
    n=len(choice);stop=np.array([r['status']==IDLE for r in draft],bool)
    # Invalid attempts do not count as an explicit refusal.
    new={CONTROL:np.where(choice>=0,price,-1),TASK_QUERY:np.where(choice>=0,orig,-1),
         RECOVER:np.where(stop,price,choice),OPEN:np.array([r['top']for r in draft],int),OLD:alternate}
    assert all(len(q)==n for q in new.values())
    assert not np.any((choice>=0)&stop)
    assert np.all((new[CONTROL]>=0)==(choice>=0))
    assert np.all((new[TASK_QUERY]>=0)==(choice>=0))
    return new


def blank(n):return np.full(n,-1,int)


def frozen(t,s):
    eligible,price,h=working(t,s,True)
    rows=updated(s)[t];initial=questions(s)[t];meta=catalog()[t]
    assert set(rows)==set(initial)==set(map(str,np.flatnonzero(eligible)))
    suite={a:blank(len(eligible))for a in ORDERS};common=np.zeros(len(eligible),bool)
    if not eligible.any():return suite,common,np.zeros((len(meta),2)),[],[]
    z=entrance(t,s)
    prior,alternative,_=working(t,s,True,PRIOR)
    reader=Engine(t);logs=[];before=[];substitute=blank(len(eligible))
    for i,ok in enumerate(eligible):
        if not ok:
            before.append(dict(status='disabled',top=-1))
            continue
        idx=str(i)
        assert load(s)[t][idx]['id']==str(z['ids'][i])
        actions=initial[idx]|rows[idx]
        assert set(actions)==set(DRAFTS)
        for k in (*DRAFTS,AUTOMATIC,STANDARD):
            vectors=encoded(s)if k in STEPS else vectors2(s)
            item=reader.search(k,actions.get(k),vectors,price[i])
            j=item['choice']
            if j>=0:assert price[i,j]>0.
            if k in STEPS:
                assert j==load(s)[t][idx]['earlier'][k]['choice']
            if k==AGENT:
                before.append(item)
                if prior[i]:substitute[i]=reader.search(k,actions[k],vectors,alternative[i])['choice']
            suite[k][i]=j
            logs.append(dict(task=t,index=i,arm=k,**item,selected=meta[j]['topic']if j>=0 else '',
                 equals_price=False))
    suite.update(schedule(before,suite[AGENT],suite[AUTOMATIC],suite[STANDARD],substitute))
    for r in logs:r['equals_price']=r['choice']>=0 and r['choice']==int(suite[AUTOMATIC][r['index']])
    common=np.logical_and.reduce([suite[k]>=0 for k in TWO])
    for k in TWO:suite[COMMON+k]=np.where(common,suite[k],-1)
    stats_=[]
    for k in DRAFTS:
        a=[r for r in logs if r['arm']==k]
        stats_.append(dict(task=t,arm=k,enabled=len(a),stops=sum(r['status']==IDLE for r in a),
           invalid=sum(r['status']not in (READY,IDLE)for r in a),resolved=sum(r['choice']>=0 for r in a),
           common=int(common.sum()),unavailable=sum(r['status']==READY and r['choice']<0 for r in a),
           used_top=sum(r['choice']==r['top']and r['top']>=0 for r in a),
           same_as_price=sum(r['equals_price']for r in a),
           reform_failed=sum(r['action'].startswith('fallback_')for r in a),
           rewrite_kept=sum(r['action']=='keep'for r in a)))
    alpha=amounts({k:np.concatenate([x[k]for x in h],axis=0)for k in h[0]})
    assert alpha.shape==(len(meta),2)
    return suite,common,alpha,logs,stats_


def path(s):return STORAGE/s/'assignments.json'


def config(s):
    return dict(script=sha(Path(__file__)),stage=s,components=[sha(Path(v.__file__))for v in
         (value_incrementevolve,value_incrementsearch,value_incrementask)],
         alternatives=list(ORDERS),history=sha(PREPARED),settled=sha(SETTLED),records=sha(SOURCES),
         cold=sha(file(s,'accepted')),new=sha(dest(s,'accepted')),seed=SEED,seeds=list(SEEDS),
         embeddings=[sha(receipt(k))for k in (identity(s),label(s),MATRIX)],base=metadata(s),main=AGENT)


def plan(s):
    tic=monotonic();f=path(s);cfg=config(s)
    if f.exists():readback(s);return
    rows={};logs=[];summary=[]
    for t in TASKS:
        q,c,a,r,l=frozen(t,s)
        rows[t]=dict(ids=digest(entrance(t,s)['ids'].tolist()),strength=a.tolist(),
             common=c.tolist(),schedule={k:v.tolist()for k,v in q.items()})
        logs+=r;summary+=l
        print(utc(),t,int(c.sum()),int((q[AGENT]>=0).sum()),flush=True)
    publish(f,dict(spec=cfg,entries=rows,hash=digest(rows),seconds=monotonic()-tic,utc=utc(),
        records=table(f.parent/'records.csv',logs),summary=table(f.with_suffix('.csv'),summary)))


@lru_cache(2)
def readback(s):
    f=path(s);m=read(f)
    assert m['spec']==config(s)and m['hash']==digest(m['entries'])
    assert sha(f.parent/'records.csv')==m['records']and sha(f.with_suffix('.csv'))==m['summary']
    return m['entries']


def orders(t,s):
    a=readback(s)[t];z=entrance(t,s)
    assert a['ids']==digest(z['ids'].tolist())
    return ({k:np.asarray(a['schedule'][k],int)for k in ORDERS},
            np.array(a['common'],bool),np.asarray(a['strength'],float).reshape(-1,2))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES)
    plan(p.parse_args().phase)
