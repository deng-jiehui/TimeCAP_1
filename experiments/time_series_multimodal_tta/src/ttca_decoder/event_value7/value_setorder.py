"""Before reading, choose one, none, or a matched substitute using only settled losses and current priors."""
from value_setledger import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,OUT,POINT,WX,GROUP,CONTRACT,PAPER,
    TYPES,COLUMNS,LOCK,get,write_file,TRAIN,CLOSE,EARLY,prior,combine,eligible,subset_,SPEC,
    ROOT,PLAN,BASELINE,infer,pay,ENOUGH,amounts,MAXIMUM,RIDGE,UNIT,TOL,possible,evaluate_actions,choose,
    price,vote,value,INITIAL,RAW,FIX,AUTO,POINTS,EFFECTS,key,lookup,identifier,services,mechanical,
    archive,trajectory,records,note,write,scope,load,earlier,check,normalize,
    TRUE,ABSENT,SHIFT,ARMS,INDEX,rows,FIRST,DIRECT,WRITTEN,VERSIONS,material,paired,DONE,
    SUPPLEMENT,HISTORY,FINAL,LEARNED,ALIGNED,extra,merged,align,later,account)
from value_incrementcontrol import (starting,PRIMARY,PRIOR,CLOUD,BENCH,AUTOREPORT,COMP,ALWAYS,
       REDACT,DELAY,prediction,strict,absent,result,pick,mark,freeze,review_calibration,evaluate)
from value_incrementbook import metadata,state,base,stats,training,weights
import value_setledger,value_setdirect,value_replyorder,value_purchases

BOOK=ROOT/'reservations'
PRIMARY_Q=TRUE
SEM='_direct'
MECHANICAL='automatic'
ON_DAY='same_day'
ON_FILE='same_service'
ON_TOPIC='same_topic'
EVERY='mandatory'
COMMITTED='allow_any'
LITERAL='literal_only'
SHARED='shared_'
REF=tuple(a+m for a in VERSIONS for m in ('',SEM))
CONTROL=(MECHANICAL,ON_DAY,ON_FILE,ON_TOPIC,EVERY,COMMITTED,LITERAL)
JOINT=(PRIMARY_Q,TRUE+SEM,ABSENT,SHIFT,FIRST,FIRST+SEM)
LABELS=(*REF,*CONTROL,*(SHARED+k for k in JOINT))
STAGES=(TRAIN,CLOSE)
NO=-1


def batch_price(t,s):
    # An early bid uses only the ungated early costs. A later one uses actual forward gated returns.
    z=prior(t,s)
    if t not in eligible():return [],np.empty((len(z['ids']),0)),np.empty((0,2))
    assert s in (*STAGES,'review')
    if s==TRAIN:
        ids,previous=merged(t)
        h=previous;u=align(t,h,0)
        a=amounts(previous)
        utility=evaluate_actions(u,h,np.ones_like(a))
    else:
        ids,previous,h=account(t);u=align(t,h,1)
        a=h['coefficients'];utility=evaluate_actions(u,h,a)
    assert u['end'].max()<min(z['times'])
    return ids,price(utility,z['p'].mean(0),h['p']),a


def pools(t,ids):
    pos={k:j for j,k in enumerate(ids)}
    names=material()[1][t]
    autos={k:[pos[c]for c in group]for k,group in names.items()}
    options=[r for r in paired()if r['t']==t]
    books={k:{}for k in (*REF,LITERAL)}
    for r in options:
        a=r['arm'];slot=int(r['slot'])
        if r['code']:
            j=pos[r['code']]
            books[a].setdefault(j,[]).append(slot)
            if a==TRUE and r['tool']:books[LITERAL].setdefault(j,[]).append(slot)
        if r['nearest']:books[a+SEM].setdefault(pos[r['nearest']],[]).append(slot)
    # Tie rule uses the earliest proposal. Never select a sibling on the quality of its answer.
    connector={i:pos[r['nearest']]for r in options if r['arm']==TRUE and r['nearest']for i in [int(r['slot'])]}
    matched={j:connector[min(slots)]for j,slots in books[TRUE].items()}
    assert all(lookup(ids[j]).kind==lookup(ids[q]).kind for j,q in matched.items())
    return autos,{k:list(d)for k,d in books.items()},matched


def reserve(score,cols,allowed,force=False):
    x=np.asarray(cols,int)
    out=np.full(len(allowed),NO,int)
    if len(x)==0:return out
    assert len(np.unique(x))==len(x)and (x>=0).all()and (x<score.shape[1]).all()
    b=score[:,x]
    ok=allowed if force else (allowed&(b.max(1)>0))
    out[ok]=x[np.argmax(b[ok],axis=1)]
    return out


def allocation(score,allowed,autos,books,matched,groups):
    n=len(score)
    orders={k:reserve(score,c,allowed)for k,c in books.items()}
    target=orders[PRIMARY_Q]
    eligible_=target>=0
    all_=sum(autos.values(),[])
    orders[MECHANICAL]=reserve(score,all_,allowed)
    orders[ON_DAY]=reserve(score,all_,eligible_,True)
    file_=np.full(n,NO,int);topic=file_.copy()
    for k,v in autos.items():
        mask=eligible_&np.array([j>=0 and groups[j]==k for j in target])
        file_[mask]=reserve(score,v,mask,True)[mask]
    for i in np.flatnonzero(eligible_):
        topic[i]=matched[target[i]]
        assert groups[topic[i]]==groups[file_[i]]==groups[target[i]]
    orders[ON_FILE]=file_;orders[ON_TOPIC]=topic
    orders[EVERY]=reserve(score,books[PRIMARY_Q],np.ones(n,bool),True)
    orders[COMMITTED]=reserve(score,books[PRIMARY_Q],allowed,True)
    together=np.logical_and.reduce([orders[k]>=0 for k in JOINT])
    for k in JOINT:orders[SHARED+k]=np.where(together,orders[k],NO)
    for k in (ON_FILE,ON_DAY,ON_TOPIC):np.testing.assert_array_equal(orders[k]>=0,eligible_)
    assert set(orders)==set(LABELS)
    return {k:orders[k]for k in LABELS}


def request(t,s):
    z=prior(t,s)
    ids,v,a=batch_price(t,s)
    high=possible(z)
    autos,books,matched=pools(t,ids)
    groups=[lookup(j).kind for j in ids]
    q=allocation(v,high,autos,books,matched,groups)
    return ids,dict(**q,allowed=high,coefficients=a,values=v,ids=z['ids'])


def location(s):return BOOK/s/'declared.json'


def config(s):
    return dict(code=sha(Path(__file__)),pairs=sha(DONE),signals=sha(INDEX),seed=SEED,seeds=list(SEEDS),
       arms=list(LABELS),stage=s,history=sha(note(SUPPLEMENT))if s==TRAIN else sha(FINAL),
       parents=[sha(Path(m.__file__))for m in
         (value_setledger,value_setdirect,value_replyorder,value_purchases)])


def run(s):
    tic=monotonic()
    f=location(s)
    cfg=config(s)
    if not f.exists():
        files={};summary=[]
        for t in TASKS:
            name=f.parent/(t+'.json');a=name.with_suffix('.npz')
            if not name.exists():
                ids,z=request(t,s)
                write_file(a,z)
                publish(name,dict(config=cfg,questions=ids,file=sha(a)))
            d=read(name);assert d['config']==cfg and d['file']==sha(a)
            files[t]=sha(name)
            with np.load(a,allow_pickle=False)as g:
                for k in LABELS:
                    q=g[k];i=np.flatnonzero(q>=0)
                    summary.append(dict(task=t,arm=k,total=len(q),possible=int(g['allowed'].sum()),
                        made=len(i),distinct=len(np.unique(q[i])),unsupported=int((g['values'][i,q[i]]<=0).sum())))
            print(utc(),s,t,round(monotonic()-tic,2),flush=True)
        publish(f,dict(config=cfg,files=files,table=table(f.with_suffix('.csv'),summary),
            seconds=monotonic()-tic,utc=utc()))
    d=read(f)
    assert d['config']==cfg and d['table']==sha(f.with_suffix('.csv'))
    return d


@lru_cache(21)
def reserved(t,s):
    z=prior(t,s);cfg=run(s);f=location(s).parent/(t+'.json')
    assert sha(f)==cfg['files'][t]
    u=read(f);a=f.with_suffix('.npz')
    assert u['file']==sha(a)and u['config']==cfg['config']
    with np.load(a,allow_pickle=False)as g:r=dict(g)
    np.testing.assert_array_equal(z['ids'],r['ids'])
    return u['questions'],r


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(*STAGES,'review'))
    run(p.parse_args().stage)
