"""Specify a paired, signed retrieval question before calculating its later forecast value.
The operational reader requires both measured values. Undelivered responses cost a query.
"""
from value_counterread import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,
    re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,PAPER,CLOCKS,get,ZONE,KEEP,
    fields,folder,eligible,prior,combine,TRAIN,CLOSE,EARLY,ORDER,PUBLIC,ASSETS,PEER,SPEC,digest,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,MIN,REVISION,SYSTEM,LIMIT,DESCRIPTION,frequency,HOME,
    PREVIOUS,PLAN,MENU,menu,request,WORDS,RECEIPTS,STANDARD,POLICIES,ADD,extra,merged,SEALED,
    VIEW,EXTEND,linked,items)
from value_topicprobe import (orientation,key,axes,gradients,normal,control,split_times,evidence,
       batches,subset_,pay,evaluate_actions,amounts,price,MAXIMUM,RIDGE,TOL,ENOUGH)
from value_topicvalue import accepted
from itertools import combinations
import value_counterread,value_topicprobe,value_topicvalue,value_assimilate,value_actionloss,value_purchases

BIN=HOME/'paired'
SHEET=BIN/'orders.json'
LEDGER=BIN/'ledger.json'
AUTO='automatic'
MACHINE='broad'
BEFORE='literal'
ANY='open_only'
TERM='same_terms'
QUERY='same_topic'
PAIR='same_service'
MANUAL='lost_topic'
SIDES=(TERM,QUERY,PAIR,MANUAL)
SUBJECTS=(*ALL,PREVIOUS)
DIRECT='_direct'
INTERESTS=(*POLICIES,*(k+DIRECT for k in SUBJECTS),AUTO,MACHINE,BEFORE,ANY)
ALTERNATIVES=4


def scores(t):
    names,x=items(t);h=fields(t)[0]
    assert names[:len(h)]==[(m['kind'],m['word'])for m in h]
    z=combine(t)
    halves=split_times(z)
    g=np.stack([evidence(x[z['ix'][i]],z['p'][:,i].mean(0),z['y'][i])[0]for i in halves],1)
    r=read(PLAN)['meta'][t]
    assert digest(h)==r['fields']and r['times'][1][1]<min(prior(t,TRAIN)['times'])
    np.testing.assert_allclose(g[:len(h)],np.asarray(r['scores']),rtol=1.e-10,atol=1.e-10)
    return names,g,len(h),r['times'][1][1]


def matrix(t):
    entries,g,n,end=scores(t)
    index={v:j for j,v in enumerate(entries)}
    targets=sorted({k for k,u in entries})
    ideas={r['slot']:r for r in linked()if r['t']==t and r['arm']==STANDARD}
    pool={};options={k:[]for k in INTERESTS}
    references={k:{}for k in SIDES}
    polarity={};row=[]
    def register(k,a,b,parts):
        assert len(parts)==2 and all(entries[j][0]==k for j,s in parts)
        tag=key(k,a,b,parts)
        return pool.setdefault(tag,len(pool))
    def mechanical(k,a,b):
        s,h=polarity[k,a,b]
        return register(k,a,b,[(i,s[i])for i in h[:2]])
    def informed(k,a,b,terms):
        s,_=polarity[k,a,b]
        return register(k,a,b,[(index[k,w],s[index[k,w]])for w in terms])
    for a,b in combinations(range(g.shape[-1]),2):
        signs,rank=orientation((g[:,:,b]-g[:,:,a]).T)
        for k in targets:
            ids=[i for i in rank if i<n and entries[i][0]==k]
            polarity[k,a,b]=(signs,ids)
            polarity[k,b,a]=(-signs,ids)
            options[AUTO].append(mechanical(k,a,b))
            # Stronger statistical search also explores every pair among its best four candidates.
            for u,v in combinations(ids[:ALTERNATIVES],2):
                options[MACHINE].append(register(k,a,b,[(u,signs[u]),(v,signs[v])]))
    for r in linked():
        if r['t']!=t:continue
        k,a,b,arm=(r[m]for m in ('kind','a','b','arm'))
        line=dict(slot=r['slot'],arm=arm,kind=k,normalized=r['normalized'],answer=r['result'],code=-1,semantic=-1)
        row.append(line)
        if r['topic']and arm in SUBJECTS:
            line['semantic']=informed(k,a,b,r['near'])
            options[arm+DIRECT].append(line['semantic'])
        if r['result']!='valid':continue
        d=register(k,a,b,[(index[k,w],s)for w,s in zip(r['terms'],r['sign'],strict=True)])
        options[arm].append(d)
        line['code']=d
        if arm!=TRUE:continue
        if r['service']==OPEN:options[ANY].append(d)
        if not r['normalized']:options[BEFORE].append(d)
        blank=ideas[r['slot']]
        assert blank['kind']==k and blank['normalized']==r['normalized']
        missing=-1
        if blank['result']=='valid':
            missing=register(k,a,b,[(index[k,w],s)for w,s in zip(blank['terms'],blank['sign'],strict=True)])
        for e,q in ((TERM,informed(k,a,b,r['terms'])),(QUERY,line['semantic']),
                    (PAIR,mechanical(k,a,b)),(MANUAL,missing)):
            references[e].setdefault(str(d),q)
    ids=[dict(kind=k,a=a,b=b,idx=[j for j,s in weights],sign=[s for j,s in weights],
        words=[entries[j][1]for j,s in weights])for k,a,b,weights in pool]
    for e in SIDES:
        assert set(map(int,references[e]))==set(options[TRUE])
        for original,replacement in references[e].items():
            if replacement<0:
                assert e==MANUAL;continue
            u,v=ids[int(original)],ids[replacement]
            assert all(u[h]==v[h]for h in ('kind','a','b'))
            if e==TERM:assert u['idx']==v['idx']
    return dict(ids=ids,names=digest(entries),options={k:list(dict.fromkeys(v))for k,v in options.items()},
             references=references,proposals=row,through=end)


def config():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),transaction=sha(VIEW),
          options=list(INTERESTS),alternatives=ALTERNATIVES,history=sha(EXTEND/'0'/'complete.json'),
          cap=MAXIMUM,ridge=RIDGE,minimum=MIN,pairs=list(SIDES),deps=[sha(Path(m.__file__))for m in
          (value_counterread,value_topicprobe,value_topicvalue,value_assimilate,value_actionloss,value_purchases)])


@lru_cache(1)
def sheet():
    tic=monotonic();cfg=config()
    if not SHEET.exists():
        data={}
        for t in TASKS:
            if t not in eligible():continue
            h=matrix(t);data[t]=h
            print(utc(),t,len(h['ids']),{m:len(h['options'][m])for m in (TRUE,AUTO,MACHINE)},flush=True)
        publish(SHEET,dict(cfg=cfg,menu=data,digest=digest(data),seconds=monotonic()-tic,utc=utc()))
    a=read(SHEET)
    assert a['cfg']==cfg and a['digest']==digest(a['menu'])
    return a['menu']

def update(p,y,history,target,seen,ids):
    w,d=axes(ids,history.shape[1],p.shape[-1])
    x,valid=normal(history,seen)
    residual=control(p,target,x,valid)
    observed=valid.astype(int)@(w!=0.).astype(int)
    available=np.isfinite(np.concatenate([history,seen])).astype(int)@(w!=0.).astype(int)
    ready=observed==2
    signal=np.where(ready,residual@w,0.)
    n=len(y)
    grad,curv,beta=gradients(signal[:n],p,y,d,ready[:n])
    out=np.clip(signal[n:]*beta,-MAXIMUM,MAXIMUM)
    x=out[:,:,None]*d[None]
    assert not np.any(x[~ready[n:]])and (observed<=available).all()
    return dict(shift=x,hit=ready[n:],known=available[n:],signal=signal[n:],
           score=np.broadcast_to(grad,out.shape),info=np.broadcast_to(curv,out.shape),
           beta=np.broadcast_to(beta,out.shape))


def calculate(t):
    z=combine(t)
    book=sheet()[t]
    names,values=items(t)
    assert digest(names)==book['names']
    x=values[z['ix']]
    p=z['p'].mean(0)
    logs=[]
    for old,j in batches(z):
        if z['phase'][j[0]]==0:continue
        cut=int(max(z['end'][old]))
        assert book['through']<=cut<min(z['times'][j])
        detail=update(p[old],z['y'][old],x[old],p[j],x[j],book['ids'])
        logs.append(detail|dict(index=j,through=np.full(len(j),cut)))
    agg={k:np.concatenate([r[k]for r in logs])for k in logs[0]}
    a=subset_(z,agg['index'])
    np.testing.assert_array_equal(a['ids'],prior(t,TRAIN)['ids'])
    assert np.all(a['times']>agg['through'])
    return agg|dict(ids=a['ids'],**pay(a,agg['shift']))


def report(t,h):
    a=subset_(combine(t),h['index'])
    applied=accepted(a,h)
    coef=amounts(h)
    book=sheet()[t]
    for j,r in enumerate(book['ids']):
        g=applied['delta'][:,j]
        yield dict(t=t,code=j,kind=r['kind'],a=r['a'],b=r['b'],words=' '.join(r['words']),
              signs=' '.join(map(str,r['sign'])),delivered=int((h['known'][:,j]==2).sum()),
              variation=int(h['hit'][:,j].sum()),slope=int((h['beta'][:,j]>0).sum()),
              raw_gain=float(h['brier'][:,j].sum()),raw_net=float(h['net'][:,j].sum()),
              supported=int(h['active'][:,j].sum()),ignored=int((h['active'][:,j]&(h['sign'][:,j]==0)).sum()),
              lower=float(coef[j,0]),upper=float(coef[j,1]),active=int(applied['active'][:,j].sum()),
              gain=float(applied['gain'][:,j].sum()),better=float(g[g>0.].sum()),worse=float(-g[g<0.].sum()),
              changes=int(applied['changed'][:,j].sum()),included=' '.join(k for k,v in book['options'].items()if j in v))


@lru_cache(1)
def estimate():
    tic=monotonic()
    cfg=config()|dict(questions=sha(SHEET))
    if not LEDGER.exists():
        files={};rows=[]
        for t in sheet():
            f=BIN/(t+'.json');a=f.with_suffix('.npz')
            if not f.exists():
                h=calculate(t)
                write_file(a,h)
                publish(f,dict(cfg=cfg,file=sha(a),log=list(report(t,h))))
            g=read(f)
            assert g['cfg']==cfg and g['file']==sha(a)
            files[t]=sha(f);rows+=g['log']
            print(utc(),t,len(g['log']),round(monotonic()-tic,2),flush=True)
        publish(LEDGER,dict(cfg=cfg,files=files,table=table(LEDGER.with_suffix('.csv'),rows),
               seconds=monotonic()-tic,utc=utc()))
    r=read(LEDGER)
    assert r['cfg']==cfg and r['table']==sha(LEDGER.with_suffix('.csv'))
    return r


@lru_cache(7)
def history(t):
    f=BIN/(t+'.json');a=f.with_suffix('.npz')
    assert sha(f)==estimate()['files'][t]and sha(a)==read(f)['file']
    with np.load(a,allow_pickle=False)as h:return dict(h)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=('sheet','fit'))
    a=p.parse_args()
    if a.job=='sheet':sheet()
    else:print(utc(),estimate()['seconds'])
