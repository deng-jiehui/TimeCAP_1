"""Which pair of named facts has marginal value over the same automatic background? Training only."""
from value_contrastbase import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,LOW,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,locate,partition,timeline,
    price,amounts,evaluate_actions,deliver,TOP,correct,source,registered,extra,REGISTER,BENCHMARK,CLINIC,
    MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,choose,forecast,
    ROOT,CACHE_,SEAL,PREVIOUS,MECHANISM,venues,new_prior,train,options,view,compare,producer)
import value_contrastbase

from value_assimilate import normal
from value_purchases import weights
import value_assimilate,value_actionloss,value_relationcheck,value_replyorder,value_purchases

DATA=ROOT/'duels'
VALUES=CACHE_/'duels'
END=DATA/'complete.json'
CHUNK=256
ORDER=tuple(dict.fromkeys(v for t in TASKS for v in venues(t)))
WINDOWS=(FIRST,SECOND,THIRD)


def key(t,s):return t+'_'+s


def disk(t,s):
    k=key(t,s)
    return DATA/(k+'.json'),VALUES/(k+'.npz')


def configuration():
    return dict(seed=SEED,seeds=list(SEEDS),module=sha(Path(__file__)),chunk=CHUNK,baseline=sha(SEAL),
           ridge=RIDGE,threshold=MIN,limit=MAXIMUM,amount=ENOUGH,split=list(WINDOWS),
           libraries=[sha(Path(m.__file__))for m in (value_assimilate,value_actionloss,value_relationcheck,
                value_replyorder,value_purchases,value_contrastbase)])


def infer(before,after,x,u):
    assert before['end'].max()<after['times'].min()
    p=before['p'].mean(0);q=after['p'].mean(0)
    y,ok=normal(x,u)
    g=control(p,q,y,ok)
    pulse,beta=fisher(p,before['y'],g[:,:,None],ok)
    assert np.max(abs(pulse),initial=0.)<=MAXIMUM+1.e-10
    assert not np.any(pulse[~ok[len(p):]])
    return pulse,beta[:,0,:]


def one_block(z,x):
    pieces=[]
    for step,h,j in timeline(z):
        use=select(z,j)
        d,b=infer(select(z,h),use,x[h],x[j])
        raw=pay(use,d)
        u=dict(**raw,shift=d,hit=np.isfinite(x[j]))
        if not pieces:
            assert step==FIRST
            # With no earlier price to learn, take the whole trial reading, including its cost.
            coeff=np.ones((x.shape[1],2))
        else:
            old={k:np.concatenate([r['raw'][k]for r in pieces])for k in ('active','sign','numerator','denominator')}
            stamp=np.concatenate([r['index']for r in pieces])
            valid=z['end'][stamp]<use['times'].min()
            assert valid.any()and np.all(valid==np.isin(stamp,h))
            coeff=amounts({k:v[valid]for k,v in old.items()})
        out=evaluate_actions(use,u,coeff)
        assert not np.any(out['active']&~u['hit'])
        pieces.append(dict(index=j,step=np.full(len(j),step),gain=out['gain'],delta=out['delta'],
                      change=out['changed'],active=out['active'],signal=raw['active'],hit=u['hit'],
                      full_gain=raw['brier'],full_delta=raw['net'],raw=raw,sign=np.sign(b),
                      through=np.full(len(j),z['end'][h].max())))
    raw={k:np.concatenate([r['raw'][k]for r in pieces])for k in ('active','sign','numerator','denominator')}
    out={k:np.concatenate([r[k]for r in pieces])for k in pieces[0]if k not in ('sign','raw')}
    out['coeff']=amounts(raw)
    out['index_step']=np.stack([r['sign']for r in pieces])
    assert np.all(z['times'][out['index']]>out['through'])
    np.testing.assert_equal(out['index'],np.concatenate(partition(z)[1:]))
    return out


def assemble(t,s,items):
    z=train(t)
    x=view(t,s,z,items)
    pieces=[]
    for a in range(0,len(items),CHUNK):
        pieces.append(one_block(z,x[:,a:a+CHUNK]))
    h={}
    for k in pieces[0]:
        axis=0 if k=='coeff'else 1
        if k in ('index','step','through'):
            h[k]=pieces[0][k]
            for r in pieces:np.testing.assert_equal(h[k],r[k])
        else:h[k]=np.concatenate([r[k]for r in pieces],axis=axis)
    h['p']=z['p'][:,h['index']].mean(0)
    assert np.all(z['end'][h['index']]<min(prior(t,CLOSE)['times']))
    return h


def offered(v,i,p,raw=False):
    g='full_gain'if raw else 'gain'
    d='full_delta'if raw else 'delta'
    a='signal'if raw else 'active'
    return price(dict(gain=v[g][i],delta=v[d][i],active=v[a][i]),p,v['p'][i])


def rival(v):
    # The reference may decline. Block prices never include the current block.
    out=[]
    for mode in WINDOWS:
        old=np.isin(v['step'],WINDOWS[:WINDOWS.index(mode)])
        j=v['step']==mode
        assert j.any()and not np.any(old&j)
        if old.any():
            score=offered(v,old,v['p'][j])
            q=choose(score,np.ones_like(score,bool))
        else:q=np.full(j.sum(),-1,int)
        out.extend(q.tolist())
    return np.array(out,int)


def payoff(h):
    idx=h['rival']
    def selected(k):return np.where(idx>=0,h[k][np.arange(len(idx)),idx],0.)
    return selected('gain'),selected('delta')


def record(t,s,items,h):
    g,d=payoff(h);out=[]
    for phase in WINDOWS:
        j=h['step']==phase
        after=(h['gain'][j].sum(0)>0)&(h['delta'][j].sum(0)>=-1.e-10)&(h['active'][j].sum(0)>=ENOUGH)
        out.append(dict(task=t,service=s,period=phase,n=int(j.sum()),choices=len(items),
           investor=int(after.sum()),mean_saving=float(h['gain'][j].sum(0).mean()),
           mean_net=float(h['delta'][j].sum(0).mean()),automatic=int((h['rival'][j]>=0).sum()),
           comparator=float(g[j].sum()),automatic_net=float(d[j].sum()),
           over_auto=int((after&(h['gain'][j].sum(0)>g[j].sum())&(h['delta'][j].sum(0)>=d[j].sum()-1.e-10)).sum())))
    return out


def construct(t,s,cfg):
    tic=monotonic();f,p=disk(t,s)
    items=options(t,s)
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        rows=[];sig=''
        if items:
            v=assemble(t,s,items)
            z=train(t)
            for ui,u in enumerate(WINDOWS[1:],1):
                i=np.isin(v['step'],WINDOWS[:ui]);j=v['step']==u
                assert z['end'][v['index'][i]].max()<z['times'][v['index'][j]].min()
            v['rival']=rival(v)
            rows=record(t,s,items,v)
            write_file(p,v);sig=sha(p)
        publish(f,dict(cfg=cfg,sha=sig,items=digest(items),count=len(items),rows=rows,utc=utc(),seconds=monotonic()-tic))
    q=read(f)
    assert q['cfg']==cfg and q['items']==digest(items)and (not items or q['sha']==sha(p))
    print(utc(),key(t,s),q['count'],round(q['seconds'],2),[(r['investor'],r['over_auto'])for r in q['rows']],flush=True)
    return q['rows']


@lru_cache(12)
def ledger(t,s):
    f,p=disk(t,s);a=read(f)
    assert a['cfg']==configuration()and a['items']==digest(options(t,s))
    if not a['count']:return {}
    assert a['sha']==sha(p)
    with np.load(p,allow_pickle=False)as u:return dict(u)


def execute(stage):
    cfg=configuration()
    if stage!='close':
        for t in TASKS:
            if stage in venues(t):construct(t,stage,cfg)
        return
    files={};rows=[]
    for t in TASKS:
        for s in venues(t):
            f,p=disk(t,s)
            h=read(f);ledger(t,s)
            rows.extend(h['rows']);files[key(t,s)]=sha(f)
    if not END.exists():
        publish(END,dict(cfg=cfg,files=files,table=table(END.with_suffix('.csv'),rows),
             utc=utc(),seconds=sum(read(disk(t,s)[0])['seconds']for t in TASKS for s in venues(t))))
    a=read(END)
    assert cfg==a['cfg'] and a['files']==files and a['table']==sha(END.with_suffix('.csv'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=(*ORDER,'close'))
    execute(p.parse_args().stage)
