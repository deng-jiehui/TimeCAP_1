"""Pay for a query before seeing a text. Learn to keep original decisions on expired observations."""
from value_odds import (HOME,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,absent,strict,
       freeze,review_calibration,pick,result,snapshot,delivery,library,terms,STATION,ARTICLE,VIEW,MIN,KEYS,
       periods,current,FOLLOW,BILLS,prior,previous_indices,score,CONTRACT,frequency,re,groups,series,residual,
       feedback,select,match,VERSIONS,TOL,FOLDER,WRITERS,STAGES,DEPLOY,REFERENCE,AUTOMATIC,CLIP,CELLS,
       stamp as estimates,load,messages,open_,posterior_,fast,coupling)
import value_odds

DIRECTORY=HOME/'quotes'
COLUMNS=('count','available','access','change','gain','loss2','diff','earlier','exposure',
         'f','fix','harm','event','absent','both','preserve','reverse','fit_a','fit_b','dispersion','cost')
RULES=('fee','proper','fresh','class','safe','timely','exante','expected')
RANK='timely'
REDUCE='by_reply'


def maximum(z,q):
    return (z['off'][:,:,None,:]+z['slope'][:,:,None,:]*q).max(-1)


def prior_value(z,focus,mu,hit,miss):
    # Jensen gap for the exact rolling decision at this date, not a threshold on raw class margin.
    u=z['p'][:,:,None,:]
    base=maximum(z,u)
    h=posterior_(u,focus,hit);b=posterior_(u,focus,miss)
    np.testing.assert_allclose((mu[...,None]*h+(1.-mu[...,None])*b)-u,0.,atol=1.e-9)
    gain=(mu*maximum(z,h)+(1.-mu)*maximum(z,b)-base)
    assert np.min(gain)>-1.e-8
    return np.maximum(0.,gain.mean(0))


@lru_cache(64)
def account(t,s,v):
    z=state(t,s);d=load(t,s)
    mu,theta,hit,miss=messages(z,d,v)
    benefit=prior_value(z,d['c'],mu,hit,miss)
    return benefit,theta,mu


def quality(z,c,y,valid,shift,pay):
    # Same samples and prior, including failures. Ignore no other expenses.
    p=z['p'][:,valid,None,:]
    q=posterior_(p,c,shift[:,valid]*pay[valid][None])
    gap=q-p
    remainder=(np.eye(p.shape[-1])[y][None,:,None,:]-p)
    gain=np.sum(gap*(remainder-.5*gap),axis=-1).mean(0)
    cost=(gap**2).sum(-1).mean(0)
    h=z['off'][:,valid,None]+z['slope'][:,valid,None]*q
    return gain,cost,h.argmax(-1)


def performance(t,s,q,v):
    d=load(t,q);z=state(t,q);c=d['c'];k=z['p'].shape[-1]
    valid=z['end']<limit(t,s)
    assert z['end'][valid].max()<limit(t,s)
    y=training(t)[z['ix'][valid]]
    before=z['pred'][:,valid]
    shift,seen,flag=open_(z,d,v)
    old,oldseen,_=open_(z,d,v,'past')
    benefit,theta,mu=account(t,q,v)
    pay=benefit>TOL
    gain,cost,after=quality(z,c,y,valid,shift,pay)
    stale,_,_=quality(z,c,y,valid,old,pay)
    difference=(gain-stale)*seen[valid]*oldseen[valid]
    wins=vote(before,k)==y
    won=vote(after,k)==y[:,None]
    step=fast(after,y,k)-fast(before[:,:,None],y,k)
    applies=np.abs(shift[:,valid]).max(0)>TOL
    support=current(z)[0][valid,None]==c
    yes=flag[valid]==1.
    own=(yes==support)
    a,b=np.array_split(gain,2)
    return np.column_stack([np.full(len(c),len(y)),seen[valid].sum(0),pay[valid].sum(0),
            (applies&pay[valid]).sum(0),gain.sum(0),(gain*gain).sum(0),difference.sum(0),
            stale.sum(0),benefit[valid].sum(0),step.mean(0),(~wins[:,None]&won).sum(0),
            (wins[:,None]&~won).sum(0),(gain*yes).sum(0),(gain*~yes).sum(0),
            (seen[valid]&oldseen[valid]&pay[valid]).sum(0),(gain*own).sum(0),(gain*~own).sum(0),
            a.sum(0),b.sum(0),(difference**2).sum(0),cost.sum(0)])


def marker(s):return DIRECTORY/s/'complete.json'


def cfg(s):
    return dict(code=sha(Path(__file__)),model=sha(Path(value_odds.__file__)),stages=list(periods(s)),
        past=[sha(estimates(q))for q in periods(s)],columns=list(COLUMNS),seed=SEED,seeds=list(SEEDS),
        cut={t:int(limit(t,s))for t in TASKS},eligible=sorted(eligible()))


def run(s):
    f=marker(s);params=cfg(s);tic=monotonic()
    if f.is_file():
        for t in TASKS:read_(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={};rows=[]
    for t in TASKS:
        note=f.parent/(t+'.json');p=note.with_suffix('.npz')
        old=periods(s);d=load(t,old[0])
        if not note.exists():
            start=monotonic()
            x=np.zeros((len(old),len(WRITERS),len(d['c']),len(COLUMNS)))
            if t in eligible():
                for a,q in enumerate(old):
                    for j,v in enumerate(WRITERS):x[a,j]=performance(t,s,q,v)
            assert np.isfinite(x).all()
            if not p.exists():save_npz(p,x=x)
            else:
                with np.load(p,allow_pickle=False)as prior:np.testing.assert_array_equal(x,prior['x'])
            publish(note,dict(params=params,hash=sha(p),utc=utc(),seconds=monotonic()-start))
        m=read(note);assert m['params']==params and m['hash']==sha(p)
        files[t]=sha(note)
        with np.load(p,allow_pickle=False)as src:x=src['x']
        for a,q in enumerate(old):
            for j,v in enumerate(WRITERS):
                for i,item in enumerate(d['layout']):
                    if x[a,j,i,2]==0:continue
                    rows.append(dict(task=t,stage=q,method=v,i=i,**item,**dict(zip(COLUMNS,x[a,j,i],strict=True))))
        print(utc(),t,len(rows),round(monotonic()-tic,1))
    publish(f,dict(params=params,files=files,table=table(f.with_suffix('.csv'),rows),
                       seconds=monotonic()-tic,utc=utc()))


@lru_cache(14)
def read_(t,s):
    f=marker(s);r=read(f);n=f.parent/(t+'.json');p=n.with_suffix('.npz');q=read(n)
    assert r['params']==q['params']==cfg(s)and sha(n)==r['files'][t]and sha(p)==q['hash']
    with np.load(p,allow_pickle=False)as src:return src['x']


@lru_cache(144)
def quote(t,s,v):
    x=read_(t,s)[:,WRITERS.index(v)]
    r={name:x[:,:,j].sum(0)for j,name in enumerate(COLUMNS)}
    r['f']=(x[:,:,COLUMNS.index('f')]*x[:,:,0]).sum(0)/r['count'].clip(min=1.)
    return r


def merit(r,rule):
    # A question with no realized value is a distinct optimize-able action, priced at zero.
    net=r['gain'];pos=net>TOL
    if rule=='exante':return np.ones_like(net)
    if rule in ('fresh','timely','safe'):
        pos&=(r['diff']>TOL)&(net>r['earlier']+TOL)
        net=np.minimum(net,r['diff'])
    if rule in ('timely','class','safe'):pos&=r['f']>TOL
    if rule=='safe':pos&=r['fix']>r['harm']
    if rule=='expected':return np.where(pos,net/(r['exposure']+1.),0.)
    if rule=='fee':return np.where(pos,1.,0.)
    if rule not in RULES:raise ValueError(rule)
    return np.where(pos,net/(1.+np.sqrt(r['loss2'])),0.)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);run(p.parse_args().stage)
