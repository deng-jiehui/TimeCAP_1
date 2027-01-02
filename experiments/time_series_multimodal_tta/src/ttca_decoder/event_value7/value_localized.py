"""Assess an exception to a common report without granting its proponent extra documents."""
from value_peerfeeds import (SEED,SEEDS,SETUP,TASKS,np,OUT,CACHE,Path,read,sha,publish,table,utc,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,key,paths,marker,access)
from value_relationcheck import (write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,
    MIN,select,steps,fisher,CHUNK)
from value_transferaudit import active_dates
from value_actionloss import normal,control
from value_contact import LOW
import value_peerfeeds,value_relationcheck,value_transferaudit,value_actionloss,value_replyloss

BANK=OUTPUT/'exceptions'
VALUES=PRIVATE/'exceptions'
FIRST='origin'
SECOND='revision'
THIRD='retention'
STAGES=(FIRST,SECOND,THIRD)
UNIFORM='all'
ONLY='focus'
CONTRAST='relative'
TWO='joint'
OPTIONS=(UNIFORM,ONLY,CONTRAST,TWO)


def path(t,s):
    name=key(t,s,0)
    return BANK/(name+'.json'),VALUES/(name+'.npz')


def locate(t,z):
    d=clock(t)
    ix={k:i for i,k in enumerate(d['ids'].tolist())}
    j=np.array([ix[k]for k in z['ids'].tolist()])
    for k in ('ids','times','start','end'):np.testing.assert_equal(d[k][j],z[k])
    return j


def partition(z):
    (a,b),(h,c)=steps(z)
    mid=z['times'][c[len(c)//2]]
    learn=c[z['end'][c]<mid]
    hold=c[z['times'][c]>=mid]
    assert len(learn)>0 and len(hold)>0
    assert max(z['end'][a])<min(z['times'][b])and max(z['end'][b])<min(z['times'][learn])
    assert max(z['end'][learn])<min(z['times'][hold])
    return a,b,learn,hold


def timeline(z):
    a,b,learn,hold=partition(z)
    yield FIRST,a,b
    for cut in active_dates(z):
        for dest,mask in ((SECOND,learn),(THIRD,hold)):
            apply=np.intersect1d(cut,mask)
            if not len(apply):continue
            h=np.flatnonzero(z['end']<z['times'][apply[0]])
            assert len(h)>=MIN
            yield dest,h,apply


def content(t,s):
    z=combine(t)
    a=access(t,s);d=locate(t,z);p,q=partition(z)[:2]
    ok=(a['span'][d]>0)
    row=a['when'][d]
    # Do not substitute an answer from a different reference period.
    count=np.zeros((*ok.shape[1:],2),int)
    for k,ix in enumerate((p,q)):
        for j,r in np.ndindex(count.shape[:2]):
            count[j,r,k]=len(np.unique(row[ix[ok[ix,j,r]],j]))
    terms=[];quantities=[]
    for h,v in enumerate(a['quantity']):
        known=np.flatnonzero(count[:,h].min(1)>=LOW)
        if not len(known):continue
        for j in known:
            assert a['first'][j]<min(z['times'][partition(z)[2]])
            # Population for a focal estimate is the set that reports the same unit and time series.
            units=[int(j)]if s==REPORTS else known.tolist()
            terms.append(dict(id=len(terms),metric=int(h),quantity=str(v),unit=int(j),name=str(a['names'][j]),
                 subject=str(a['keys'][j]),members=units,anchor=bool(a['central'][j]),
                 supports=count[j,h].tolist()))
        quantities.append(int(h))
    return dict(terms=terms,quantities=quantities,through=int(z['end'][q].max()),counts=count.tolist())


def units(a,d,r):
    members=r['members'];q=r['metric']
    x=a['x'][d][:,members,q]
    span=a['span'][d][:,members,q]
    stamp=a['when'][d][:,members]
    index=members.index(r['unit'])
    mask=(span>0)&(span==span[:,index:index+1])&(stamp==stamp[:,index:index+1])
    focus=x[:,index];p=mask.sum(1)
    total=np.where(mask,x,0.).sum(1)
    common=np.divide(total,p,out=np.full(len(p),np.nan),where=p>0)
    other=np.divide(total-focus,p-1,out=np.full(len(p),np.nan),where=p>1)
    gap=focus-other
    assert np.array_equal(np.isfinite(focus),p>0)
    return np.column_stack((common,focus,gap)),p


def numbers(a,d,terms):
    # Scores and diagnostics use only complete, simultaneous readings.
    if not terms:return np.zeros((len(d),0,3)),np.zeros((len(d),0),int)
    out,n=zip(*(units(a,d,r)for r in terms))
    return np.stack(out,1),np.stack(n,1)


def design(p,x,q,u):
    m=x.shape[1];n=len(x)
    y=x.reshape(n,-1);w=u.reshape(len(q),-1)
    rank,ok=normal(y,w)
    v=control(p,q,rank,ok)
    return v.reshape(n+len(q),m,3),ok.reshape(n+len(q),m,3)


def learn(p,y,v,ok,mode):
    assert mode in OPTIONS
    if mode!=TWO:
        j=OPTIONS.index(mode)
        return fisher(p,y,v[:,:,j:j+1],ok[:,:,j])
    # A missing contrast leaves the previously available full-report score unchanged.
    flag=ok[:,:,2]&ok[:,:,0]
    cols=v[:,:,[0,2]]*flag[:,:,None]
    z,b=fisher(p,y,cols,flag)
    a,_=learn(p,y,v,ok,UNIFORM)
    live=(flag[:len(p)].sum(0)>=MIN)&flag[len(p):]
    return np.where(live[:,:,None],z,a),b


def predict(train,apply,x,u):
    n=len(train['times'])
    assert train['end'].max()<apply['times'].min()
    p=train['p'].mean(0);q=apply['p'].mean(0)
    v,ok=design(p,x,q,u)
    out={};beta={}
    for name in OPTIONS:
        s,b=learn(p,train['y'],v,ok,name)
        out[name]=s;beta[name]=b
    return out,beta,v[n:],ok[n:]


def ledger(t,s,m):
    z=combine(t);a=access(t,s);d=locate(t,z)
    x,n=numbers(a,d,m['terms'])
    pieces=[]
    for stage,h,j in timeline(z):
        train=select(z,h);use=select(z,j)
        shifts,weights,v,ok=predict(train,use,x[h],x[j])
        audit=dict(index=j,step=np.full(len(j),stage),through=np.full(len(j),z['end'][h].max()),
            n=n[j],seen=ok,values=v)
        for mode,r in shifts.items():
            u=pay(use,r)
            for name in ('brier','net','active'):audit[mode+'_'+name]=u[name]
            audit[mode+'_direction']=np.sign(weights[mode][:,-1,:])[None].repeat(len(j),axis=0)
            audit[mode+'_delta']=r
        pieces.append(audit)
    value={k:np.concatenate([v[k]for v in pieces])for k in pieces[0]}
    j=value['index']
    assert np.all(np.diff(j)>0.)and np.all(value['through']<z['times'][j])
    np.testing.assert_equal(j,np.concatenate(partition(z)[1:]))
    return value


def detail(t,s,m,v):
    if not m['terms']:return
    for phase in STAGES:
        h=v['step']==phase
        for mode in OPTIONS:
            g=v[mode+'_brier'][h];net=v[mode+'_net'][h];a=v[mode+'_active'][h]
            for i,r in enumerate(m['terms']):
                yield dict(task=t,service=s,stage=phase,kind=mode,id=i,n=int(h.sum()),
                    available=int((v['n'][h,i]>0).sum()),paired=int((v['n'][h,i]>1).sum()),
                    active=int(a[:,i].sum()),gain=float(g[:,i].sum()),net=float(net[:,i].sum()),
                    helped=float(np.maximum(0.,net[:,i]).sum()),hurt=float(np.maximum(0.,-net[:,i]).sum()),
                    subject=r['subject'],measure=r['quantity'],anchor=r['anchor'])


def configuration(t,s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),task=t,service=s,measures=list(OPTIONS),
        moments=list(STAGES),data=sha(marker(s)),schedule=sha(SETUP),minimum=MIN,low=LOW,
        cap=MAXIMUM,ridge=RIDGE,split='earlier direction, next chronological revision, later retention before cal',
        ancestors=[sha(Path(v.__file__))for v in (value_peerfeeds,value_relationcheck,value_transferaudit,
           value_actionloss,value_replyloss)])


@lru_cache(12)
def memory(t,s):
    f,p=path(t,s)
    r=read(f);assert r['cfg']==configuration(t,s)
    assert r['report']==sha(f.with_suffix('.csv'))if r['terms']['terms']else not r['file']
    v={}
    if r['file']:
        assert r['file']==sha(p)
        with np.load(p,allow_pickle=False)as a:v=dict(a)
    return r['terms'],v


def prepare(t,s):
    tic=monotonic();cfg=configuration(t,s);f,p=path(t,s)
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        m=content(t,s)if t in eligible()else dict(terms=[],quantities=[],through=0)
        report=file=''
        if m['terms']:
            v=ledger(t,s,m)
            write_file(p,v)
            report=table(f.with_suffix('.csv'),list(detail(t,s,m,v)));file=sha(p)
        publish(f,dict(cfg=cfg,report=report,file=file,terms=m,utc=utc(),seconds=monotonic()-tic))
    m,v=memory(t,s)
    print(utc(),t,s,len(m['terms']),Counter(v.get('step',[])),flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('service',choices=[POINT,AREA,SECTORS,REPORTS])
    s=p.parse_args().service
    for t in TASKS:
        if s in sources(t):prepare(t,s)
