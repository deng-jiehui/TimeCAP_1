"""Aligned chronological payoffs for a single externally checkable observation after the automatic background."""
from value_anchorpath import (np,Path,read,sha,save_npz,digest,publish,table,utc,monotonic,ArgumentParser,
    TASKS,SEED,SEEDS,OUT,lru_cache,Counter,defaultdict,training,stats,vote,SPEC,SETUP,informative,STAMP,
    state,posterior,base,PRIOR,PRIMARY,CLOUD,EARLY,TRAIN,CLOSE,PHASES,UNIT,EPSILON,SPACE,MATCHED,
    entrance,ledger,cuts,subset)
from value_cashreceipt import merged,readout,FEE
from value_actionloss import infer,MAXIMUM
from value_boundaryterms import (disclosed,result,history,registry,assignments,moved,bids,PURCHASE,
       TOL,possible,book,note,ENOUGH,weights,INDEPENDENT)
from value_boundaryorders import amounts
from value_linebatch import metadata
import value_anchorpath,value_cashreceipt,value_actionloss,value_boundaryterms

HOME=SPACE/'counterfactual'
SOURCES=HOME/'catalog.json'
PREPARED=HOME/'training'/'complete.json'
OLDER='indexed'
NEWER='targeted'
ROLES=(EARLY,TRAIN)
PAST='previous'
PRESENT='actual'
VIEWS=(PRESENT,PAST)
TRAINED=(PRIOR,PRIMARY)
FIELDS=('p','pred','slope','off')


def specs(t):
    if t not in informative():return []
    records=merged(t)[4]
    out=[]
    for r in records:
        short=r['source']+' '+r['summary']+' '+r['quantity']
        window=r['axis']+' '+str(r['window'])
        out.append(dict(kind=OLDER,group=[r['service'],r['field']],issuer=r['source'],
                   fact=short,topic=short+' '+window,measure=r['quantity'],description=' '.join([r['title'],
                    r['summary'],r['quantity'],r['timing'],window]),product=r['title'],operator=r['summary'],
                   reach=window))
    for r in registry()[t]:
        out.append(dict(kind=NEWER,group=[r['kind'],r['field']],issuer=r['instrument'],
            fact=r['topic'],topic=r['topic'],measure=r['field'],description=r['description'],
            product=r['instrument'],operator=r['operator'],reach=r['kind']))
    return out


def cfg():
    return dict(seed=SEED,seeds=list(SEEDS),source=sha(Path(__file__)),automatic=sha(MATCHED),
       triggered=sha(STAMP),previous=sha(FEE),indexed=[sha(book(s))for s in ROLES],
       roles=list(ROLES),components=[sha(Path(m.__file__))for m in
                    (value_anchorpath,value_cashreceipt,value_actionloss,value_boundaryterms)])


def index():
    tic=monotonic();spec=cfg()
    if SOURCES.exists():catalog();return
    rows={t:specs(t)for t in TASKS}
    publish(SOURCES,dict(spec=spec,catalog=rows,hash=digest(rows),seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def catalog():
    m=read(SOURCES)
    assert m['spec']==cfg()and m['hash']==digest(m['catalog'])
    return m['catalog']


def arrays(t,s):
    d=result(t,s)
    keys=np.broadcast_to(np.arange(len(registry()[t])),(len(d['ix']),len(registry()[t])))
    material,field,x=assignments(t,s,0,keys)
    return x,material>=0


def joint(t):
    assert t in informative()
    z,raw,y,keep,roster,g=merged(t)
    j=g['index'];before=g['block']==0;after=~before
    assert np.all(j[before]<z['first'])and np.all(j[after]>=z['first'])
    assert np.all(g['through']<g['clock'])and np.all(g['settled'][before]<min(g['clock'][after]))
    assert np.array_equal(z['times'][j],g['clock'])and np.array_equal(z['end'][j],g['settled'])
    assert max(g['settled'])<min(state(t,CLOSE)['times'])
    np.testing.assert_array_equal(y[j],g['truth'])
    b=entrance(t,TRAIN)
    d=j[after]-z['first']
    np.testing.assert_array_equal(z['ids'][j[after]],b['ids'][d])
    np.testing.assert_array_equal(z['off'][:,j[after]],b['off'][:,d])
    np.testing.assert_array_equal(z['slope'][:,j[after]],b['slope'][:,d])
    p=z['p'][:,j].copy();pred=z['pred'][:,j].copy()
    p[:,after]=b['p'][:,d];pred[:,after]=b['pred'][:,d]
    shift=g['delta'];valid=g['available']
    if registry()[t]:
        h=disclosed(t,CLOSE)
        np.testing.assert_array_equal(z['ids'][j],h['ids'])
        np.testing.assert_array_equal(g['settled'],h['end'])
        readings=[];verified=[]
        for s in ROLES:
            move,ok=arrays(t,s);paid=history(t,s)['paid']
            readings.append(move[paid]);verified.append(ok[paid])
        np.testing.assert_array_equal(np.concatenate(verified),h['seen'])
        shift=np.column_stack([shift,np.concatenate(readings)])
        valid=np.column_stack([valid,h['seen']])
    assert len(catalog()[t])==shift.shape[1]and not np.any(shift[~valid])
    assert np.all(np.isfinite(shift))and np.max(abs(shift))<=MAXIMUM+EPSILON
    return dict(ids=z['ids'][j],off=z['off'][:,j],slope=z['slope'][:,j],time=g['clock'],
           end=g['settled'],y=y[j],phase=g['block'],routine=z['p'][:,j],initial=z['pred'][:,j],
           p=p,pred=pred,ix=z['ix'][j],x=shift,seen=valid)


def pay(d,x,routine=False):
    # The same field and shift are reused. Only the starting forecast changes.
    p=d['routine'if routine else 'p'];labels=np.eye(p.shape[-1])[d['y']]
    old=p[:,:,None];a0=d['initial'if routine else 'pred']
    active=np.max(abs(x),axis=-1)>TOL
    q=np.where(active[None,:,:,None],moved(old,x[None]),old)
    delta=q-old
    num=(delta*(labels[None,:,None,:]-old)).sum(-1).mean(0);den=(delta**2).sum(-1).mean(0)
    pred=(d['off'][:,:,None,:]+d['slope'][:,:,None,:]*q).argmax(-1)
    correct=pred==d['y'][None,:,None];reference=a0==d['y'][None,:]
    net=(correct*1.-reference[:,:,None]).mean(0)
    sign=np.sign(x[np.arange(x.shape[0]),:,p.mean(0).argmax(1)])
    assert np.all(net[~active]==0.)
    return dict(brier=num-.5*den,sign=sign,numerator=num,denominator=den,net=net,active=active,p=p.mean(0))


def pool(d,metadata):
    keys=list(dict.fromkeys(tuple(r['group'])for r in metadata))
    indicator=np.array([[tuple(r['group'])==g for g in keys]for r in metadata],float)
    count=d['seen']@indicator
    total=np.einsum('njk,jm->nmk',d['x'],indicator,optimize=True)
    return dict(groups=keys,x=total/np.maximum(count[...,None],1.),count=count,items=indicator)


def prior_prices(t,z):
    # Prefix ranking only. No later stability score or labels enter these decisions.
    split=z['phase']>0
    q=pool(z,catalog()[t]);lines=[]
    for key,x in (('individual',z['x']),('group',q['x'])):
        for ancestor in (True,False):
            a=pay(z,x,ancestor)
            h={k:v[~split]for k,v in a.items()};p=a['p'][split]
            rank=bids(h,p,PURCHASE)
            chosen=rank.argmax(1);ok=rank.max(1)>0
            which=lambda k:a[k][split][np.arange(len(p)),chosen]
            lines.append(dict(task=t,view=key,background=PRIOR if ancestor else PRIMARY,
                   dates=len(p),paid=int(ok.sum()),net=float(which('net')[ok].sum()),
                   gain=float(which('brier')[ok].sum()),changed=int((which('net')[ok]!=0).sum()),
                   total_groups=int(x.shape[1]),distinct=len(set(chosen[ok]))))
    return lines


def write_file(p,values):
    if p.exists():
        with np.load(p,allow_pickle=False)as x:
            assert x.keys()==values.keys()
            for k,v in values.items():np.testing.assert_array_equal(v,x[k])
    else:save_npz(p,**values)


def build():
    tic=monotonic();index();spec=cfg()
    if PREPARED.exists():
        for t in TASKS:past(t)
        return
    assert not (OUT/'frozen.json').exists()
    files={};diagnosis=[]
    for t in TASKS:
        if t not in informative():continue
        f=PREPARED.parent/(t+'.json');p=f.with_suffix('.npz')
        if not f.exists():
            a=joint(t);rows=prior_prices(t,a)
            write_file(p,a)
            publish(f,dict(spec=spec,file=sha(p),rows=rows))
        m=read(f);assert m['spec']==spec and m['file']==sha(p)
        diagnosis+=m['rows'];files[t]=sha(f)
        print(utc(),t,len(catalog()[t]),round(monotonic()-tic,1),flush=True)
    publish(PREPARED,dict(spec=spec,files=files,catalog=sha(SOURCES),utc=utc(),seconds=monotonic()-tic,
           prices=table(PREPARED.with_suffix('.csv'),diagnosis)))


@lru_cache(7)
def past(t):
    a=read(PREPARED)
    assert a['spec']==cfg()and a['catalog']==sha(SOURCES)
    if not catalog()[t]:return {}
    f=PREPARED.parent/(t+'.json');p=f.with_suffix('.npz')
    m=read(f)
    assert a['files'][t]==sha(f)and m['file']==sha(p)and a['spec']==m['spec']
    with np.load(p,allow_pickle=False)as v:return dict(v)


def load_signals(t,s):
    # Use the archived scalar decoder with its original base. Do not refit on the calibration labels.
    assert s in PHASES
    z=state(t,s);n=len(z['ix']);k=z['p'].shape[-1]
    if not catalog()[t]:return dict(x=np.empty((n,0,k)),seen=np.zeros((n,0),bool))
    prior,values,y,keep,roster,_=merged(t)
    rows,current=readout(t,s)
    assert roster==rows and max(prior['end'][keep])<min(z['times'])
    x,active=infer(prior['p'][:,keep].mean(0),y[keep],values[keep],z['p'].mean(0),current['x'])
    seen=np.isfinite(current['x'])
    assert np.all(~active|seen)
    if registry()[t]:
        x2,ok=arrays(t,s)
        np.testing.assert_array_equal(result(t,s)['ids'],z['ids'])
        x=np.column_stack([x,x2]);seen=np.column_stack([seen,ok])
    assert not np.any(x[~seen])
    assert x.shape==(n,len(catalog()[t]),k)
    return dict(x=x,seen=seen)


def target(s):return HOME/s/'complete.json'


def profile(s):
    return dict(training=sha(PREPARED),spec=cfg(),metadata=metadata(s),delivered=sha(note(s,0)))


def prepare(s):
    assert s in PHASES
    f=target(s);spec=profile(s);tic=monotonic()
    if f.exists():
        for t in TASKS:now(t,s)
        return
    files={}
    for t in TASKS:
        p=f.parent/(t+'.json');q=p.with_suffix('.npz')
        if not p.exists():
            a=load_signals(t,s)
            write_file(q,a)
            publish(p,dict(spec=spec,file=sha(q)))
        m=read(p);assert m['spec']==spec and m['file']==sha(q)
        files[t]=sha(p)
        print(utc(),s,t,round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=spec,files=files,seconds=monotonic()-tic,utc=utc()))


@lru_cache(14)
def now(t,s):
    f=target(s);p=f.parent/(t+'.json');q=p.with_suffix('.npz')
    a=read(f);m=read(p)
    assert a['spec']==profile(s)==m['spec']and a['files'][t]==sha(p)and m['file']==sha(q)
    with np.load(q,allow_pickle=False)as v:return dict(v)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('training',*PHASES));a=p.parse_args()
    if a.step=='training':build()
    else:prepare(a.step)
