"""Index of actionable fields and their rolling realized rewards, never of future observations."""
from value_boundarywalk import (SEED,SEEDS,TASKS,SPEC,SETUP,OUT,np,sha,read,Path,publish,table,utc,DAY,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,data,save_npz,informative,ROOT,state,
    packet,eligible,inventory,MAXLEN,OBSERVER,REFERENCE,CLOCKS,VERTICAL,POINTS,PHASES,EARLY,TRAIN,CLOSE,
    FITSTAGES,PRIOR,PRIMARY,CLOUD,ROUTES,base,metadata,MAXIMUM,TOL,EPSILON,ENOUGH,UNIT,REGULARIZATION,
    cutoff,start,result,note,INDEPENDENT,COMBINED,UNIQUE,TITLE,training,stats,vote,moved,posterior)
from value_presspolicy import coefficient,passage,score,correct
from value_linecredit import bids,possible,FIX,LEARN as PURCHASE
from value_purchases import weights,value
from value_meaningbank import signature,normalize,query,storage,vi,META
from value_casebook import CONTRACT,frequency
from value_data import fixed
import value_boundarywalk,value_presspolicy,value_linecredit,value_purchases,value_casebook

AREA=ROOT/'targeted'
INDEX=AREA/'catalogue.json'
DESCRIPTORS='forecast_event_dimensions'
VALUE=AREA/'rolling'
TYPES={POINTS:('average','peak'),VERTICAL:('median','last')}
# The final four derivative fields describe the entire measurement window in both representations.
REPEATED={VERTICAL:tuple(range(4,8))}
METHODS=(PRIOR,PRIMARY)
VERSIONS=(TRAIN,*PHASES)
OBS=(COMBINED,TITLE,INDEPENDENT,UNIQUE)


def styles(d):
    fields=OBSERVER[d['kind']]
    repeat=REPEATED.get(d['kind'],())
    for k,aggregation in enumerate(TYPES[d['kind']]):
        for j,field in enumerate(fields):
            if k and j in repeat:continue
            if j in repeat:aggregation_='within window'
            else:aggregation_=aggregation
            item=aggregation_+' '+field
            topic=d['name']+' '+item
            yield dict(unit=d['unit'],instrument=d['name'],topic=topic,field=field,kind=d['kind'],
                  operator=aggregation_,column=k*len(fields)+j,region=d['region'],
                  description=item+' from '+d['title'])


def candidates(t):
    if t not in informative():return []
    old=inventory(t,EARLY,0)
    d=result(t,EARLY)
    r,items=eligible(t,EARLY,0)
    assert np.array_equal(r,d['ix'])and np.array_equal(old['ids'],d['ids'])
    until=d['clocks'][start(len(r))];found={}
    for clock,batch in zip(d['clocks'],items):
        if clock>=until:continue
        for product,j in batch:
            source=packet(product)[j]
            assert source['at']<until
            if source['unit']in found:continue
            found[source['unit']]=list(styles(source))
    return [v for k,items in sorted(found.items())for v in items]


def config():
    return dict(script=sha(Path(__file__)),history=sha(note(EARLY,0)),seed=SEED,seeds=list(SEEDS),
          eligible=sorted(informative()),papers=sha(SETUP),repeated={k:list(v)for k,v in REPEATED.items()},
          linked=[sha(Path(m.__file__))for m in
            (value_boundarywalk,value_presspolicy,value_linecredit,value_purchases,value_casebook)])


def build():
    tic=monotonic();cfg=config()
    if INDEX.exists():registry();return
    lookup={t:candidates(t)for t in TASKS}
    for t,l in lookup.items():
        assert len(l)==len({d['topic']for d in l})
        print(utc(),t,len(l),flush=True)
    publish(INDEX,dict(spec=cfg,fields=lookup,vocabulary=digest(lookup),seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def registry():
    a=read(INDEX)
    assert a['spec']==config()and a['vocabulary']==digest(a['fields'])
    return a['fields']


def corpus():
    return sorted({r['description']for v in registry().values()for r in v}|
       {query(SPEC[t]['question']) for t in TASKS if registry()[t]})


def marker():return META/(DESCRIPTORS+'.json')


def embed(physical):
    assert physical in (0,1)
    # Physical 0/1 correspond to CUDA 2/3. The common backend also verifies the assigned RTX 3090.
    with storage():vi.ingest(DESCRIPTORS,corpus(),physical,config())


@lru_cache(1)
def vectors():
    assert read(marker())['spec']['training']==config()
    with storage():return vi.check_vectors(corpus(),marker())


@lru_cache(7)
def matrix(t):
    return np.array([vectors()[signature(a['description'])]for a in registry()[t]],np.float32).reshape(-1,1024)


@lru_cache(21)
def locations(t,s,lag=0):
    # One request for one feature, using its address in the catalogue known before the fitting period.
    d=result(t,s,lag);spec=registry()[t];n=len(d['ix'])
    j=np.full((n,len(spec)),-1,int)
    rows=defaultdict(list)
    for k,item in enumerate(spec):rows[item['unit']].append(k)
    for unit,c in rows.items():
        refs=np.flatnonzero(d['unit']==unit)
        pos=d['pos'][refs]
        assert len(set(pos))==len(refs)
        j[np.ix_(pos,c)]=refs[:,None]
    key=np.array([a['column']for a in spec],int)
    return j,key


def assignments(t,s,lag,keys,view=INDEPENDENT):
    # Negative ids denote no query. Missing documents consume the request but always have zero correction.
    d=result(t,s,lag);j,c=locations(t,s,lag)
    assert len(keys)==len(d['ix'])and np.all((keys>=-1)&(keys<len(c)))and view in OBS
    p,i=np.nonzero(keys>=0)
    cols=keys[p,i];physical=np.full(keys.shape,-1,int);feature=physical.copy()
    physical[p,i]=j[p,cols];feature[p,i]=c[cols]
    q=physical>=0
    y=np.zeros((*keys.shape,d[COMBINED].shape[1]))
    if view==INDEPENDENT:y[q]=d[view][physical[q],feature[q]]
    else:y[q]=d[view][physical[q]]
    assert not np.any(y[~q])
    return physical,feature,y


def experience(t,s):
    assert s in FITSTAGES and t in informative()
    d=result(t,s);z=state(t,s);ix=d['ix'];j,k=locations(t,s)
    requests=np.broadcast_to(np.arange(len(k)),j.shape)
    ids,field,x=assignments(t,s,0,requests)
    assert np.array_equal(j,ids)
    p=z['p'][:,ix];z0=z['pred'][:,ix];truth=training(t)[z['ix'][ix]]
    label=np.eye(p.shape[-1])[truth]
    proposed=moved(p[:,:,None,:],x[None])
    motion=np.max(abs(x),axis=-1)>TOL
    diff=np.where(motion[None,:,:,None],proposed-p[:,:,None,:],0.)
    num=np.sum(diff*(label[None,:,None,:]-p[:,:,None,:]),axis=-1).mean(0)
    den=(diff**2).sum(-1).mean(0)
    pred=(z['off'][:,ix,None,:]+z['slope'][:,ix,None,:]*(p[:,:,None,:]+diff)).argmax(-1)
    net=(1.*(pred==truth[None,:,None])-1.*(z0==truth[None,:])[:,:,None]).mean(0)
    category=p.mean(0).argmax(-1)
    sign=np.sign(x[np.arange(len(p[0])),:,category])
    assert np.all(~motion|(ids>=0))and np.all(net[~motion]==0)
    return dict(ix=ix,clocks=d['clocks'],ids=z['ids'][ix],end=d['ends'],paid=d['paid'],net=net,
        numerator=num,denominator=den,sign=sign,brier=num-.5*den,active=motion,seen=ids>=0,
        p=p.mean(0),correct=(z0==truth).mean(0),truth=truth)


def book(s):return VALUE/s/'complete.json'


def recipe(s):
    return dict(seed=SEED,seeds=list(SEEDS),input=sha(note(s,0)),terms=sha(INDEX),script=sha(Path(__file__)))


def price(s):
    assert s in FITSTAGES
    tic=monotonic();files={};cfg=recipe(s)
    if book(s).exists():
        for t in TASKS:history(t,s)
        return
    rows=[]
    for t,actions in registry().items():
        if not actions:continue
        f=VALUE/s/(t+'.json');p=f.with_suffix('.npz')
        if not f.exists():
            x=experience(t,s);valid=x['paid']
            if not p.exists():save_npz(p,**x)
            else:
                with np.load(p,allow_pickle=False)as stored:
                    for k,v in x.items():np.testing.assert_array_equal(v,stored[k])
            scale=x['brier'][valid].sum(0);net=x['net'][valid].sum(0)
            reports=[dict(task=t,arm=i,key=a['topic'],nominal=int(valid.sum()),seen=int(x['seen'][valid,i].sum()),
                 responses=int(x['active'][valid,i].sum()),gain=float(scale[i]),net=float(net[i]))
                     for i,a in enumerate(actions)]
            publish(f,dict(spec=cfg,values=sha(p),data=reports))
        a=read(f)
        assert a['spec']==cfg and sha(p)==a['values']
        files[t]=sha(f);rows+=a['data']
        print(utc(),s,t,len(a['data']),round(monotonic()-tic,1),flush=True)
    publish(book(s),dict(spec=cfg,files=files,reports=table(book(s).with_suffix('.csv'),rows),
             utc=utc(),seconds=monotonic()-tic))


@lru_cache(15)
def history(t,s):
    a=read(book(s));assert a['spec']==recipe(s)
    if not registry()[t]:return {}
    f=VALUE/s/(t+'.json');m=read(f);p=f.with_suffix('.npz')
    assert a['files'][t]==sha(f)and m['spec']==a['spec']and m['values']==sha(p)
    with np.load(p,allow_pickle=False)as v:return dict(v)


def slice_(h,keep):
    return {k:x[keep]for k,x in h.items()}


def disclosed(t,s):
    if not registry()[t]:return {}
    steps=(EARLY,)if s==TRAIN else FITSTAGES
    h=[history(t,r)for r in steps]
    d={k:np.concatenate([a[k]for a in h])for k in h[0]}
    keep=d['paid']
    out=slice_(d,keep)
    assert len(set(out['ids']))==len(out['ids'])and np.all(np.diff(out['clocks'])>=0)
    assert np.all(out['end']<min(state(t,s)['times']))
    return out


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('prepare','embed',*FITSTAGES))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.step=='prepare':build()
    elif a.step=='embed':embed(a.physical)
    else:price(a.step)
