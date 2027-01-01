"""Learn which decision a source can inform. The complement of a restricted event is held fixed."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_sensors import (PORT,INVENTORY,MEASURE,BULLETIN,CONTRACT,CALENDAR,
      load as measurements,merge,document)
from value_speechbank import SIGN,source,channels,vocabulary,transfer,evidence
from value_witnesses import trends
from scipy.special import expit,logit
from itertools import combinations
import value_sensors,value_speechbank,value_witnesses

FOLDER=PORT/'targets'
DESCRIPTOR='as-issued coverage'
AXES=('fit','cal','review')
SMOOTH=4.
EPS=1.e-8
CAP=2.
COSTS=8.
MINIMUM=24
SCALE=10.
MEAN='excess'
MARGINAL='raw'


def partitions(k):
    """All unordered splits of any subset. Categorical; no domain-specific label semantics."""
    for total in range(k,1,-1):
        for members in combinations(range(k),total):
            for size in range(1,total//2+1):
                for a in combinations(members,size):
                    b=tuple(j for j in members if j not in a)
                    if size*2==total and a>b:continue
                    yield a,b


def matrix(k):
    classes=np.eye(k)
    return np.array([[classes[list(q)].sum(0)for q in part]for part in partitions(k)])


def proportions(p):
    k=p.shape[-1];m=matrix(k)
    pr=p@m.reshape(-1,k).T
    pr=pr.reshape(*p.shape[:-1],len(m),2)
    mass=pr.sum(-1)
    return np.divide(pr[...,0],mass,out=np.full_like(mass,.5),where=mass>EPS),mass


def move(p,axis,step):
    # axis and step can be arrays broadcastable to p without the class dimension.
    mask=matrix(p.shape[-1])[np.asarray(axis)]
    l,r=mask[...,0,:],mask[...,1,:]
    a=(p*l).sum(-1);b=(p*r).sum(-1)
    diff=np.clip(step,-CAP,CAP)
    ratio=np.exp(diff)
    altered=p*(1.+l*(ratio[...,None]-1.))
    norm=(a+b)/(a*ratio+b).clip(min=EPS)
    q=altered*(1.+(l+r)*(norm[...,None]-1.))
    on=(a>EPS)&(b>EPS)&(diff!=0.)
    return np.where(on[...,None],q,p)


def wordfeeds(t,h):
    d=source()
    for channel in channels(t,h):
        ids=vocabulary(t,channel,h)
        if not ids:continue
        terms=d['tokens'][ids].tolist()
        row=transfer(t,channel)
        x=evidence(t,channel,ids)
        yield document(DESCRIPTOR,channel,channel+' archive body coverage','report share through cutoff',
                terms,x,row['at'],row['id'],'postings/'+channel,1)


@lru_cache(7)
def inventory(t):
    h,_=history(t,'fit')
    sheets=bank(t),measurements(t)
    # Article token counts for the newest paragraph and whole-body rates are distinct observations.
    pages=[];group=[];x=[];at=[];refs=[]
    for d in wordfeeds(t,h):
        x.append(d.pop('x'));at.append(d.pop('at'));refs.append(d.pop('receipt'))
        group.extend([len(pages)]*x[-1].shape[1]);pages.append(d)
    if pages:
        sheets+=( (pages,dict(ids=data(t)['ids'],group=np.array(group),x=np.column_stack(x),
                              at=np.column_stack(at),receipt=np.column_stack(refs))), )
    return merge(t,sheets)


def brief(t):
    meta,r=inventory(t);columns=[]
    for i,d in enumerate(meta):
        for j,w in enumerate(d['terms']):
            assert r['group'][len(columns)]==i
            columns.append(dict(j=len(columns),source=i,term=w,issuer=d['issuer'],axis=d['axis'],
              origin=d['origin'],title=d['title'],kind=d['topic'],expense=d['expense']))
    return columns


def standardized(h,z,w):
    ix=h['ix'];future=z['ix']
    prev=data_offsets(h['times'],z['times'])
    index=np.r_[ix,future]
    # Identical cutoff ties go back to the previous distinct cutoff, including at a stage boundary.
    q=w[index]
    x,ok=normal(q[:len(ix)],q[len(ix):])
    m=len(ix)
    v=residual(h['context'],controls(z),x,ok)
    older=np.where((prev>=0)[:,None],q[prev],np.nan)
    f,active=normal(q[:m],older[m:])
    g=residual(h['context'],controls(z),f,active)
    return dict(raw=x,excess=v,past=g[m:],previous_raw=f[m:],visible=ok,was=active[m:],prev=index[prev[m:]])


def data_offsets(a,b):
    all_=np.concatenate((a,b))
    assert np.all(np.diff(all_)>=0)
    i=all_.searchsorted(all_,'left')-1
    assert np.all(all_[np.maximum(i[len(a):],0)]<b)
    return i


def signal(p,y):
    k=p.shape[-1]
    target=np.eye(k)[y]
    q,m=proportions(p)
    r,u=proportions(target)
    return (r-q)*u,q*(1.-q)*u,q*(1.-q)*m


def fit(x,ok,p,y):
    residual_,curvature,expected=signal(p,y)
    gradient=x.T@residual_
    hessian=(x*x).T@curvature
    info=(x*x).T@expected
    valid=ok.sum(0)[:,None]
    gain=gradient/(SMOOTH+hessian)
    score=gradient/np.sqrt(SMOOTH+hessian)
    return dict(score=score,gain=gain,n=valid,hessian=hessian,info=info)


def fit_periods(x,valid,h,stage):
    rows=[fit(x[part],valid[part],h['p'][part],h['y'][part])for part in
            (stage==j for j in range(int(stage.max())+1))]
    return {k:np.stack([r[k]for r in rows])for k in rows[0]}


def record(t,s):
    h,z=history(t,s);n=len(h['ix'])
    meta,r=inventory(t)
    d=standardized(h,z,r['x']);per=trends(t,h['ix'])
    assert len(per)==n and np.max(per)==AXES.index(s)
    assert np.all(h['end']<np.min(z['times']))
    all_={};available=d['visible'][:n]
    for kind in (MEAN,MARGINAL):
        x=d[kind][:n]
        for k,a in fit(x,available,h['p'],h['y']).items():all_[kind+'_'+k]=a
        for k,a in fit_periods(x,available,h,per).items():all_[kind+'_by_'+k]=a
    arrays=dict(ids=z['ids'],ix=z['ix'],hp=h['p'],hy=h['y'],at=h['ix'],era=per,**all_,**d)
    return arrays,brief(t)


def mark(s):return FOLDER/s/'complete.json'


def params(s):
    return dict(stage=s,seed=SEED,seeds=list(SEEDS),src=sha(Path(__file__)),background=sha(records(s)),
          catalog=sha(INVENTORY),atlas=sha(BOOK),preflight=sha(STAMP),text=sha(SIGN),ridge=SMOOTH,
          max_shift=CAP,support=MINIMUM,components=[sha(Path(mod.__file__))for mod in
            (value_witnesses,value_assimilate,value_atlas,value_sensors,value_speechbank)])


def issue(s):
    now=monotonic();f=mark(s);cfg=params(s)
    if f.exists():
        for t in TASKS:load(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        dest=f.parent/(t+'.json');q=dest.with_suffix('.npz')
        if not dest.exists():
            tic=monotonic()
            d,keys=record(t,s)
            if not q.exists():save_npz(q,**d)
            else:
                with np.load(q,allow_pickle=False)as src:
                    for k,v in d.items():np.testing.assert_equal(v,src[k])
            publish(dest,dict(cfg=cfg,keys=keys,file=sha(q),utc=utc(),seconds=monotonic()-tic))
        row=read(dest)
        assert row['cfg']==cfg and row['file']==sha(q)
        files[t]=sha(dest)
        print(utc(),s,t,len(row['keys']),round(monotonic()-now,1))
    publish(f,dict(cfg=cfg,files=files,utc=utc(),seconds=monotonic()-now))


@lru_cache(21)
def load(t,s):
    f=mark(s);m=read(f);path=f.parent/(t+'.json')
    a=read(path);q=path.with_suffix('.npz')
    assert m['cfg']==a['cfg']==params(s)and sha(path)==m['files'][t]and sha(q)==a['file']
    with np.load(q,allow_pickle=False)as fd:d=dict(fd)
    np.testing.assert_array_equal(state(t,s)['ids'],d['ids'])
    return a['keys'],d


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stages',choices=AXES,nargs='+')
    for s in p.parse_args().stages:issue(s)
