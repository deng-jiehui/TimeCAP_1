"""Counterfactual gains for different articles from one publisher class at one forecast time.
Fit a common reader on earlier days only. One day has one training vote, regardless of news volume.
"""
from value_evidencepower import (SEED,SEEDS,TASKS,SETUP,sha,read,publish,table,save_npz,Path,digest,
     monotonic,utc,np,ArgumentParser,Counter,defaultdict,lru_cache,EARLY,TRAIN,CLOSE,informative,
     batches,sequence,EPSILON,REGULARIZATION,PENALTY,ENOUGH,UNIT,MAXIMUM,condition,solve)
from value_titleclock import (ROOT,WORDS,WHEN,PLANNED,normalize,volume,catalog,receipt,rows,note as headerfile)
from value_bodyresponse import prior,direction
from value_bodytrade import ROUTES,PRIOR,PRIMARY,CLOUD,base,PHASES
from value_clockprecision import TOL
from value_phraseplanseq import early
from value_assimilate import state
from value_backcast import moved,delivery,absent
from value_check import metrics
from value_trials import strict
from value_searchrevision import START,TRAIN_WIDTH
import value_titleclock,value_evidencepower,value_clockprecision

HOME=ROOT/'within'
HEAD='header'
BODY='X'
VIEWS=(HEAD,BODY,WHEN,WORDS)
RANK=(WORDS,BODY)
STAGES=(EARLY,TRAIN,*PHASES)
FITSTAGES=(EARLY,TRAIN)


# The first saved training arrays used the same features. Its redundant guard in members()
# checked the clock embedding instead of the raw timestamp. Recheck every record before reuse.
OLD_CHECK='2acca6944602ac45fca5e7ffb6b4faf667354d87c57f4b7cd909c7e50dcbf350'


def start(n):return n*START//TRAIN_WIDTH


def guard(d,records):
    times=d['when']
    assert times.ndim==1 and times.dtype.kind in 'ui'
    np.testing.assert_array_equal(times,[v['time']for v in records])
    pos=np.repeat(np.arange(len(d['cut'])),np.diff(d['first']))
    np.testing.assert_array_equal(pos,[v['at']for v in records])
    assert (times<d['cut'][pos]).all()
    return times


@lru_cache(14)
def material(t,s):
    d=volume(t,s)
    parts=rows(t,s);r=catalog(s)['tasks'][t]['rows']
    x=d|parts|dict(issued=guard(d,r),kind=np.asarray([v['kind'] for v in r]))
    assert len(x['kind'])==len(x['owner']) and len(x['first'])==1+len(x['ix'])
    return x


def indices(t):
    _,ix=early(t);_,q,_=prior(t)
    return {EARLY:ix,TRAIN:q}


def members(a,tag,ix):
    out=[]
    for i in ix:
        j=np.arange(a['first'][i],a['first'][i+1])
        k=j[a['kind'][j]==tag]
        assert not a['planned'][k].any()and np.all(a['issued'][k]<a['cut'][i])
        out.append(k)
    return out


@lru_cache(7)
def channels(t):
    if t not in informative():return []
    x=material(t,EARLY);ix=indices(t)[EARLY]
    return [q for q in sorted(set(x['kind'])-{PLANNED})if
           sum(len(r)>=2 for r in members(x,q,ix))>=ENOUGH]


def packets(d,ids,view):
    # Identical documents, even if repeated, cannot create numerical variation.
    pts=np.full((len(ids),d[view].shape[1]),np.nan)
    for i,j in enumerate(ids):
        if len(j):pts[i]=normalize(d[view][j].mean(0,dtype=np.float64))
    return pts


def train(p,y,x):
    ok=np.isfinite(x).all(1);n=int(ok.sum())
    if n<ENOUGH:return None
    c=condition(p[ok]);v=x[ok];q=p.shape[1]
    assert min(y[ok])>=0 and v.dtype==np.float64
    penalty=np.diag([0.]+[REGULARIZATION]*(c.shape[1]-1))
    expect=solve(c.T@c+penalty,c.T@v,assume_a='pos')
    residual=v-c@expect;scale=np.sqrt(np.sum(residual**2)/n)
    if scale<TOL:return None
    h=residual/scale
    curvature=(1.-(p[ok]**2).sum(1))/(q-1)
    normal=h*np.sqrt(curvature)[:,None]
    grad=h.T@(np.eye(q)[y[ok]]-p[ok])
    proj=solve(normal@normal.T+PENALTY*np.eye(n),normal@grad,assume_a='pos')
    coef=(grad-normal.T@proj)/(PENALTY*scale)
    coef-=coef.mean(1,keepdims=True)
    return coef,expect@coef


def predict(fitted,p,v):
    step=np.zeros((len(p),p.shape[1]))
    ok=np.isfinite(v).all(-1)
    if fitted is None or not ok.any():return step
    w,c=fitted
    delta=v[ok].astype(float)@w-condition(p[ok])@c
    step[ok]=delta/np.maximum(1.,np.max(np.abs(delta),axis=-1,keepdims=True)/MAXIMUM)
    assert np.isfinite(step).all() and (np.abs(step)<=MAXIMUM+EPSILON).all()
    return step


def frame(t,s):
    z,pre,late,seq,p,y,ends=sequence(t);early_n=len(pre)
    if s==EARLY:
        a=state(t,s);j=pre[start(early_n):]
        observed=np.arange(start(early_n),early_n)
    elif s==TRAIN:
        a=z;j=late;observed=np.arange(early_n,len(seq))
    else:
        a=state(t,s);j=np.arange(len(a['ix']))
        assert ends.max()<min(a['times'])
        observed=None
    return a,j,observed,dict(p=p,y=y,ends=ends,ix=indices(t))


def slices(s,z,j,at,h):
    if s in PHASES:
        yield np.arange(len(h['y'])),np.arange(len(j))
    else:
        for i in range(0,len(j),UNIT):
            batch=np.arange(i,min(i+UNIT,len(j)))
            cutoff=int(z['times'][j[batch]].min())
            ready=np.flatnonzero(h['ends']<cutoff)
            assert ready.max()<min(at[batch])
            yield ready,batch


def plan(t,s,tag):
    z,j,at,h=frame(t,s);a=material(t,s)
    rows=members(a,tag,j);lens=np.array(list(map(len,rows)))
    docs=np.concatenate(rows)
    ind=np.repeat(np.arange(len(j)),lens)
    ptr=np.r_[0,lens.cumsum()]
    r=h['ix']
    earlier=[EARLY]if s==EARLY else list(FITSTAGES)
    prior_docs={k:members(material(t,k),tag,r[k])for k in earlier}
    parts=dict(ix=j,ptr=ptr,doc=docs,clock=z['times'][j])
    for view in VIEWS:
        x=np.concatenate([packets(material(t,k),prior_docs[k],view) for k in earlier])
        current=packets(a,rows,view)
        step=np.zeros((len(docs),h['p'].shape[-1]))
        combined=np.zeros((len(j),h['p'].shape[-1]))
        for before,batch in slices(s,z,j,at,h):
            cut=z['times'][j[batch]].min()
            assert h['ends'][before].max()<cut and max(before)<len(x)
            model=train(h['p'][before],h['y'][before],x[before])
            loc=np.arange(ptr[batch.min()],ptr[batch.max()+1])
            p=z['p'].mean(0)[j]
            step[loc]=predict(model,p[ind[loc]],a[view][docs[loc]])
            combined[batch]=predict(model,p[batch],current[batch])
        parts[view]=step
        parts[view+'_set']=combined
    return parts


def returns(z,ix,step,y):
    assert (y>=0).all()and len(y)==len(ix)
    p=z['p'][:,ix]
    new=moved(p,step[None])
    before=z['pred'][:,ix]
    after=(z['off'][:,ix]+z['slope'][:,ix]*new).argmax(-1)
    truth=np.eye(new.shape[-1])[y][None]
    loss=(.5*((p-truth)**2-(new-truth)**2)).sum(-1).mean(0)
    net=((after==y).astype(float)-(before==y).astype(float)).mean(0)
    return loss,net


def centered(x,ptr):
    # Compare the selected article with another on the very same date.
    out=np.zeros_like(x,dtype=float)
    for a,b in zip(ptr,ptr[1:]):
        if b>a:out[a:b]=x[a:b]-x[a:b].mean(0)
    return out


def analysis(t,s,d,tag):
    assert s in FITSTAGES
    z,j,at,h=frame(t,s)
    np.testing.assert_array_equal(d['ix'],j)
    y=h['y'][at];ptr=d['ptr'];sizes=np.diff(ptr);pos=np.repeat(np.arange(len(j)),sizes)
    ow=np.divide(1.,sizes,out=np.zeros(len(j)),where=sizes>0)[pos]
    item={}
    for view in VIEWS:
        g,n=returns(z,j[pos],d[view],y[pos]);batch,bnet=returns(z,j,d[view+'_set'],y)
        item[view]=dict(gain=g,net=n,center=centered(g,ptr),switch=centered(n,ptr),
                        all_gain=batch,all_net=bnet)
    for view in VIEWS:
        result=item[view]
        clock=item[WHEN]
        prefer=result['center']-clock['center']
        yield dict(task=t,phase=s,group=str(tag),reader=view,windows=len(j),found=int((sizes>0).sum()),
                 multi=int((sizes>1).sum()),documents=len(pos),news_gain=float(ow@result['gain']),
                 news_net=float(ow@result['net']),all_gain=float(result['all_gain'].sum()),
                 all_net=float(result['all_net'].sum()),spread=float(ow@np.abs(result['center'])),
                 after_clock=float(ow@np.abs(prefer)),net_variation=float(ow@np.abs(result['switch'])))


def folder(s):return HOME/s/'complete.json'


def inputs(s):
    stages=[EARLY]if s==EARLY else list(dict.fromkeys((EARLY,TRAIN,s)))
    return dict(seed=SEED,seeds=list(SEEDS),script=sha(Path(__file__)),scope=s,setup=sha(SETUP),
            views=list(VIEWS),penalty=PENALTY,controls=REGULARIZATION,minimum=ENOUGH,step=UNIT,
            warm=[START,TRAIN_WIDTH],cap=float(MAXIMUM),neutral=float(TOL),
            archive=[sha(receipt(v))for v in stages],headers=[sha(headerfile(v))for v in stages],
            code=[sha(Path(m.__file__))for m in (value_titleclock,value_evidencepower,value_clockprecision)])


def accepted(s,spec):
    current=inputs(s)
    return spec==current or (s in FITSTAGES and spec==dict(current,script=OLD_CHECK))


def sealed(t,s):
    f=folder(s);flag=f.parent/(t+'.json');dest=flag.with_suffix('.npz')
    x=read(f);assert accepted(s,x['spec']) and x['files'][t]==sha(flag)and read(flag)['file']==sha(dest)
    assert read(flag)['spec']==x['spec']
    material(t,s)
    with np.load(dest,allow_pickle=False)as a:return dict(a)


def decode(z,key):
    prefix=key+'__'
    return {k[len(prefix):]:v for k,v in z.items() if k.startswith(prefix)}


def run(s):
    tic=monotonic();cfg=inputs(s);f=folder(s)
    if f.exists():
        for t in TASKS:sealed(t,s)
        return
    files={};summaries=[]
    for t in TASKS:
        tag=f.parent/(t+'.json');dest=tag.with_suffix('.npz')
        if not tag.exists():
            report_=[];pack={}
            for name in channels(t):
                d=plan(t,s,name)
                if s in FITSTAGES:report_.extend(analysis(t,s,d,name))
                pack.update({name+'__'+k:v for k,v in d.items()})
            if dest.exists():
                with np.load(dest,allow_pickle=False)as x:
                    for k,v in pack.items():np.testing.assert_array_equal(v,x[k])
            else:save_npz(dest,**pack)
            publish(tag,dict(spec=cfg,file=sha(dest),report=report_))
        row=read(tag)
        assert row['spec']==cfg and row['file']==sha(dest)
        files[t]=sha(tag);summaries+=row['report']
        print(utc(),t,s,len(channels(t)),round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,files=files,report=table(f.with_suffix('.csv'),summaries)if summaries else None,
                   seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=STAGES);run(p.parse_args().stage)
