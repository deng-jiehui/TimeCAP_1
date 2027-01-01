"""Forward-only calibration of the shared evidence reader. Cache tentative changes BEFORE action learning."""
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
from value_byline import HOME as SHELF
from value_bench import (GRADED,key_,codes,ratings,READINGS,VARS,reports,retrieved,AUTO,PROPOSALS,
              cfg as reader)
from value_repoll import benchmark,INCUMBENTS
from value_backcast import delivery,moved
from scipy.special import softmax
import value_bench,value_finder,value_repoll

PATH=SHELF/'lessons'
PHASES=('fit','cal','review')
SMOOTH=12.
EPS=1.e-6
MAXIMUM=1.
MIN_OLD=24
MAIN='conditional'
WAYS=(MAIN,'direct','presence','signed','ordinal','randomized')
PROBES=('now','past')
STEP=.001


def channels(g,method):
    """All entries are posterior masses on the *same* ordered menu of possible readings."""
    k=(g.shape[-1]-2)//2
    strong=g[...,:2*k:2]
    weak=g[...,1:2*k:2]
    pointed=strong+.5*weak
    if method=='presence':return g[...,-2:]
    if method=='ordinal':return pointed
    if method=='signed':return np.log(pointed+STEP)
    return np.concatenate((pointed,np.log(pointed+STEP),g),-1)


def extract(t,stage,v):
    raw=reports(t,stage);code=ratings(t,stage,v)
    return convert(raw,code,VARS,len(codes(t)))


def convert(raw,code,variants,n):
    assert len(raw)==len(code)
    shape=len(raw),len(variants)
    g=np.full(shape+(n,),np.nan)
    hits=np.full(shape,'',dtype='U64');cost=np.zeros(shape,int)
    for i,r in enumerate(raw):
        for j,a in enumerate(variants):
            ref=r['requests'][a]['receipt']
            if not ref:continue
            doc=r['docs'][ref]
            assert doc['ts']<r['cut'] and len(ref)<=64
            hits[i,j]=ref;g[i,j]=code[i][ref]
            cost[i,j]=int(doc['cost'])
    assert np.array_equal(np.isfinite(g).all(-1),hits!='')
    np.testing.assert_allclose(g[hits!=''].sum(-1),1.)
    status=np.array([[r['requests'][a]['lookup'][0]for a in variants]for r in raw])
    assert not np.any((status!='search')&(hits!=''))
    return g,hits,cost,status


def organize(t,s,v,source=extract):
    h,z=history(t,s)
    seq=previous(s)+(s,)
    ix=np.concatenate([state(t,r)['ix']for r in seq])
    clock=np.r_[h['times'],z['times']]
    assert np.all(np.diff(clock)>=0)
    w=np.searchsorted(ix,np.r_[h['ix'],z['ix']])
    np.testing.assert_equal(ix[w],np.r_[h['ix'],z['ix']])
    all_=[source(t,r,v)for r in seq]
    values=[np.concatenate(rows,axis=0)[w]for rows in zip(*all_)]
    return h,z,*values


def prior_values(g,clock):
    # Never substitute from the same target or a different query.
    x=np.full_like(g,np.nan)
    for j in range(g.shape[1]):
        good=np.flatnonzero(np.isfinite(g[:,j]).all(-1))
        at=clock[good].searchsorted(clock,side='left')-1
        x[at>=0,j]=g[good[at[at>=0]],j]
    return x


def coordinates(h,z,before,here,method):
    x=channels(before,method);u=channels(here,method)
    n,j,k=x.shape
    a,b=x.reshape(n,-1),u.reshape(len(u),-1)
    v,valid=normal(a,b)
    if method!='direct':
        v=residual(h['context'],controls(z),v,valid)
    else:v=np.where(valid,v,0.)
    return v.reshape((len(v),j,k))


def effect(p,y,a,u,method,weight=SMOOTH):
    n,m=a.shape;k=p.shape[-1]
    if method=='signed':
        # A monotone readout cannot reverse the meaning of a class letter.
        signal=a-a.mean(1,keepdims=True);d=u-u.mean(1,keepdims=True)
        grad=np.sum((np.eye(k)[y]-p)*signal)
        curvature=np.sum(p*signal**2)-np.sum((p*signal).sum(1)**2)
        return d*max(0.,grad/(weight+curvature))
    if method=='randomized':
        y=y[np.random.default_rng(SEED).permutation(n)]
    grad=a.T@(np.eye(k)[y]-p)
    fisher=p[:,:,None]*np.eye(k)-p[:,:,None]*p[:,None,:]
    hess=np.einsum('ni,nj,nab->iajb',a,a,fisher,optimize=True).reshape(m*k,m*k)
    beta=np.linalg.solve(hess+weight*np.eye(m*k),grad.ravel()).reshape(m,k)
    return u@beta


def propose(h,z,raw,way,when):
    n=len(h['ix']);past=raw[:n]
    now=raw[n:]if when=='now'else prior_values(raw,np.r_[h['times'],z['times']])[n:]
    q=coordinates(h,z,past,now,way)
    valid=np.isfinite(now).all(-1)&np.isfinite(raw[n:]).all(-1)
    d=np.zeros((*valid.shape,h['p'].shape[-1]))
    for j in range(len(valid[0])):
        good=np.isfinite(past[:,j]).all(1)
        if good.sum()<MIN_OLD or len(np.unique(h['y'][good]))<2:continue
        shift=effect(h['p'][good],h['y'][good],q[:n,j][good],q[n:,j],way)
        offset=shift-shift.mean(-1,keepdims=True)
        d[:,j]=np.where(valid[:,j,None],offset/np.maximum(1.,np.max(abs(offset),-1,keepdims=True)/MAXIMUM),0.)
    assert np.isfinite(d).all()
    return d


def tag(s,v):return PATH/v/s/'complete.json'


def settings(s,v):
    clock=previous(s)+(s,)
    return dict(code=sha(Path(__file__)),stage=s,view=v,actions=list(VARS),estimates=list(WAYS),
        records=[sha(key_(GRADED,r,v))for r in clock],issuance=[sha(retrieved(r))for r in clock],
        hashes=[sha(Path(m.__file__))for m in (value_bench,value_finder,value_assimilate)],
        base=sha(STAMP),bounds=MAXIMUM,seed=SEED,seeds=list(SEEDS),ridge=SMOOTH,support=MIN_OLD)


def construct(t,s,v,source=extract):
    h,z,g,ids,cost,status=organize(t,s,v,source)
    n=len(h['ix']);seen=ids[n:]!=''
    out=dict(ids=z['ids'],ix=z['ix'],cutoff=h['end'].max(),history=h['ix'],
             status=status[n:],receipt=ids[n:],cost=cost[n:],observed=seen,read=g[n:])
    for method in WAYS:
        for control in PROBES:
            if control=='past'and method!=MAIN:continue
            out[method+'_'+control]=propose(h,z,g,method,control)
    return out


def compile_(s,v):
    f=tag(s,v);cfg=settings(s,v);tic=monotonic()
    if f.exists():
        for t in informative():get(t,s,v)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in sorted(informative()):
        file=f.parent/(t+'.json');loc=file.with_suffix('.npz')
        if not file.exists():
            pack=construct(t,s,v)
            if loc.exists():
                with np.load(loc,allow_pickle=False)as d:
                    for k,q in pack.items():np.testing.assert_equal(d[k],q)
            else:save_npz(loc,**pack)
            publish(file,dict(config=cfg,sha=sha(loc),utc=utc()))
        entry=read(file)
        assert cfg==entry['config'] and sha(loc)==entry['sha']
        files[t]=sha(file)
        print(utc(),t,s,v,round(monotonic()-tic,2))
    publish(f,dict(config=cfg,files=files,utc=utc(),seconds=monotonic()-tic))


@lru_cache(42)
def get(t,s,v):
    f=tag(s,v);p=f.parent/(t+'.json');q=p.with_suffix('.npz')
    m=read(f);row=read(p)
    assert m['config']==row['config']==settings(s,v)and m['files'][t]==sha(p)and sha(q)==row['sha']
    with np.load(q,allow_pickle=False)as fd:d=dict(fd)
    z=state(t,s)
    np.testing.assert_equal(z['ids'],d['ids'])
    assert d['cutoff']<min(z['times'])
    return d


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PHASES);p.add_argument('view',choices=READINGS,nargs='+')
    a=p.parse_args()
    for v in a.view:compile_(a.stage,v)
