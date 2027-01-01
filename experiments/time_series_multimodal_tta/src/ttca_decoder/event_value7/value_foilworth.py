"""Compute each counterclaim's marginal utility on the same issued forecast using settled histories only."""
from value_foilread import (ROOT,VAULT,DAY,SEED,SEEDS,TASKS,SPEC,Path,read,sha,utc,digest,publish,table,
       ArgumentParser,monotonic,defaultdict,Counter,OUT,lru_cache,query,signature,section,clean,SOURCES,
       state,previous,catalogue,archive,BOOK,CONTRACT,frequency,np,fixed,limit,history,data,vectors,
       rows,paragraph,CHECK,FLEET,GENERIC,PROMPTS,VERSIONS,options,SIDES,SELECT,SINGLE,SPLIT,AUTO,
       save_npz,current,MODES,stamp,load,vector,training,stats,posterior,vote,role,reach,brier,moved,BOUND)
import value_foilread,value_revelation

AREA=ROOT/'prices'
STAGES=('cal','review')
DIRECTIONS=('contest','defend')
RULES=(*SELECT,*DIRECTIONS)
MIN=24
EPS=1.e-9


def periods(s):return [q for q in previous(s)if q!='early']


def index(z,d,rule,j):
    if rule not in DIRECTIONS:return rule
    before=(current(z)[0]==d['focus'][j])
    positive=~before if rule=='contest'else before
    return np.where(positive,SELECT.index('plus'),SELECT.index('minus'))


def column(z,d,rule,mode):
    i=MODES.index(mode)
    if rule in SELECT:return d['correction'][i,:,:,SELECT.index(rule)]
    return np.stack([d['correction'][i,np.arange(len(z['ix'])),j,index(z,d,rule,j)]
          for j in range(len(d['layout']))],axis=1)


def fast(a,y,k):
    # [seed, sample, action]. Same convention for unsupported classes as the benchmark.
    f=np.zeros((a.shape[0],a.shape[2]))
    for c in range(k):
        hit=a==c
        truth=(y==c)[None,:,None]
        f+=2.*(hit&truth).sum(1)/(hit.sum(1)+truth.sum(1)).clip(min=1)/k
    return f


def credit(z,idx,y,changes,focus):
    # [sample, option]. Options can only affect the declared class, with an explicit refusal at zero.
    p=z['p'][:,idx];k=p.shape[-1]
    f0=fast(z['pred'][:,idx,None],y,k)
    effect=changes*reach(z)[idx,None]
    delta=np.eye(k)[focus]*effect[:,:,None]
    posterior_=moved(p[:,:,None,:],delta)
    a=(z['off'][:,idx,None,:]+posterior_*z['slope'][:,idx,None,:]).argmax(-1)
    err=(np.eye(k)[y][None]-p)[:,:,None,:]
    diff=posterior_-p[:,:,None,:]
    g=((diff*(err-.5*diff)).sum(-1)).mean(0)
    active=np.abs(effect)>EPS
    order=current(z)[0][idx]
    same=np.where(order[:,None]==focus,1.,-1.)
    sign=np.sign(effect*same)
    used=np.where(active,sign,0.)
    fd=fast(a,y,k)-f0
    wrong=vote(z['pred'][:,idx],k)!=y
    after=vote(a,k)!=y[:,None]
    details=[]
    for j in range(len(focus)):
        sides=[]
        for side in (-1,1):
            ok=used[:,j]==side
            sides.append(dict(n=int(ok.sum()),g=float(g[ok,j].sum()),
                harm=int((~wrong&after[:,j]&ok).sum()),fix=int((wrong&~after[:,j]&ok).sum())))
        details.append(dict(n=int(active[:,j].sum()),total=len(y),gain=float(g[:,j].sum()),
            f=float(fd[:,j].mean()),seeds=fd[:,j].tolist(),risk=float(g[:,j]@g[:,j]),
            sides=sides))
    return details


def measure(t,q,s):
    z,d=load(t,q);cut=limit(t,s);idx=z['end']<cut;end=int(max(z['end'][idx]))
    assert end<cut
    y=training(t)[z['ix'][idx]]
    info=dict(period=q,n=len(y),end=end,limit=cut,digest=digest(z['ids'][idx].tolist()),
              layout=digest(d['layout']),eligible=len(np.unique(y))==z['p'].shape[-1])
    log={}
    if info['eligible']:
        for rule in RULES:
            for method in MODES:
                diff=column(z,d,rule,method)[idx]
                log[rule+'/'+method]=credit(z,idx,y,diff,d['focus'])
    return dict(**info,log=log)


def file(s):return AREA/(s+'.json')


def cfg(s):
    return dict(program=sha(Path(__file__)),inputs=[sha(stamp(q))for q in periods(s)],
       helpers=[sha(Path(m.__file__))for m in (value_foilread,value_revelation)],
       horizon=s,seed=SEED,seeds=list(SEEDS),rules=list(RULES),methods=list(MODES),minimum=MIN)


def run(s):
    dest=file(s);start=monotonic()
    if dest.exists():
        values(s);return
    assert not (OUT/'frozen.json').exists()
    experiments={}
    for t in TASKS:
        bank=[measure(t,q,s)for q in periods(s)]
        assert len({d['layout']for d in bank})==1
        experiments[t]=bank
        print(utc(),s,t,round(monotonic()-start,2))
    publish(dest,dict(spec=cfg(s),experiments=experiments,digest=digest(experiments),
        utc=utc(),seconds=monotonic()-start))


@lru_cache(2)
def values(s):
    d=read(file(s));a=d['experiments']
    assert d['spec']==cfg(s) and d['digest']==digest(a)
    return a


def learn(items):
    g=sum(r['gain']for r in items)
    n=sum(r['n']for r in items)
    m=sum(r['total']for r in items)
    f=sum(r['f']*r['total']for r in items)/max(m,1)
    byseed=sum((np.asarray(r['seeds'])*r['total']for r in items),np.zeros(len(SEEDS)))/max(m,1)
    sides=[]
    for j,sign in enumerate([-1,1]):
        b=sum(r['sides'][j]['g']for r in items)
        count=sum(r['sides'][j]['n']for r in items)
        sides.append(b>0. and count>=MIN//2)
    risk=sum(r['risk']for r in items)
    return dict(n=n,g=g,risk=np.sqrt(risk),f=f,seeds=byseed,body=np.array(sides))


def price(value,selection):
    n=value['n']
    if n<MIN:return 0.
    g=value['g'];f=value['f']
    if selection=='joint':return max(g,0.) if f>0. else 0.
    if selection=='proper':return max(g,0.)
    if selection=='class':return max(f,0.)
    if selection=='consensus':return max(g,0.)if np.min(value['seeds'])>0. else 0.
    if selection=='conservative':return max(g-value['risk'],0.)if f>0. else 0.
    raise ValueError(selection)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=STAGES)
    run(p.parse_args().stage)
