"""Credit only the part of the response that survives a state-matched substitute."""
from value_robust import (BASE,SEED,SEEDS,TASKS,ROOT,OUT,Path,sha,read,publish,table,digest,Counter,np,
   monotonic,utc,lru_cache,ArgumentParser,topics,DEPLOY,load,slot,KINDS,token,VERSION,opinions,newest,effects,
   record_ids,condition,posterior,absent,strict,freeze,review_calibration,phases,EPS,training,mark,pick,
   result,limit,priors,possible,context,policy,MIN,PERIODS,VIEWS,MODES,history,learn,modify,note,prices,
   semantic,PARENT,store,defaultdict)
from value_isolate import note as earlier,replacements,DRAWS
import value_isolate,value_robust

METHODS=('surplus','fixed','typical','dated','actual','shuffle_release')
CONTROLS=('reference','missing','matched','lag1','numbers')
GROUP=BASE/'questions'


def prices_for(t,s,part):
    z,_,_,d,m=effects(t,part)
    ids=record_ids(d,m)
    cutoff=min(limit(t,s),limit(t,'cal')if part=='fit'else limit(t,s))
    ix=np.flatnonzero(z['end']<cutoff)
    pos=np.column_stack([newest(d,ids[tuple(row['key'])],len(z['ix']))for row in topics(t,s)])[ix]
    p=z['p'][:,ix]
    y=training(t)[z['ix'][ix]]
    actual=np.eye(p.shape[-1])[y]
    groups=np.array_split(np.unique(z['times'][ix]),PERIODS)
    def split(x):return np.stack([x[np.isin(z['times'][ix],v)].sum(0)for v in groups])
    def evaluate(delta):
        shift=np.where((pos>=0)[:,:,None],delta[pos],0.)
        q=condition(p[:,:,None],shift)
        difference=.5*np.mean(np.sum((p-actual)**2,-1)[:,:,None]-((q-actual[:,None])**2).sum(-1),axis=0)
        slope=((actual-p.mean(0))[:,None]*shift).sum(-1)
        return np.stack([split(slope),split(difference)])
    known=replacements(t,part)
    assert (z['ids']==known['ids']).all()
    ref=evaluate(m['domestic'])
    controls={k:evaluate(known[k])for k in CONTROLS}
    draws=np.stack([evaluate(known['draw'+str(j)])for j in range(DRAWS)])
    mean=draws.mean(0)
    out=dict(surplus=ref-mean,fixed=ref-controls['missing'],typical=ref-controls['reference'],
             dated=controls['matched']-controls['lag1'],actual=ref,
             shuffle_release=draws[0]-draws[1:].mean(0))
    return out


def log(t,s):return GROUP/s/(t+'.json')


def settings(t,s):return dict(first=sha(note(t,s)),readers=[sha(earlier(t,p))for p in phases(s)],
          comparisons=list(METHODS),code=sha(Path(__file__)),modules=[sha(Path(m.__file__))for m in
            (value_isolate,value_robust)],seed=SEED,stage=s,task=t)


def collect(t,s):
    note_=log(t,s);f=note_.with_suffix('.npz');spec=settings(t,s)
    if not note_.is_file():
        tic=monotonic()
        assert not (OUT/'frozen.json').exists()
        d=[prices_for(t,s,phase)for phase in phases(s)]
        rows={k:np.concatenate([u[k]for u in d],axis=1)for k in METHODS}
        a,eligible=history(t,s)
        np.testing.assert_allclose(rows['actual'][0],a['domestic_full'],atol=1.e-7)
        np.testing.assert_allclose(rows['actual'][1],a['domestic_proper'],atol=1.e-7)
        summary={k:int(((m[0].min(0)>EPS)&(m[1].sum(0)>0)).sum())for k,m in rows.items()}
        publish(note_,dict(spec=spec,output=store(f,rows),summary=summary,eligible=bool(eligible),utc=utc(),
                      elapsed=monotonic()-tic))
    rec=read(note_)
    assert rec['spec']==spec and rec['output']==sha(f)
    print(utc(),t,rec['summary'])


@lru_cache(14)
def memory(t,s):
    note_=log(t,s);f=note_.with_suffix('.npz');d=read(note_)
    assert d['spec']==settings(t,s)and d['output']==sha(f)
    with np.load(f,allow_pickle=False)as fp:return dict(fp)


def credit(t,s,method,required='one'):
    if method in MODES:return learn(t,s,method,required)
    past,eligible=history(t,s)
    answers=memory(t,s)
    base=past['domestic_presence']
    scope=(base.sum(0)>=MIN)&(base.min(0)>0)&eligible
    comparisons={'strict':('surplus','fixed','dated'),'robust':('actual','surplus','fixed')}
    chosen=[answers[k]for k in comparisons.get(method,(method,))]
    evidence=np.min([v[0].min(0)for v in chosen],axis=0)
    profit=np.min([v[1].sum(0)for v in chosen],axis=0)
    good=(evidence>EPS)&(profit>EPS)&scope
    score=np.where(good,profit/(base.sum(0)+1.),0.)
    return np.broadcast_to(good[:,None,None],past['domestic_center'].shape[1:]).astype(float),score


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    s=p.parse_args().stage
    for t in TASKS:collect(t,s)
