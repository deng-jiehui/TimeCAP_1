"""Do the examples and purchase policy transfer across forecast lead times? Keep every submitted question."""
from value_clueplans import (np,Path,SEED,SEEDS,TASKS,sha,read,publish,table,utc,monotonic,
    ArgumentParser,lru_cache,prior,TURN,VALID,CHECK,PHASES,SIGNAL,CONTROLLED,POLICY,POSITION,
    BEST,PROBE,BASE,DESK,DATA,DEFAULT,LIMIT,ACTUAL,ADAPT,MATCH,AUTO_POLICY,FIXED,DIRECTLY,
    FORCE,recorded,registered,finish,orders,reserve,write_file,join,fee,fraction,value,
    weights,evaluate_actions,price,concatenate)
import value_clueplans,value_clueactions,value_daytrade,value_replyorder,value_purchases

FOLDER=DESK/'leads'
STORE=DATA/'leads'
ALL='mixed'
PRICE='bids'
KEEP='amount'
SAME='aligned'
MODES=(ALL,PRICE,KEEP,SAME)
STAGES=(VALID,CHECK)


def pair(past,current):
    train=past['start']-past['times']
    lead=np.unique(current['start']-current['times'])
    assert train.min()>=0 and len(lead)==1 and lead[0]>=0
    assert past['end'].max()<current['times'].min()
    return train==lead[0]


def restrict(pre,earlier,mask):
    assert mask.dtype==bool and len(mask)==len(earlier['y'])==len(pre['p'])
    return {k:v[mask]for k,v in pre.items()},{k:v[mask]if k=='y'else v[:,mask]for k,v in earlier.items()}


def fraction_(pre):
    if len(pre['p'])==0:return np.zeros(2)
    return fraction([fee(pre)|dict(key=pre['key'])],1)[0]


def price_(pre,z,prob,scale):
    if len(pre['p'])==0:
        a=np.zeros((len(prob),len(BASE)))
        return a,a
    np.testing.assert_allclose(z['p'].mean(0),pre['p'],rtol=0.,atol=1.e-12)
    r=evaluate_actions(z,pre|dict(hit=pre['active']),np.tile(scale,(len(BASE),1)))
    bids=price(r,prob,pre['p'])
    _,spare=value(r['gain'],r['delta'],r['active'],weights(prob,pre['p']))
    return bids,spare


def book_at(d,earlier,current,pre,original):
    aligned=pair(d,current)
    np.testing.assert_equal(current['ids'],original['ids'])
    np.testing.assert_equal(current['times'],original['times'])
    np.testing.assert_equal(pre['end'],d['end'])
    scoped,z=restrict(pre,earlier,aligned)
    p=current['p'].mean(0)
    output={}
    for mode in MODES:
        # Never redo identical fitted policies. Boolean reindexing can change BLAS reduction order.
        if mode==ALL or aligned.all():
            output[mode]=dict(original)
            continue
        alpha=fraction_(scoped if mode in (KEEP,SAME)else pre)
        bids,tie=price_(*((scoped,z)if mode in (PRICE,SAME)else (pre,earlier)),p,alpha)
        r=reserve(original['ask'],original['buy'],original[CONTROLLED],bids,tie,alpha)
        output[mode]=r|dict(ids=current['ids'],times=current['times'])
    return output,aligned


def plan(t,k):
    assert k in STAGES
    prev=PHASES[:PHASES.index(k)]
    o=orders(t,k);q=prior(t,k)
    a=[prior(t,u)for u in prev];b=[recorded(t,u)for u in prev]
    for x,y in zip(a,b,strict=True):
        for key in ('ids','times','end'):np.testing.assert_equal(x[key],y[key])
    d={n:np.concatenate([x[n]for x in a])for n in ('start','times','end')}
    z={n:np.concatenate([x[n]for x in a],axis=int(n!='y'))for n in ('p','pred','off','slope','y')}
    ledger=concatenate(b)
    return book_at(d,z,q,ledger,o)


def spec(k):
    return dict(stage=k,seed=SEED,seeds=list(SEEDS),code=sha(Path(__file__)),
         orders=sha(registered(k)),available=[sha(finish(j))for j in PHASES[:PHASES.index(k)]],
         sources=[sha(Path(a.__file__))for a in (value_clueplans,value_clueactions,
             value_daytrade,value_replyorder,value_purchases)],variants=list(MODES),
         comparison='Frozen questions. Identify history for prices and shrinkage by target minus cutoff.')


def mark(k):return FOLDER/(k+'.json')
def path(t,k):return STORE/k/(t+'.npz')


def freeze(k):
    tic=monotonic();cfg=spec(k);g=mark(k)
    if not g.exists():
        counts=[];files={}
        for t in TASKS:
            r,a=plan(t,k)
            for mode,x in r.items():
                counts.append(dict(task=t,stage=k,choice=mode,history=len(a),aligned=int(a.sum()),
                   n=len(x['ask']),asked=int(x['ask'].sum()),accepted=int(x[POLICY].sum()),
                   metered=int((x[POLICY]&x['buy']).sum()),automatic=int(x['auto_pays'].sum()),
                   auto_metered=int((x['auto_pays']&(x[BEST]>=LIMIT)).sum()),
                   against=float(x[SIGNAL][0]),support=float(x[SIGNAL][1])))
            output={m+'_'+q:v for m,x in r.items()for q,v in x.items()}
            p=path(t,k)
            if not p.exists():write_file(p,output)
            with np.load(p,allow_pickle=False)as v:
                assert v.files==list(output)
                for q,w in output.items():np.testing.assert_array_equal(v[q],w)
            files[t]=sha(p)
            print(t,[x['accepted']for x in counts[-4:]],flush=True)
        publish(g,dict(cfg=cfg,files=files,table=table(g.with_suffix('.csv'),counts),
             utc=utc(),seconds=monotonic()-tic))
    h=read(g)
    assert h['cfg']==cfg and sha(g.with_suffix('.csv'))==h['table']


@lru_cache(14)
def plans(t,k):
    p=path(t,k);h=read(mark(k))
    assert h['cfg']==spec(k)and h['files'][t]==sha(p)
    with np.load(p,allow_pickle=False)as f:
        return {m:{key[len(m)+1:]:f[key]for key in f.files if key.startswith(m+'_')}for m in MODES}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('period',choices=STAGES)
    freeze(p.parse_args().period)
