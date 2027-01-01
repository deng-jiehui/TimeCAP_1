"""Walk forward: settle search value and value of acting on a match separately."""
from value_literalread import (OUT,SEED,SEEDS,DAY,Path,TASKS,CACHE,SETUP,SPEC,read,utc,sha,digest,publish,
       table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,save_npz,data,stats,vote,training,
       signature,history,limit,controls,state,posterior,previous,ROOT,PRIVATE,LABEL,H,WIDTH,marker,
       normalized,open_archive,closing,re,frequency,CONTRACT,current,fixed,eligible,details,
       INDEX,PATTERN,BLIND,FRESHNESS,visible,elapsed,evidence,HOME,DEST,TREATMENTS,EVENTS,K,MAX_WORDS,
       LOOP,cases,pair,parse,written,AUTO,ALL,VIEWS,BITS,COUNT,marker_,material,METHODS,BOUND,BASE,
       DEPLOY,EPS,moved,role,fast,brier,delivery,strict,freeze,absent,review_calibration,pick,result,
       snapshot,pair_delta,encoding,select,load,mark as reading)
from value_proceeds import outcomes,KEYS,periods
import value_proceeds,value_literalread,value_trials

HERE=HOME/'gains'


def split_credit(z,y,delta,ok,bits):
    # Credit a realized utility only once across phrases co-occurring in the same retrieved passage.
    p=z['p'][:,ok,None,:]
    change=moved(p,delta[ok])-p
    residual=np.eye(p.shape[-1])[y][None,:,None]-p
    gains=(change*(residual-.5*change)).sum(-1).mean(0)
    terms=encoding(bits[ok])
    count=terms.sum(-1)
    assert not np.any(gains[count==0])
    return (terms*(gains/count.clip(min=1))[...,None]).sum(0),gains.sum(0)


def sample(t,name,q,s):
    z,d=load(t,q,name)
    valid=z['end']<limit(t,s)
    assert valid.any()and max(z['end'][valid])<limit(t,s)
    y=training(t)[z['ix'][valid]]
    allowed=d['eligible']&d['allowed'][:,None]
    a=d['first'][:,None];b=d['second'][:,None];k=z['p'].shape[-1]
    rows=[]
    for i,kind in enumerate(METHODS):
        field=d['values'][i]
        bits=d['heading']if kind=='same_title'else d['bits'][select(kind)]
        has=(d['idx'][select(kind)]>0)&allowed
        delta=pair_delta(a,b,k,np.where(allowed,field,0.))
        total=outcomes(z,y,delta,has,valid)
        credit,g=split_credit(z,y,delta,valid,bits)
        np.testing.assert_allclose(g,total[:,KEYS.index('g')],atol=1.e-10)
        np.testing.assert_allclose(g,credit.sum(1),atol=1.e-10)
        opens=allowed[valid].sum(0)
        for j,(opt,v)in enumerate(zip(d['menu'],total,strict=True)):
            rows.append(dict(task=t,stage=q,j=j,style=kind,method=opt['method'],purpose=opt['goal'],
                   a=opt['first'],b=opt['second'],terms=' | '.join(opt['terms']),available=int(opens[j]),
                   count=len(y),**dict(zip(KEYS,map(float,v),strict=True)),
                   **{'credit'+str(l):float(x)for l,x in enumerate(credit[j])}))
    return rows


def file(name,s):return HERE/name/(s+'.json')


def config(name,s):
    return dict(code=sha(Path(__file__)),name=name,stage=s,
          readings=[sha(reading(name,q))for q in periods(s)],methods=list(METHODS),
          earlier=sorted(eligible()),seeds=list(SEEDS),seed=SEED,causal='end < decision',
          helpers=[sha(Path(m.__file__))for m in (value_proceeds,value_literalread,value_trials)])


def run(name,s):
    f=file(name,s);cfg=config(name,s);tic=monotonic()
    if f.exists():ledger(name,s);return
    assert not (OUT/'frozen.json').is_file()
    all_={};rows=[]
    for t in TASKS:
        entries=[]
        if t in eligible():
            for q in periods(s):entries+=sample(t,name,q,s)
        all_[t]=entries;rows+=entries
    publish(f,dict(cfg=cfg,tasks=all_,hash=digest(all_),table=table(f.with_suffix('.csv'),rows),
        utc=utc(),seconds=monotonic()-tic))
    print(utc(),name,s,len(rows),round(monotonic()-tic,2))


@lru_cache(16)
def ledger(name,s):
    f=file(name,s);m=read(f)
    assert m['cfg']==config(name,s)and digest(m['tasks'])==m['hash']and sha(f.with_suffix('.csv'))==m['table']
    return m['tasks']


@lru_cache(128)
def posterior_credit(t,s,name,mode):
    z,d=load(t,s,name);n=len(d['menu'])
    info=defaultdict(list)
    for row in ledger(name,s)[t]:
        if row['style']==mode:info[row['j']].append(row)
    x={k:np.zeros(n)for k in (*KEYS,'available','repeat')}
    x['words']=np.zeros((n,K))
    for j,series in info.items():
        for r in series:
            opt=d['menu'][j]
            assert opt['method']==r['method']and opt['goal']==r['purpose']and ' | '.join(opt['terms'])==r['terms']
            for k in (*KEYS,'available'):x[k][j]+=r[k]if k!='f'else r[k]*r['count']
            x['words'][j]+=np.array([r['credit'+str(i)]for i in range(K)])
        x['f'][j]/=sum(r['count']for r in series)
        x['repeat'][j]=all(r['g']>EPS for r in series)
    return x


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY)
    run(LABEL,p.parse_args().stage)
