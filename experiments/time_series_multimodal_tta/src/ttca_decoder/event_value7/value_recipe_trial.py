"""Charge one dated publication, test against automatic checks with the same rights and clock."""
from value_tariff import (BASE,INDEX,GENERATORS,METHODS,material,OUT,Path,TASKS,SPEC,SEED,SEEDS,
       read,sha,digest,utc,monotonic,publish,table,Counter,np,ArgumentParser,lru_cache,
       MIN,EPS,posterior,condition,mark,reading,training,stats,vote,limit,DEVELOP,
       phases,predictions,MECHANISMS,values,past,tag)
from value_trials import absent,strict,freeze,review_calibration
import value_tariff,value_assimilate

TRIAL='recipe'
TARGET=BASE/'plans'
WRITES=tuple('other_'+x for x in GENERATORS)
AGENT=(*GENERATORS,*WRITES)
AUTO=('statistics','definitions')
ELIGIBLE=dict(original=('original',),response=GENERATORS[:2],syntax=GENERATORS[:3],
              updated=GENERATORS,evolved=AGENT,qualified=('compiled',),auto=AUTO,
              formula=('definitions',),simple=('statistics',),joint=AGENT+AUTO,
              naive=('original','other_original'))
SCHEDULE=('proper','bound','f1','repay','fixes','all','mix')
FUNCTION=('evolved','auto','original','formula','joint')


def comparable(t,s):
    return all(len(np.unique(training(t)[a['ix'][a['end']<limit(t,s)]]))==len(SPEC[t]['classes'])
              for a in (reading(t,phase)[0]for phase in phases(s)))


def allowed(bank,arm):
    terms=bank['terms']
    # Do not use release age alone as an indicator, or a pair of release ages as a trend proxy.
    return np.array([bool(set(q['types']).intersection(ELIGIBLE[arm]))and
             ('age'not in q['text']or'reading'in q['text'])for q in terms])


@lru_cache(500)
def menu(t,s,arm,goal='proper',reader=None,reward='live'):
    if not comparable(t,s):return []
    bank=material(t)
    valid=allowed(bank,arm)
    score=values(t,s,goal,reward)
    ok=valid[:,None]&(score>EPS)
    if reader is not None:ok&=np.arange(len(MECHANISMS))[None]==reader
    pairs=sorted(np.argwhere(ok),key=lambda ab:-score[tuple(ab)])
    return [(int(i),int(j),float(score[i,j]))for i,j in pairs]


def apply(z,active,receipt,requested,p):
    # The base predictor and the three seeds share one billed observation.
    tile=lambda x:np.broadcast_to(x,z['pred'].shape).copy()
    moved=(p!=z['p']).any(-1)
    assert not np.any(moved&~active)
    item=dict(p=p,pred=posterior(z,p),asked=tile(requested>=0),
         request=tile(requested),observed=tile(receipt),step=moved.astype(float))
    strict(z,item)
    return item


def candidate(z,h,i,j):
    observed=h['observed'][:,i]
    reader,rate=MECHANISMS[j]
    v=h[reader][:,i]
    return predictions(z['p'],v[:,None],observed[:,None],reader,rate)[:,:,0]


@lru_cache(640)
def behavior(t,s,i,j):
    reader,rate=MECHANISMS[j]
    records=[];revenue=[]
    for stage in phases(s):
        a,bank,h=reading(t,stage)
        ok=h['observed'][:,i]&(a['end']<limit(t,s))
        records.append(h[reader][ok,i])
        y=training(t)[a['ix'][ok]]
        q=candidate(a,h,i,j)
        p=a['p']
        changed=(posterior(a,q)!=a['pred']).any(0)[ok]
        labels=np.eye(p.shape[-1])[y]
        adv=.5*np.mean(((p[:,ok]-labels)**2-(q[:,ok]-labels)**2).sum(-1),axis=0)
        revenue.append([float(adv[changed==m].sum()) for m in (0,1)])
    revenue=np.array(revenue)
    return np.concatenate(records),revenue


@lru_cache(480)
def schedule(t,s,i,j):
    z=reading(t,s)[0]
    data,_=behavior(t,s,i,j)
    n=len(z['ids'])
    if not len(data):return np.zeros(n,bool)
    reader,rate=MECHANISMS[j]
    u=np.broadcast_to(data[None],(n,*data.shape))
    q=predictions(z['p'],u,np.ones((n,len(data)),bool),reader,rate)
    pred=(z['off'][:,:,None]+z['slope'][:,:,None]*q).argmax(-1)
    return np.any(pred!=z['pred'][:,:,None],axis=(0,2))


def dispatch(t,s,opportunity,policy='offer',matched=None):
    z,bank,h=reading(t,s)
    n=len(z['ix'])
    if not opportunity:return absent(z),dict(status='skip',n=n)
    i,j,price=opportunity[0]
    reader,rate=MECHANISMS[j]
    q=bank['terms'][i]
    col=q['key']
    ask=np.ones(n,bool)if policy=='always'else schedule(t,s,i,j)
    if matched is not None:ask=matched.copy()
    found=h['hits'][:,col]&ask
    use=h['observed'][:,i]&found
    p=candidate(z,h,i,j)
    if policy=='gate':
        profit=behavior(t,s,i,j)[1]
        approved=np.min(profit,axis=0)>EPS
        change=(posterior(z,p)!=z['pred']).any(0)
        use&=approved[change.astype(int)]
    if policy=='past':
        ok=np.r_[False,h['observed'][:-1,i]]&np.r_[False,np.diff(z['times'])>0]
        use&=ok&np.r_[False,ask[:-1]]
        val=np.roll(h[reader][:,i],1,axis=0)
        p=predictions(z['p'],val[:,None],use[:,None],reader,rate)[:,:,0]
    if policy=='hide':use[:]=False
    if policy=='typical':
        val=behavior(t,s,i,j)[0].mean(0)
        val=np.broadcast_to(val,(n,1,len(val)))
        p=predictions(z['p'],val,use[:,None],reader,rate)[:,:,0]
    outcome=np.where(use[None,:,None],p,z['p'])
    item=apply(z,use,found,np.where(ask,i,-1),outcome)
    moved=np.any(item['p']!=z['p'],axis=(0,2))
    trac=dict(source=bank['keys'][col],reader=reader,rate=rate,i=i,j=j,primary=price,expression=q['text'],
       ancestry=q['types'],n=n,cost=int(ask.sum()),seen=int(found.sum()),unreadable=int(sum(found&~h['observed'][:,i])),
       keep=int(sum(found&~moved)),modified=int(moved.sum()),decisions=int(np.any(item['pred']!=z['pred'],axis=0).sum()))
    return item,trac


def suite(t,s):
    z=reading(t,s)[0]
    out={'routine':absent(z)};notes={}
    def run(name,arm,goal='proper',policy='offer',matched=None,reader=None,reward='live'):
        options=menu(t,s,arm,goal,reader,reward)
        out[name],notes[name]=dispatch(t,s,options,policy,matched)
    for arm in ELIGIBLE:run(arm,arm)
    for arm in FUNCTION:
        for op in ('always','gate','past','hide','typical'):run(arm+'_'+op,arm,policy=op)
        run(arm+'_permuted',arm,reward='noise')
        for g in SCHEDULE[1:]:run(arm+'_'+g,arm,g)
        for j in range(len(MECHANISMS)):run(arm+'_reader'+str(j),arm,reader=j)
    for k in ('auto','simple','original','formula'):
        run(k+'_at_evolved',k,matched=out['evolved']['request'][0]>=0)
    path=TARGET/s/(t+'.json')
    cfg=dict(records=notes,code=sha(Path(__file__)),menu=sha(tag(t,s)))
    if not path.exists():publish(path,cfg)
    assert read(path)==cfg
    return out


def spec(s):
    return dict(arms=digest(ELIGIBLE),mechanism=sha(Path(__file__)),prior=[sha(tag(t,s))for t in TASKS],
        histories=[sha(mark(t,s))for t in TASKS],seed=SEED,periods=list(phases(s)),version=TRIAL,
        program=[sha(Path(m.__file__))for m in (value_tariff,value_assimilate)])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEVELOP)
    s=p.parse_args().stage
    freeze(TRIAL,s,spec(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
