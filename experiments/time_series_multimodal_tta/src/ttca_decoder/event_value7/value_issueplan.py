"""Search and keep decisions from settled action payoffs only. One open article per decision."""
from value_anticipate import (ROOT,OUT,SEED,SEEDS,Path,TASKS,SPEC,utc,read,sha,digest,publish,table,Counter,np,
    ArgumentParser,lru_cache,monotonic,defaultdict,STYLE,labels,matches,data,params,marker,limit,previous,
    training,posterior,stats,brier,vote,moved,summary,current,queries,context,lookup,PHASES,TRANSFER,FACTORS,
    query,closing,sqlite3,DB,Vectors,signature,title,MIN)
from value_revelation import reach
from value_rehearse import record,role
from value_trials import freeze,absent,strict,review_calibration,mark,pick,result
import value_anticipate,value_rehearse,value_revelation

TRIAL='relative'
NOTE=ROOT/'ledger'
AUTO=('target','history','initial','different')
FOCUS=('check','contrary')
AGENT=tuple(k+'_'+h for k in STYLE for h in FOCUS)
DIRECT=(*AGENT,*AUTO)
DEPLOY=('cal','review')
DEFAULT='windows'


@lru_cache(3)
def phrases(s):return dict(queries(s))


@lru_cache(24)
def orders(t,s):
    z,bank=context(t,s)
    a,b=current(z)
    mapped={}
    for mode in AGENT:
        key,focus=mode.split('_')
        names=[str(i)+'/'+focus for i in a]
        pos=[matches()[t][k][key]for k in names]
        mapped[mode]=np.asarray([r['index']for r in pos]),names,[r['status'] for r in pos]
    idx=phrases(s)
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as db:
        vec=Vectors(db)
        @lru_cache(8192)
        def vector(text):return vec[signature(query(text))]
        docs=np.stack([vector(title(j))for j in labels(t)])
        for method in AUTO:
            j=[]
            statuses=[]
            for uid in z['ids']:
                status,text=idx[uid][method]
                statuses.append(status)
                j.append(int((docs@vector(text)).argmax())if status=='search'else -1)
            mapped[method]=np.array(j),['']*len(a),statuses
    return mapped


def earlier(s):
    return [q for q in previous(s)if q!='early']


def learn(t,s,q):
    cutoff=limit(t,s)
    z,r=context(t,q);ok=z['end']<cutoff;y=training(t)[z['ix'][ok]]
    assert max(z['end'][ok])<cutoff
    rows={}
    for j,key in enumerate(labels(t)):
        for ph in PHASES:
            for how in FACTORS:
                for version in TRANSFER:
                    delta,ready=lookup(r,j,ph,[how],version)
                    group=role(z,delta)
                    est=moved(z['p'],delta)
                    rows['/'.join((str(j),ph,how,version))]=record(z,ok,y,est,delta,group,ready,title(key))
    return dict(stage=q,n=len(y),ids=digest(z['ids'][ok].tolist()),start=int(cutoff),ended=int(max(z['end'][ok])),
               distinct=len(np.unique(y)),rows=rows)


def credit_cfg(s):
    return dict(code=sha(Path(__file__)),forecasts=[sha(marker(q))for q in earlier(s)],
        base=sha(Path(value_rehearse.__file__)),archive=sha(Path(value_anticipate.__file__)),
        seeds=list(SEEDS),seed=SEED,stage=s,minimum=MIN)


def note(s):return NOTE/(s+'.json')


def settle(s):
    cfg=credit_cfg(s);tic=monotonic();path=note(s)
    if path.is_file():
        assert read(path)['cfg']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    logs={};board=[]
    for t in TASKS:
        items=[learn(t,s,q)for q in earlier(s)]
        logs[t]=items
        for part in items:
            for key,row in part['rows'].items():
                board.append(dict(task=t,stage=part['stage'],key=key,
                        **{k:v for k,v in row.items()if k!='split'}))
    publish(path,dict(cfg=cfg,table=table(path.with_suffix('.csv'),board),logs=logs,
           sha=digest(logs),utc=utc(),seconds=monotonic()-tic))


@lru_cache(2)
def evidence(s):
    obj=read(note(s))
    assert obj['cfg']==credit_cfg(s) and digest(obj['logs'])==obj['sha']
    return obj['logs']


def payoff(items,style,decision=None):
    if decision is None:
        n=min(x['active']for x in items)
        g=min(x['total']/x['n']for x in items)
        f=min(x['f']for x in items)
    else:
        pieces=[x['split'][str(decision)]for x in items]
        n=min(p['n']for p in pieces)
        g=min(p['b']/x['n']for p,x in zip(pieces,items,strict=True))
        f=min(p['f']for p in pieces)
    if n<MIN:return 0.
    if style=='joint':return max(0.,g)if f>0. else 0.
    if style=='proper':return max(0.,g)
    if style=='decisions':return max(0.,f)
    raise KeyError(style)


@lru_cache(512)
def valuation(t,s,phase,how,version,style):
    prior=evidence(s)[t]
    vals=np.zeros((len(labels(t)),3))
    assert all(p['ended']<p['start']==limit(t,s) for p in prior)
    if any(p['distinct']<len(SPEC[t]['classes'])for p in prior):return vals
    for j in range(len(labels(t))):
        entries=[p['rows']['/'.join((str(j),phase,how,version))]for p in prior]
        vals[j]=[payoff(entries,style,m)for m in (None,-1,1)]
    return vals


def choose(t,s,method,phase,how,version,style,direction):
    z,r=context(t,s)
    n=len(z['ix'])
    val=valuation(t,s,phase,how if how in FACTORS else DEFAULT,version,style)
    power=val[:,0]if not direction else val[:,1:].sum(1)
    if method=='prior':
        source=np.full(n,np.argmax(power),int);names=['']*n
    else:
        source,names,_=orders(t,s)[method]
    request=(source>=0)&reach(z)&(power[source]>0)
    return source,names,request,val


def issue(t,s,method,how=DEFAULT,phase=PHASES[0],version=TRANSFER[0],style='joint',
               action='learn',direction=False,force=None,masked=False):
    z,r=context(t,s)
    source,names,buy,val=choose(t,s,method,phase,how,version,style,direction)
    if action=='open':buy=reach(z)&(source>=0)
    elif action=='always':buy=(source>=0)
    if force is not None:buy=np.asarray(force)&(source>=0)
    index=np.where(buy,source,-1)
    actual=np.zeros_like(buy)
    delta=np.zeros_like(z['p'][0])
    for j in np.unique(index[buy]):
        where=(index==j)
        eligible=r['observed'][j,PHASES.index(phase)]
        actual|=where&eligible
        if masked:continue
        if how in FACTORS:
            x,ready=lookup(r,j,phase,[how],version)
            delta[where&ready]=x[where&ready]
        else:
            who=method.split('_')[0]
            for name in np.unique(np.asarray(names)[where]):
                x,ready=lookup(r,j,phase,[how,name,who],version)
                active=where&ready&(np.asarray(names)==name)
                delta[active]=x[active]
    if direction and action=='learn':
        impact=role(z,delta)
        valid=val[index,np.where(impact<0,1,2)]>0
        delta[~valid|(impact==0)]=0.
    assert not np.any(delta[~actual])
    p=moved(z['p'],delta)
    def rep(a):return np.broadcast_to(a,z['pred'].shape).copy()
    item=dict(p=p,pred=posterior(z,p),step=np.max(np.abs(p-z['p']),axis=-1),
          observed=rep(actual),asked=rep(source>=0),request=rep(index))
    strict(z,item)
    return item


def suite(t,s):
    z,_=context(t,s)
    out={'routine':absent(z)}
    def predict(name,**kw):return issue(t,s,name,**kw)
    for k in (*DIRECT,'prior'):
        out[k]=predict(k)
        out[k+'_keep']=predict(k,direction=True)
        out[k+'_nominal']=predict(k,phase='nominal')
        out[k+'_proper']=predict(k,style='proper')
        if k=='prior':
            for how in FACTORS:
                for v in TRANSFER:out[k+'_'+how+'_'+v]=predict(k,how=how,version=v)
            continue
        out[k+'_open']=predict(k,action='open')
        out[k+'_always']=predict(k,action='always')
        if k in AGENT:
            for how in ('literal','supplement'):
                out[k+'_'+how]=predict(k,action='open',how=how)
    fixed=out['feedback_check']['request'][0]>=0
    for k in ('target','history','prior'):
        out[k+'_matched']=predict(k,force=fixed)
    out['masked']=predict('feedback_check',masked=True)
    return out


def settings(s):
    return dict(training=sha(note(s)),evidence=sha(marker(s)),seed=SEED,seeds=list(SEEDS),
           policies=list(DIRECT),config=params(s),gate=sha(Path(value_revelation.__file__)),
           program=sha(Path(__file__)),budget=1,default=DEFAULT)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    s=p.parse_args().stage
    settle(s)
    freeze(TRIAL,s,settings(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
