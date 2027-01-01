"""Decode the observed passage, then calculate the movement of one stated outcome against its complement."""
from value_contest import (frame,receipt,offers,alternatives,candidates,AREA,PRIOR,MAIN,
             listing,queries,records,np,OUT,read,digest,sha,Path,TASKS,SEED,Counter,lru_cache,PARTS,
             defaultdict,save_npz,publish,utc,monotonic,table,ArgumentParser)
from value_broadsheet import agents,supplement
from value_editions import (KINDS,directory,readings,source_free,posterior,condition,revision,training,BASE,metrics,
         SEEDS,brier,strict)
from value_twins import receipt_for
from value_last import before
from value_data import SETUP
from scipy.special import logsumexp
import value_contest,value_twins

LOCATION=AREA/'outcome'
EXTRA=('history','target','initial','public','different')
PADS=('none','empty')
EPS=1.e-10


def focus(d,p,k):
    """Preserve the ratios among all non-target outcomes. Raw inputs are log evidence ratios."""
    assert np.broadcast_shapes(d.shape,p.shape)==p.shape and 0<=k<d.shape[-1]
    if d.shape[-1]==2:return d
    others=np.arange(p.shape[-1])!=k
    q=p[...,others]
    logq=np.log(q.clip(min=EPS))
    harm=logsumexp(logq+d[...,others],axis=-1)-logsumexp(logq,axis=-1)
    v=np.zeros_like(p)
    v[...,k]=np.where((p[...,k]>EPS)&(p[...,k]<1.-EPS),d[...,k]-harm,0.)
    return v


@lru_cache(4)
def existing(stage):
    out={}
    for (uid,args),r in zip(queries(stage),records(stage,MAIN),strict=True):
        assert r['id']==uid and digest(args)==r['queries']
        out[uid]=r['hits']
    return out


def assemble(t,stage):
    z=source_free(t,stage,BASE)
    a=frame(t,stage)
    goals=candidates(t)
    keys=list(a['arms'])
    definitions=[]
    for name in keys:
        policy,j=name.rsplit('_',1)
        goal=goals[int(j)]
        definitions.append(dict(arm=str(name),goal=int(j),family=goal['kind'],decision=goal['focus'],
                               mode=policy,request=offers(t)[str(name)][1]))
    baseline=existing(stage)
    fixed=list(agents(stage))
    maps=dict(article='doc',body='passage',status='status',published='time')
    merged={}
    for k,name in maps.items():
        b=np.asarray([[baseline[uid][m][k]for m in fixed]for uid in z['ids']])
        merged[name]=np.column_stack((a[k],b))
    # A generic query may retrieve one of the same eligible families, without being told the topic.
    names=keys+fixed
    for r in fixed:definitions.append(dict(arm=r,goal=-1,family='',decision=-1,mode=r,request=''))
    assert len(set(names))==len(names)==len(definitions)
    return z,merged,definitions


def recognize(z,a,learning,book):
    n,m=a['doc'].shape
    assert a['passage'].shape==(n,m)
    outputs={name:np.zeros((n,m,z['p'].shape[-1]))for name in KINDS}
    source=np.full((n,m),'',dtype='<U100')
    # Full passage and source ID have to agree. A different page in a clinical report is not a match.
    positions=defaultdict(list)
    for i,j in zip(*np.nonzero(a['doc']!='')):
        positions[i,a['doc'][i,j],a['passage'][i,j]].append(j)
    for name,x in learning.items():
        for k in np.flatnonzero(x['observed']):
            i=x['i'][k];d=book[x['ref'][k]]
            assert d['kind']==name and d['time']==x['when'][k]<z['times'][i]
            cols=positions.get((i,d['key'],d['passage']))
            if not cols:continue
            assert np.all(source[i,cols]=='')and np.all(a['time'][i,cols]==d['time'])
            source[i,cols]=name
            for rule in KINDS:outputs[rule][i,cols]=x[rule][k]
    return dict(**outputs,actual=source)


def usable(issued,defs,topics):
    """Semantic relevance is determined before looking up a new report. The retrieved source can differ."""
    labels=issued['actual']
    related=np.zeros(labels.shape,bool)
    matches=np.zeros_like(related)
    options=defaultdict(set)
    for d in topics:
        if d['admit']:options[d['focus']].add(d['kind'])
    for j,r in enumerate(defs):
        allowed=options[r['decision']] if r['decision']>=0 else set().union(*options.values())
        related[:,j]=np.isin(labels[:,j],list(allowed))
        matches[:,j]=labels[:,j]==r['family'] if r['family'] else related[:,j]
    return related,matches


def report(stage):return LOCATION/stage/'complete.json'


def settings(stage):
    return dict(delivery=sha(receipt(stage)),sources=sha(receipt_for(stage)),definition=sha(Path(__file__)),
         slate=sha(listing(stage)),seeds=list(SEEDS),forecast=sha(SETUP),
         parents=[sha(Path(m.__file__))for m in (value_contest,value_twins)])


def materialize(stage):
    tic=monotonic()
    f=report(stage)
    cfg=settings(stage)
    if f.exists():
        assert read(f)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    docs=directory()['facts']
    info={};counters=[]
    for t in TASKS:
        z,delivered,defs=assemble(t,stage)
        x=recognize(z,delivered,readings(t,stage),docs)
        relevant,matched=usable(x,defs,candidates(t))
        assert not np.any(matched&~relevant)
        d=dict(**delivered,**x,allowed=relevant,matched=matched,ids=z['ids'])
        keys=list(q['arm']for q in defs)
        for j,r in enumerate(defs):
            actual=d['actual'][:,j]
            counters.append(dict(task=t,label=keys[j],goal=r['family'],trial=r['mode'],focus=r['decision'],
                        scheduled=len(actual),issued=int(np.isin(d['status'][:,j],['search','empty']).sum()),
                        received=int((d['doc'][:,j]!='').sum()),typed=int((actual!='').sum()),
                        applicable=int(relevant[:,j].sum()),fulfilled=int(matched[:,j].sum()),
                        common=Counter(actual).most_common(1)[0][0]))
        path=f.parent/(t+'.npz')
        if path.exists():
            with np.load(path,allow_pickle=False)as prior:
                for k,v in d.items():np.testing.assert_array_equal(v,prior[k])
            stamp=sha(path)
        else:stamp=save_npz(path,**d)
        info[t]=dict(table=stamp,items=defs)
        print(utc(),stage,t,len(defs),'offers',int(matched.sum()),'fulfilled')
    publish(f,dict(spec=cfg,tasks=info,coverage=table(f.parent/'matches.csv',counters),
                   seconds=monotonic()-tic,utc=utc()))


@lru_cache(22)
def panel(t,stage):
    f=report(stage);r=read(f)
    path=f.parent/(t+'.npz')
    assert r['spec']==settings(stage) and r['tasks'][t]['table']==sha(path)
    with np.load(path,allow_pickle=False)as bundle:a=dict(bundle)
    z=source_free(t,stage,BASE)
    assert np.array_equal(a['ids'],z['ids'])and np.all(a['time']<z['times'][:,None])
    return z,a,r['tasks'][t]['items']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PARTS)
    materialize(p.parse_args().stage)
