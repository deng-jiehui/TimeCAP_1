"""Train paired semantic readers solely on settled search results for the same question and task."""
from value_textpool import (ALL,BASE,PARTS,TASKS,SEEDS,SEED,OUT,DB,Path,read,publish,table,sha,digest,utc,
         monotonic,np,Counter,defaultdict,lru_cache,ArgumentParser,closing,sqlite3,Vectors,obtain,
         description,receipt,store,signature)
from value_data import training,data,DAY
from value_twins import MIN
from value_bridge import simplex
from scipy.linalg import solve
import value_textpool

HOME=BASE/'readers'
STAGES=ALL[1:]
RIDGE=4.
SHRINK=1.e-7
MARGINAL=('context','blind','index','vector','none','contrast','permuted')
SCHEMA=('full','title','publisher','passage','time','doc')


def previous(stage):return ALL[:ALL.index(stage)]


def input_data(t,stage):
    z,a,defs=obtain(t,stage)
    prior=data(t)['p'][:,z['ix']].mean(0)
    return dict(**{k:a[k]for k in SCHEMA},ids=z['ids'],ix=z['ix'],clock=z['times'],settle=z['end'],p=prior)


def examples(t,stage):
    items=[input_data(t,s)for s in previous(stage)]
    target=input_data(t,stage)
    past={k:np.concatenate([d[k]for d in items])for k in items[0]}
    keep=past['settle']<target['clock'].min()
    past={k:d[keep]for k,d in past.items()}
    assert not set(past['ids'])&set(target['ids'])
    assert np.all(np.diff(past['clock'])>=0) and len(set(past['ids']))==len(past['clock'])
    assert past['settle'].max()<target['clock'].min()
    past['y']=training(t)[past['ix']]
    return past,target


def first(ids):
    _,i=np.unique(ids,return_index=True)
    return np.sort(i[ids[i]!=''])


def at(d,i,j):
    assert (d['doc'][i,j]!='').all() and (d['time'][i,j]<d['clock'][i]).all()
    return dict(clock=d['clock'][i],p=d['p'][i],**{k:d[k][i,j]for k in SCHEMA})


def standard(x,v):
    center=x.mean(0)
    std=np.std(x,axis=0)
    good=std>SHRINK
    if not good.any():return np.zeros((len(x),1)),np.zeros((len(v),1))
    scale=std[good]*np.sqrt(good.sum())
    return tuple(((a[:,good]-center[good])/scale).clip(-3.,3.)for a in (x,v))


def transform(d):
    age=(d['clock']-d['time'])/DAY
    year=2*np.pi*d['time']/DAY/365.25
    week=2*np.pi*d['time']/DAY/7.
    day=2*np.pi*d['time']/DAY
    return np.column_stack([np.log1p(age),np.sin(year),np.cos(year),np.sin(week),np.cos(week),
             np.sin(day),np.cos(day)])


def normalized(x,u):
    m=x.mean(0)
    y=x-m
    scale=np.sqrt(np.sum(y*y)/len(y))
    if scale<SHRINK:return np.zeros((len(x)+len(u),len(x)))
    # Query data never set the scale, origin, bandwidth or event vocabulary.
    return (np.concatenate((x,u))-m)@y.T/(scale*scale)


def smooth(k,y):
    n=len(y)
    train=k[:n]
    center=y.mean(0)
    coeff=solve((train+train.T)*.5+RIDGE*np.eye(n),y-center,assume_a='pos',check_finite=True)
    return center+k[n:]@coeff


def solve_pair(a,b,truth,lookup):
    def words(tag):
        x,v=(np.stack([lookup[key]for key in d[tag]])for d in (a,b))
        return normalized(x.astype(float),v.astype(float))
    x,v=standard(a['p'],b['p'])
    prior=np.concatenate([x,v])@x.T
    x,v=standard(transform(a),transform(b))
    timing=np.concatenate([x,v])@x.T
    pub=np.concatenate((a['publisher'],b['publisher']))
    issuer=(pub[:,None]==a['publisher'][None]).astype(float)
    headline=words('title')
    body=words('full')
    common=prior+timing+issuer
    shadow=common+headline
    report=shadow+body
    e=np.eye(a['p'].shape[-1])[truth]-a['p']
    # No corresponding prediction is computed from future labels. Same masthead and timestamp in both models.
    no=smooth(prior,e)
    meta=smooth(common,e)
    base=smooth(shadow,e)
    all_=smooth(report,e)
    direct=smooth(prior+body,e)
    shuffled=np.random.default_rng(SEED).permutation(len(e))
    placebo=smooth(report,e[shuffled])
    def add(r):return simplex(b['p']+r)
    return dict(context=add(all_),blind=add(base),index=add(meta),none=add(no),
           vector=add(direct),contrast=add(all_-base),permuted=add(placebo))


def compute(t,stage,lookup):
    past,now=examples(t,stage)
    names=description(t)
    n,m=now['full'].shape
    result={k:np.zeros((n,m,now['p'].shape[-1]))for k in MARGINAL}
    covered=np.zeros((n,m),bool)
    stale=np.zeros_like(covered)
    rows=[]
    reuse={}
    # Each action's own exploration history. Follow the oldest observed instance of duplicate content.
    for j,d in enumerate(names):
        hist=first(past['passage'][:,j])
        current=np.flatnonzero(now['full'][:,j]!='')
        stale[:,j]=np.isin(now['passage'][:,j],past['passage'][hist,j])&(now['full'][:,j]!='')
        usable=len(hist)>=MIN and len(current)>0
        rows.append(dict(task=t,arm=d['arm'],history=len(hist),current=len(current),repeated=stale[:,j].sum(),
                      scored=len(current)if usable else 0))
        if not usable:continue
        token=(tuple(past['full'][:,j]),tuple(now['full'][:,j]),tuple(past['doc'][:,j]),tuple(now['doc'][:,j]))
        if token in reuse:
            ref=reuse[token]
            for v in result.values():v[:,j]=v[:,ref]
        else:
            a=at(past,hist,j)
            b=at(now,current,j)
            values=solve_pair(a,b,past['y'][hist],lookup)
            for key,value in values.items():result[key][current,j]=value
            reuse[token]=j
        covered[current,j]=True
    for p in result.values():
        np.testing.assert_allclose(p.sum(-1),covered,atol=1.e-8)
        assert np.min(p)>=0.
    res=dict(ids=now['ids'],eligible=covered,repeated=stale,**result)
    return res,rows,int(past['settle'].max()),int(now['clock'].min())


def stamp(stage):return HOME/stage/'complete.json'


def settings(stage):
    return dict(program=sha(Path(__file__)),inputs=[sha(receipt(s))for s in previous(stage)+(stage,)],
          prior=sha(Path(value_textpool.__file__)),reg=RIDGE,minimum=MIN,seed=SEED,seeds=list(SEEDS))


def build(stages):
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql:
        lookup=Vectors(sql)
        for s in stages:
            tic=monotonic()
            spec=settings(s)
            f=stamp(s)
            if f.exists():
                for t in TASKS:scores(t,s)
                continue
            assert not (OUT/'frozen.json').exists()
            tasks={};counts=[]
            for t in TASKS:
                q=f.parent/(t+'.npz');log=q.with_suffix('.json')
                if not log.exists():
                    data_,rows,last,first_=compute(t,s,lookup)
                    publish(log,dict(spec=spec,sha=store(q,data_),last=last,first=first_,
                                  rows=[{**r,'repeated':int(r['repeated'])}for r in rows]))
                v=read(log)
                assert v['spec']==spec and v['sha']==sha(q) and v['last']<v['first']
                counts+=v['rows'];tasks[t]=sha(log)
                print(s,t,sum(r['scored']for r in v['rows']),round(monotonic()-tic,1))
            publish(f,dict(spec=spec,tasks=tasks,usage=table(f.parent/'counts.csv',counts),utc=utc(),
                           seconds=monotonic()-tic))


@lru_cache(21)
def scores(t,stage):
    f=stamp(stage);ref=read(f)
    loc=f.parent/(t+'.npz')
    log=loc.with_suffix('.json')
    assert ref['spec']==settings(stage)
    assert sha(log)==ref['tasks'][t] and sha(loc)==read(log)['sha']
    with np.load(loc,allow_pickle=False)as d:b=dict(d)
    z,a,defs=obtain(t,stage)
    np.testing.assert_array_equal(b['ids'],z['ids'])
    return z,a,defs,b


if __name__=='__main__':
    c=ArgumentParser()
    c.add_argument('stages',nargs='+',choices=STAGES)
    build(c.parse_args().stages)
