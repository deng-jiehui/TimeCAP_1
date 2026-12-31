"""One query against the latest interval. An index summary and a passage are separate delivery options."""
from value_dense import (BASE,OUT,CACHE,TASKS,SEEDS,SEED,PARTS,Path,np,read,publish,sha,digest,utc,monotonic,
                    Counter,defaultdict,table,ArgumentParser,lru_cache,catalogue,ROOT,check,initial,lifetime,patch,
                    reader,leads,approved,verify,results,evidence,contract,signature,query,vector_text,section,
                    Retriever,flock,LOCK_EX,LOCK_NB,extension)
from value_panel import batch,DB,assemble,check_arrays
from value_data import data,DAY,save_npz,SETUP
from value_views import SHARED
from contextlib import closing
from urllib.parse import urlsplit
import value_panel
import sqlite3

AREA=ROOT/'since_last_decision'
STATS=('volume','publishers','nearest','breadth','concentration','deviation','freshness',
       'repeated','previous nearest','previous breadth','previous volume','previous publishers')
BUDGET=dict(search=1,passage_chars=1500,queries_seen=1,summary_features=len(STATS))
# Temperature applies only to pooling cosine scores in the retrieval index, never to 9B generation.
SMOOTH=.05


def flag(stage,policy):return AREA/stage/policy/'index.json'


def cards(stage,policy):return AREA/stage/policy/'receipt.json'


def view(stage,policy):return AREA/stage/policy/'complete.json'


def limit(r):
    prior=data(r['task'])['times'][:r['i']]
    u=prior[prior<r['cut']]
    # The previous *distinct* origin, even on days with a delayed publication clock.
    return int(u[-1]) if len(u)else r['cut']-DAY


def split(r,docs,origin):
    assert origin<r['cut']
    new=[];old=[];seen=set()
    for uid in sorted(r['items'],key=lambda k:(docs[k]['ts'],k)):
        doc=docs[uid]
        assert 0<doc['ts']<r['cut']
        key=doc['content']
        if key in seen:continue
        seen.add(key)
        (new if doc['ts']>=origin else old).append(uid)
    return new,old


class Vectors:
    """Read only text embeddings previously computed in the same frozen model."""
    def __init__(self,db):self.db=db

    @lru_cache(120000)
    def __getitem__(self,key):
        x=self.db.execute('SELECT embedding FROM vectors WHERE id=?',(key,)).fetchone()
        if x is None:raise KeyError(key)
        row=np.frombuffer(x[0],dtype='<f4')
        assert row.shape==(1024,)and abs(np.linalg.norm(row)-1.)<1.e-3
        return row


def summarize(cal,indices,docs,cut):
    n=len(indices)
    m=cal.shape[1]
    zero=np.zeros(m)
    if not n:return (zero,)*7
    u=[docs[k]for k in indices]
    age=np.array([cut-r['ts']for r in u])/DAY
    assert np.all(age>0)
    distinct=len({urlsplit(x['url']).hostname or x['issuer'] for x in u})
    high=np.max(cal,0)
    w=np.exp((cal-high)/SMOOTH)
    return (np.log1p(n)+zero,np.log1p(distinct)+zero,high,w.mean(0),1./np.sum((w/w.sum(0))**2,0)/n,
          cal.std(0),np.log1p(age[np.argmax(cal,0)]))


def calculate(query_vectors,retriever,ids):
    if not ids:return np.empty((0,len(query_vectors)),float)
    arrays=[retriever.details(k)[0]for k in ids]
    offsets=np.cumsum([0]+[len(a)for a in arrays])
    # Passage to document max, then exactly one observation per distinct document.
    sim=np.concatenate(arrays)@query_vectors.T
    return np.maximum.reduceat(sim,offsets[:-1],axis=0)


def report(retriever,r,requests):
    docs=retriever.docs
    since=limit(r)
    current,previous=split(r,docs,since)
    hits=retriever.find(dict(r,items=current),requests)
    valid=[k for k,(op,q)in requests.items()if op=='search']
    indicators={k:[0.]*len(STATS)for k in requests}
    if current and valid:
        matrix=np.stack([retriever.embeddings[signature(query(requests[k][1]))]for k in valid])
        scores=calculate(matrix,retriever,current)
        prior=calculate(matrix,retriever,previous)
        x=summarize(scores,current,docs,r['cut'])
        y=summarize(prior,previous,docs,r['cut'])
        repeat=np.array([float(y[2][i]>=x[2][i])if previous else 0. for i in range(len(valid))])
        table_=np.stack([*x,repeat,y[2],y[3],y[0],y[1]],1)
        assert table_.shape==(len(valid),len(STATS)) and np.isfinite(table_).all()
        for i,k in enumerate(valid):indicators[k]=table_[i].tolist()
    item=dict(id=r['id'],queries=digest(requests),hits=hits,since=since,count=len(current),
              features=indicators,previous=len(previous))
    verify(dict(r,items=current),docs,item,requests)
    return item


def recipe(stage,policy):
    return dict(upstream=contract(stage,policy),software=sha(Path(__file__)),cases=sha(SETUP),
                budget=BUDGET,mode=policy,smooth=SMOOTH,stats=list(STATS),seed=SEED)


def generate(stage,policy):
    dest=flag(stage,policy)
    cfg=recipe(stage,policy)
    if dest.exists():
        stored=read(dest)
        assert stored['spec']==cfg and stored['digest']==digest(stored['rows'])
        return
    assert not (OUT/'frozen.json').exists()
    db=catalogue()
    start=monotonic()
    count=Counter();diff=Counter()
    previous=results(stage,policy)
    rows=[]
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        retriever=Retriever(db['docs'],Vectors(sql))
        for (uid,args),old in zip(leads(stage,policy),previous,strict=True):
            r=db['views'][uid]
            assert r['id']==old['id'] and r['part']==stage
            row=report(retriever,r,args)
            rows.append(row)
            count[r['task']]+=int(row['count']>0)
            for k,h in row['hits'].items():
                different=h['article']!=old['hits'][k]['article']
                diff[k]+=int(different)
                if h['article']:assert row['since']<=h['published']<r['cut']
            if len(rows)%400==0:print(utc(),stage,policy,len(rows),round(monotonic()-start,1),flush=True)
    print(utc(),stage,policy,dict(count),dict(diff),round(monotonic()-start,1))
    publish(dest,dict(spec=cfg,rows=rows,digest=digest(rows),seen=dict(count),different=dict(diff),
                      seconds=monotonic()-start,utc=utc()))


def lookup(stage,policy):
    dest=flag(stage,policy)
    pack=read(dest)
    assert pack['spec']==recipe(stage,policy) and digest(pack['rows'])==pack['digest']
    return pack['rows']


def read_new(stage,policy,physical,prior):
    rows=lookup(stage,policy)
    parents=[reader.path(stage),evidence(stage,BASE)]
    if policy!=BASE:parents.append(evidence(stage,policy))
    for policy_ in prior:
        kind,name=policy_.split('/')
        assert kind in ('recent','catalogue','initial')
        folder={'recent':cards,'catalogue':evidence,'initial':extension.reading}[kind](stage,name)
        if folder not in parents:parents.append(folder)
    sources=dict(spec=reader.spec(stage,flag(stage,policy)),prior=[sha(f)for f in parents],code=sha(Path(__file__)))
    with (CACHE/('read_'+stage+'.lock')).open('a+')as lock,patch.multiple(reader,archive=catalogue,admit=approved):
        flock(lock,LOCK_EX|LOCK_NB)
        reader.read_all(stage,physical,physical is None,cards(stage,policy),sources,rows,parents)


def expose(stage,policy):
    start=monotonic()
    path=view(stage,policy)
    cfg=dict(algorithm=sha(Path(__file__)),hits=sha(flag(stage,policy)),raw=sha(cards(stage,policy)))
    if path.exists():
        assert read(path)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    ev=read(cards(stage,policy))
    assert ev['digest']==digest([ev['rows'],ev['raw']]) and ev['spec']['spec']['lookup']==cfg['hits']
    db=catalogue()
    rows=iter(zip(leads(stage,policy),lookup(stage,policy),ev['rows'],strict=True))
    labels=None;files={}
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql:
        for t in TASKS:
            z=batch(t,stage)
            parts=[]
            for uid in z['ids']:
                (i,args),res,v=next(rows)
                assert i==uid==res['id']==v['id']
                if labels is None:labels=list(args)
                assert labels==list(args)
                r=db['views'][uid]
                new,_=split(r,db['docs'],limit(r))
                verify(dict(r,items=new),db['docs'],res,args)
                with patch.object(value_panel,'PROMPTS',labels):
                    p=assemble(r,args,res['hits'],ev,v['keys'],db['docs'],sql)
                parts.append(dict(**p,features=[res['features'][k]for k in labels],since=res['since']))
            values=dict(**{k:z[k]for k in SHARED},**{k:np.array([a[k]for a in parts])for k in parts[0]})
            check_arrays(values)
            assert np.all((values['status']!='search')|(values['time']>=values['since'][:,None]))
            files[t]=save_npz(path.parent/(t+'.npz'),**values)
    assert next(rows,None)is None
    publish(path,dict(spec=cfg,arms=labels,files=files,utc=utc(),seconds=monotonic()-start))


@lru_cache(32)
def panel(t,stage,policy=BASE):
    path=view(stage,policy)
    meta=read(path)
    dest=path.parent/(t+'.npz')
    assert sha(dest)==meta['files'][t] and meta['spec']['algorithm']==sha(Path(__file__))
    with np.load(dest,allow_pickle=False)as z:items=dict(z)
    check_arrays(items)
    return items,meta['arms']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PARTS)
    p.add_argument('action',choices=('index','consume','view'))
    p.add_argument('--policy',default=BASE)
    p.add_argument('--prior',nargs='*',default=[])
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.action=='index':generate(a.stage,a.policy)
    elif a.action=='consume':read_new(a.stage,a.policy,a.physical,a.prior)
    else:expose(a.stage,a.policy)

