"""Issue up to one free archive query using only historically known entries. No lookup before deciding."""
from value_rehearse import (TASKS,ATTR,SPEC,SEED,SEEDS,PHASES,Path,read,digest,sha,ROOT,np,Counter,
    ArgumentParser,monotonic,utc,practices,state,current,responses,answers,cfg,table,publish,lru_cache)
from value_index import DB,META,query,storage,controls,vi,signature
from value_data import data
from value_shelf import closing,Vectors,sqlite3
import value_rehearse,value_index

AUTO=('target','history')


def aliases(t,s):
    result={}
    for q in practices(t,s)['plans']:
        if q['known']:result[q['id']]=q['key'][2]
    return result


@lru_cache(2)
def plans(s):return responses(s)


def texts(t,s):
    u=data(t);z=state(t,s)
    a,b=current(z)
    for c,d,i in zip(a,b,z['ix'],strict=True):
        yield {**controls(t,u,i),**plans(s)[t][str(c)+'v'+str(d)]}


def inputs(s):
    for t in TASKS:
        for title in aliases(t,s).values():yield query(title)
        for mapping in texts(t,s):
            for status,q in mapping.values():
                if status=='search':yield query(q)


def tag(s):return 'counterfactual_question_'+s
def stamp(s):return META/(tag(s)+'.json')


def params(s):
    return dict(source=sha(answers(s)),reader=sha(Path(value_index.__file__)),model=vi.EMB.name,
           settings=cfg(s),code=sha(Path(__file__)),seed=SEED)


def embed(s,physical):
    if physical is None:
        print(len(set(inputs(s))))
        return
    # Logical device 2 or 3 is selected by run.sh. ingest checks the UUID and RTX 3090 at load.
    with storage():vi.ingest(tag(s),inputs(s),physical,params(s))


@lru_cache(14)
def compare(t,s):
    assert read(stamp(s))['spec']['training']==params(s)
    result={}
    conditions=list(texts(t,s))
    titles=aliases(t,s)
    m=len(practices(t,s)['plans'])
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True)) as conn:
        vectors=Vectors(conn)
        @lru_cache(8192)
        def vector(text):
            x=vectors[signature(query(text))]
            assert abs(1.-np.linalg.norm(x))<.01
            return x
        mask=np.array(list(titles),int)
        universe=np.stack([vector(title)for title in titles.values()])
        for mode in AUTO+ATTR:
            status=np.array([d[mode][0]for d in conditions])
            issued=status=='search'
            grid=np.full((len(status),m),-np.inf)
            if issued.any():
                questions=np.stack([vector(d[mode][1])for d in conditions if d[mode][0]=='search'])
                grid[np.ix_(issued,mask)]=questions@universe.T
            best=np.where(issued,grid.argmax(-1),-1)
            result[mode]=dict(score=grid,index=best,status=status,
                     text=np.array([d[mode][1]for d in conditions]))
    return result


def summary(s):
    logs=[]
    for t in TASKS:
        m=aliases(t,s)
        for label,r in compare(t,s).items():
            for key,n in Counter(zip(r['status'].tolist(),r['index'].tolist())).items():
                status,i=key
                logs.append(dict(task=t,mode=label,status=status,index=i,matched=m.get(i,''),n=n))
            print(t,label,Counter(r['index'].tolist()).most_common(3))
    path=ROOT/s/'matches.csv'
    if not path.is_file():table(path,logs)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PHASES)
    p.add_argument('command',choices=('embed','search'))
    p.add_argument('--physical',type=int,choices=[0,1])
    a=p.parse_args()
    if a.command=='embed':embed(a.stage,a.physical)
    else:summary(a.stage)
