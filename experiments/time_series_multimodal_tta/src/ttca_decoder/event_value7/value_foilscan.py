"""Find one real passage per proposal. Same document clocks and search penalty for all queries."""
from value_foilcontrol import (ROOT,VAULT,DAY,SEED,SEEDS,TASKS,SPEC,Path,read,sha,utc,digest,publish,table,
       ArgumentParser,monotonic,defaultdict,Counter,OUT,lru_cache,query,storage,vi,signature,section,
       vector_text,DB,META,queries,clean,SOURCES,Vectors,sqlite3,closing,state,previous,catalogue,archive,
       BOOK,CONTRACT,frequency,np,fixed,limit,history,data,vectors,rows,paragraph,trials,CHECK,spec,
       FLEET,GENERIC,PROMPTS,VERSIONS,options,SIDES)
from value_textpool import header,VECTOR
from value_data import save_npz
from value_rehearse import current
import value_foilcontrol,value_index,value_foils,value_foilindex,value_textpool

AREA=ROOT/'search'
STAGES=('early','fit','cal','review')
SINGLE=('plus','minus','center')
SPLIT=('either','extreme')
AUTO=('target','history','initial','different','dual')
SELECT=(*SINGLE,*SPLIT,*AUTO)
DAYS=.5
COST=.02
FIELDS=('positive','negative','title_positive','title_negative')
WIDTH=1024
EPS=1.e-8


def unit(x):
    return x/np.maximum(EPS,np.linalg.norm(x,axis=-1,keepdims=True))


@lru_cache(3)
def words(s):return dict(queries('fit' if s=='early'else s))


def controls(z,s,v):
    names=words(s)
    x=np.zeros((len(z['ix']),len(AUTO)-1,WIDTH),np.float32)
    for i,uid in enumerate(z['ids']):
        for j,key in enumerate(AUTO[:-1]):
            status,q=names[uid][key]
            if status=='search':x[i,j]=v[signature(query(q))]
    return x


def frozen(layout,v):
    def vector(text):
        if not text:return np.zeros(WIDTH,np.float32)
        return v[signature(text)]
    return np.stack([np.stack([vector(d[k]),vector(query(d[k]))if d[k] else vector('')])if d["valid"]else np.zeros((2,WIDTH),np.float32)
        for d in layout for k in ('a','b')]).reshape(len(layout),2,2,WIDTH)


def seek(full,auto,sample,penalty):
    m=full.shape[0]
    first=full[:,0,1]
    other=full[:,1,1]
    mid=unit(first+other)
    direction=unit(first-other)
    combined=np.concatenate([first,other,mid,direction,auto])
    assert sample.shape[0]==len(penalty)and m>0
    z=sample@combined.T
    a,b,c,u=np.split(z[:,:4*m],4,axis=-1)
    d=z[:,4*m:]
    # "center" is one vector lookup. "either" compares two directions, as does dual.
    scores=(a,b,c,np.maximum(a,b),c+.25*abs(u))
    single=np.stack([(q-penalty[:,None]).argmax(0)for q in scores],axis=1)
    extra=np.column_stack([d,d[:,:2].max(1)])-penalty[:,None]
    best=extra.argmax(0)
    nrm=(auto*auto).sum(1)
    best[:-1][nrm<EPS]=-1
    return np.column_stack([single,np.broadcast_to(best,(m,len(AUTO)))])


def choose(ids,ts,cut,actions,valid,queries_,db):
    assert np.all(ts<cut)
    n=len(actions)
    if not len(ids):return np.full((n,len(SELECT)),-1,int)
    matrix=db[ids]
    penalty=COST*np.log1p((cut-ts)/(DAYS*DAY))
    found=seek(actions,queries_,matrix,penalty)
    return np.where(valid[:,None]&(found>=0),ids[found],-1)


def score(documents,vec,x,h):
    # Read only the assigned passage. Time, candidate count, issuer and rank are not model features.
    n,m,r=documents.shape
    values=np.zeros((n,m,r,len(FIELDS)))
    for j in range(m):
        idx=documents[:,j].ravel()
        positions=np.flatnonzero(idx>=0)
        if len(positions)==0:continue
        unique,back=np.unique(idx[positions],return_inverse=True)
        body=x[unique]@vec[j,:,0].T
        title=h(unique)@vec[j,:,0].T
        values[positions//r,j,positions%r,:]=np.column_stack([body,title])[back]
    return values


def bank(t,s):
    z=state(t,s);n=len(z['ix'])
    layout=list(trials(t));m=len(layout)
    valid=np.array([r['valid']for r in layout],bool)
    x=vectors()
    _,doc,_,family=catalogue()
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as db:
        v=Vectors(db)
        bank=archive()['docs']
        def headers(ids):
            return np.stack([v[signature(header(bank[doc[i]]))]for i in ids])
        fixed=frozen(layout,v)
        auto=controls(z,s,v)
        idx=np.full((n,m,len(SELECT)),-1,np.int32)
        for i,(ids,ts)in enumerate(rows(t,s)):
            idx[i]=choose(ids,ts,z['times'][i],fixed,valid,auto[i],x)
        a=score(idx,fixed,x,headers)
    assert not np.any(a[idx<0])
    assert np.isfinite(a).all()and abs(a).max()<1.01
    names=np.asarray([q['group']for q in layout])
    right=(family[idx]==names[None,:,None])&(idx>=0)
    issued=np.where(idx>=0,np.array([bank[k]['ts']for k in doc],np.int64)[idx],0)
    assert np.all(issued<z['times'][:,None,None])
    out=dict(idx=idx,received=issued,correct=right,values=a,valid=valid,ids=z['ids'],ix=z['ix'])
    return out,dict(n=n,m=m,steps=int(valid.sum()),passages=int(np.unique(idx[idx>=0]).size),
           count=int((idx>=0).sum()),layout=layout)


def note(s):return AREA/s/'complete.json'


def params(s):
    assert read(value_foilcontrol.NAME)["spec"]["training"]==value_foilcontrol.cfg()
    assert read(CHECK)['spec']['training']==spec()
    phase='fit' if s=='early'else s
    return dict(code=sha(Path(__file__)),parents=[sha(Path(m.__file__))for m in
       (value_index,value_foils,value_foilindex,value_textpool)],stage=s,seed=SEED,seeds=list(SEEDS),
       proposals=sha(PROMPTS),vectors=sha(CHECK),head=sha(VECTOR),ids=sha(BOOK),
       extra=sha(value_foilcontrol.NAME),controls=sha(META/(phase+'_queries.json')),rules=list(SELECT),cost=COST,days=DAYS,reads=1,features=list(FIELDS))


def run(s):
    dest=note(s);cfg=params(s);start=monotonic()
    if dest.exists():
        for t in TASKS:load(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        f=dest.parent/(t+'.npz')
        m=f.with_suffix('.json')
        if not m.exists():
            tic=monotonic()
            a,d=bank(t,s)
            if f.exists():
                with np.load(f,allow_pickle=False)as old:
                    for k,v in a.items():np.testing.assert_array_equal(v,old[k])
            else:save_npz(f,**a)
            publish(m,dict(spec=cfg,file=sha(f),info=d,utc=utc(),seconds=monotonic()-tic))
        q=read(m)
        assert q['spec']==cfg and q['file']==sha(f)
        files[t]=sha(m)
        print(utc(),s,t,q['info']['steps'],q['info']['passages'],round(monotonic()-start,1))
    publish(dest,dict(spec=cfg,files=files,utc=utc(),seconds=monotonic()-start))


@lru_cache(28)
def load(t,s):
    z=state(t,s)
    dest=note(s);q=read(dest)
    a=dest.parent/(t+'.json');d=read(a);f=a.with_suffix('.npz')
    assert q['spec']==params(s)==d['spec']and q['files'][t]==sha(a)and d['file']==sha(f)
    with np.load(f,allow_pickle=False)as bank:out=dict(bank)
    for key in ('ids','ix'):np.testing.assert_array_equal(out[key],z[key])
    assert np.all(out['received']<z['times'][:,None,None])
    return z,out|d['info']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',nargs='+',choices=STAGES)
    for s in p.parse_args().stage:run(s)
