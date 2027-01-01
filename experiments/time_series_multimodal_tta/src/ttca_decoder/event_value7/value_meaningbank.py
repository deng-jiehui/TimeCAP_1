"""Single-cut retrieval of a sentence group by an arbitrary query. The reader never sees the ranking."""
from value_data import (OUT,CACHE,TASKS,SPEC,SEED,SEEDS,SETUP,DAY,sha,Path,read,publish,monotonic,utc,
              ArgumentParser,digest,lru_cache,np,Counter,defaultdict,save_npz,table,data)
from value_fragmentindex import (EARLY,TRAIN,CLOSE,STARTS,MAX_AGE,ROOT,relevant,support,visible,
         provenance,text,clean,signature,state,articles,book,records,added,boundaries,informative,
         note as indexfile,vectors,vi,storage,META)
from value_index import query
from hashlib import sha256
import os,tempfile
import value_fragmentindex

MATRICES=CACHE/'verbatim'/'body_keys'
ENTRY=ROOT/'keys'
DIM=1024
WIDTH=8192


def spec(s):
    return dict(phase=s,script=sha(Path(__file__)),code=sha(Path(value_fragmentindex.__file__)),
        input=sha(indexfile(s)),backbone=vi.EMB.name,setup=sha(SETUP),seeds=list(SEEDS),seed=SEED)


def labels(s):return ENTRY/(s+'.json')


def target(s):return MATRICES/(s+'.npy')


def words(s):
    # Retain every location, but reuse identical strings and input vectors regardless of publication.
    codes={};keys=[];group=[];publisher=[];documents=[];ts=[];first=[];last=[]
    for j in relevant(s):
        h=signature(clean(text(j)))
        keys.append(codes.setdefault(h,len(codes)))
        i,a,b,c,lo,hi=provenance(j)
        documents.append(i);group.append(b);publisher.append(c);ts.append(a);first.append(lo);last.append(hi)
    assert digest(list(codes))==read(indexfile(s))['spec']['order']
    return list(codes),dict(keys=np.asarray(keys,np.int32),groups=np.asarray(group),publisher=np.asarray(publisher),
       owner=np.asarray(documents,np.int32),time=np.asarray(ts,np.int64),lo=np.asarray(first,np.int32),
       hi=np.asarray(last,np.int32),j=relevant(s))


def arrays(s):
    tic=monotonic();cfg=spec(s);f=labels(s);r=f.with_suffix('.npz');dest=target(s)
    if f.is_file():load(s);return
    keys,d=words(s)
    if not r.exists():save_npz(r,**d)
    with np.load(r,allow_pickle=False)as z:
        for k,v in d.items():np.testing.assert_array_equal(z[k],v)
    dest.parent.mkdir(exist_ok=True,parents=True)
    check=read(indexfile(s))['checksum']
    if not dest.exists():
        cache=vectors(s)
        assert list(cache)==keys
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False)as g:path=Path(g.name)
        try:
            a=np.lib.format.open_memmap(path,mode='w+',shape=(len(keys),DIM),dtype='<f4')
            for j in range(0,len(keys),WIDTH):
                entry=np.stack([cache[u]for u in keys[j:j+WIDTH]])
                np.testing.assert_allclose(np.linalg.norm(entry,axis=-1),1.,atol=.001)
                a[j:j+len(entry)]=entry
            a.flush();del a
            os.link(path,dest)
        finally:path.unlink()
    a=np.load(dest,mmap_mode='r',allow_pickle=False)
    assert a.shape==(len(keys),DIM)and sha256(a).hexdigest()==check
    publish(f,dict(spec=cfg,locations=sha(r),source=check,unique=len(keys),total=len(d['j']),
            utc=utc(),seconds=monotonic()-tic))
    print(utc(),s,len(d['j']),'positions',len(keys),'unique',round(monotonic()-tic,2),'s',flush=True)


@lru_cache(3)
def load(s):
    f=labels(s);r=f.with_suffix('.npz')
    h=read(f)
    assert h['spec']==spec(s)and h['locations']==sha(r)
    with np.load(r,allow_pickle=False)as z:d=dict(z)
    a=np.load(target(s),mmap_mode='r',allow_pickle=False)
    assert sha256(a).hexdigest()==h['source']==read(indexfile(s))['checksum']
    np.testing.assert_array_equal(d['j'],relevant(s))
    assert len(d['keys'])==len(d['j'])and len(a)==h['unique']
    return d|dict(X=a)


def lookup(d,v):
    ids=np.searchsorted(d['j'],v)
    assert np.array_equal(d['j'][ids],v)
    return ids


@lru_cache(28)
def calendar(t,s):
    assert t in informative()
    a=load(s)
    ptr,segments=support(t,s)
    return ptr,lookup(a,segments)


def heading(row):
    _,n=boundaries()
    return records()[row][0]if row<n else added()['rows'][row-n]['company']+' financial results'


def normalize(x):
    return x/np.maximum(1.e-12,np.linalg.norm(x,axis=-1,keepdims=True))


def matching(x,probes):
    assert x.ndim==probes.ndim==2 and x.shape[1]==probes.shape[1]
    assert np.isfinite(probes).all()
    out=np.empty((len(x),len(probes)),dtype=np.float32)
    for i in range(0,len(x),WIDTH):out[i:i+WIDTH]=x[i:i+WIDTH]@probes.T
    return out


def pick(scores,stamps,segments,cut):
    # Date order only breaks exact ties. Do not use the number of visible candidates as information.
    assert scores.shape[0]==len(stamps)==len(segments)
    if not len(stamps):return np.full(scores.shape[1],-1,int)
    assert np.all((cut>stamps)&(cut-stamps<=MAX_AGE))
    order=np.lexsort((segments,-stamps))
    return order[np.argmax(scores[order],axis=0)]


def retrieve(t,s,probes):
    z=state(t,s);d=load(s);ptr,locations=calendar(t,s)
    out=np.full((len(z['ix']),len(probes)),-1,np.int32)
    if len(locations)==0 or len(probes)==0:return out
    unique,back=np.unique(d['keys'][locations],return_inverse=True)
    scores=matching(d['X'][unique],probes.astype(np.float32))
    for i,at in enumerate(z['times']):
        k=slice(ptr[i],ptr[i+1]);rows=locations[k]
        if not len(rows):continue
        order=pick(scores[back[k]],d['time'][rows],d['j'][rows],int(at))
        assert np.all(order>=0)
        out[i]=d['j'][rows[order]]
        assert set(out[i])<=set(visible(t,s,i))
    return out


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=STARTS);arrays(p.parse_args().stage)
