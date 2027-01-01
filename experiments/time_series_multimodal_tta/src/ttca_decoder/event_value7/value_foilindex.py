"""Read-only, flat view of the original timestamped news and release vectors. No new document inference."""
from value_casebook import (TASKS,SEEDS,SEED,OUT,SETUP,Path,sha,digest,read,publish,table,utc,monotonic,
           lru_cache,defaultdict,Counter,np,ArgumentParser,STUDY,DAY,data,limit,history,labels,SPEC,
           training,settle,controls,normal,center,MARK,SIGN,reports,save_npz,REPRESENT,CONTRACT,
           frequency,select,resolve)
from value_data import CACHE,PARTS,fixed
from value_index import archive,query,storage,vi,signature,section,vector_text,DB,META,queries,clean
from value_archive import MARK as SOURCES
from value_precursor import Vectors,sqlite3,closing
from value_assimilate import state,previous
from hashlib import sha256
import value_index,value_casebook,value_archive

ROOT=OUT/'counterclaims'
VAULT=CACHE/'contrast'
BOOK=ROOT/'index.json'
FILE=VAULT/'matrix.npy'
WIDTH=1024


def setup():
    return dict(code=sha(Path(__file__)),archive=sha(SOURCES),seed=SEED,model=vi.EMB.name,dim=WIDTH,
           files=[sha(META/(p+'_docs.json'))for p in PARTS],
           helpers=[sha(Path(m.__file__))for m in (value_index,value_casebook,value_archive)])


@lru_cache(1)
def catalogue():
    index=archive()
    start={};keys=[];sections=[];names=[]
    for key,doc in sorted(index['docs'].items()):
        start[key]=(len(keys),len(keys)+len(doc['ranges']))
        n=len(doc['ranges'])
        assert n>0 and doc['content']==signature(doc['body'])
        keys.extend([key]*n);sections.extend(range(n));names.extend([doc['stream']]*n)
    return start,np.asarray(keys),np.array(sections,np.int32),np.asarray(names)


def transform():
    cfg=setup();tic=monotonic()
    if BOOK.is_file():
        vectors();return
    assert not (OUT/'frozen.json').exists()
    lookup,key,j,name=catalogue();n=len(key)
    assert n==read(SOURCES)['counts']['passages']
    docs=archive()['docs']
    VAULT.mkdir(parents=True,exist_ok=True)
    shape=(n,WIDTH)
    if FILE.exists():
        bank=np.load(FILE,mmap_mode='r+',allow_pickle=False)
        assert bank.shape==shape and bank.dtype==np.dtype('<f4')
    else:bank=np.lib.format.open_memmap(FILE,mode='w+',dtype='<f4',shape=shape)
    missing=0;h=sha256()
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as db:
        v=Vectors(db)
        for i,(uid,pos)in enumerate(zip(key,j,strict=True)):
            text=vector_text(docs[uid],int(pos))
            identifier=signature(text)
            h.update(identifier.encode())
            row=v[identifier]
            if not np.array_equal(row,bank[i]):
                bank[i]=row
                missing+=1
            if (i+1)%40000==0:
                bank.flush()
                print(utc(),i+1,'/',n,round(monotonic()-tic,2))
    bank.flush()
    publish(BOOK,dict(spec=cfg,n=n,materialized=missing,hash=sha(FILE),order=h.hexdigest(),
            streams=dict(Counter(name)),utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def vectors():
    doc=read(BOOK)
    assert doc['spec']==setup()and doc['hash']==sha(FILE)
    x=np.load(FILE,mmap_mode='r',allow_pickle=False)
    assert x.shape==(doc['n'],WIDTH)and len(catalogue()[1])==len(x)
    return x


@lru_cache(4096)
def positions(uid):
    index=archive();items=index['views'][uid]
    look=catalogue()[0]
    ids=[];time=[]
    for key in items['items']:
        a,b=look[key]
        seen=index['docs'][key]['ts']
        assert 0<seen<items['cut']
        ids.extend(range(a,b));time.extend([seen]*(b-a))
    return np.array(ids,int),np.array(time,np.int64)


def paragraph(i):
    assert 0<=i<len(catalogue()[1])
    _,keys,parts,_=catalogue()
    doc=archive()['docs'][keys[i]]
    return doc,section(doc,int(parts[i]))


def rows(t,s):
    z=state(t,s);views=archive()['views']
    for uid,cut in zip(z['ids'],z['times'],strict=True):
        r=views[uid];assert r['task']==t and r['cut']==cut
        ids,stamp=positions(uid)
        assert np.all(stamp<cut)
        yield ids,stamp


if __name__=='__main__':
    ArgumentParser().parse_args()
    transform()
