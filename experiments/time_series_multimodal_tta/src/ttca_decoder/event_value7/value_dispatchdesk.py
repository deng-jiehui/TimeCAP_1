"""A shared search service for link text, participating actors, and event codes. No target labels."""
from value_dispatchindex import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,
    monotonic,utc,data,lru_cache,Counter,defaultdict,ArgumentParser,DAY,UTC,datetime,cuts,issued,
    calendar,verify,CHECKED,HOME,LABEL,OFFSETS,HOLD,BUCKET,INCEPTION,DOCS,READY,verified,
    table,ACTIONS,batches,URLWORDS)
from value_speechbank import TOKEN,BLOCK
from value_incrementbook import write_file
from scipy.sparse import csr_matrix,csc_matrix
from array import array
import value_dispatchindex,value_speechbank

REGISTRY=LABEL/'lookup.json'
FILES=HOME/'lookup'
CLIPS=('records','tone','impact','hostile','force','root_day')
PARTS=('paths','actors','events')
MASKS=(1,2,4)
ALL=7
ORDERS=('types','columns','pointers','metrics','ids','host')
TAPE=FILES/'points.npz'
NAMES=FILES/'vocabulary.json'


def config():
    return dict(code=sha(Path(__file__)),tables=sha(READY),seed=SEED,codes=list(CLIPS),sources=list(PARTS),
        roles=list(MASKS),created=sha(Path(value_dispatchindex.__file__)),tokens=sha(Path(value_speechbank.__file__)))


def language(p):
    return set(TOKEN.findall(p.lower()))


def annotate(terms):
    marks={}
    for words,role in zip(terms,MASKS,strict=True):
        for w in words:marks[w]=marks.get(w,0)|role
    return sorted(marks.items())


def article(path,v):
    assert len(v)>0
    agents=set();acts=set()
    total=0.;impact=0.;hostile=0;force=0;today=0
    for sender,receiver,place,roles,kind,mode,score,tone,old in v:
        agents.update(language(' '.join([sender,receiver,place,roles])))
        acts.update(ACTIONS[kind].split())
        total+=tone;impact+=score;hostile+=int(mode>=3);force+=int(mode==4);today+=1-old
    n=len(v)
    return annotate((language(path),agents,acts)),[n,total/n,impact/n,hostile/n,force/n,today/n]


def build():
    tic=monotonic();cfg=config()
    if not REGISTRY.exists():
        f=verified()
        ind=array('i');indices=array('i',[0]);roles=array('B');stats=array('f')
        col={};host={};source=array('i');ids=[];clock=[];first=[];latest=[]
        for g in batches():
            clock.append(g['time']);latest.append(g['available']);first.append(len(ids))
            for k,h,w,v in g['items']:
                terms,x=article(w,v)
                for token,flag in terms:
                    ind.append(col.setdefault(token,len(col)));roles.append(flag)
                stats.extend(x);indices.append(len(ind))
                source.append(host.setdefault(h,len(host)));ids.append(k)
            if len(clock)%240==0:print(utc(),len(clock),len(ids),len(col),len(ind),round(monotonic()-tic,1),flush=True)
        first.append(len(ids))
        assert f['summary']['unique_links']==len(ids)and len(ind)==len(roles)
        z=dict(clock=np.array(clock),ptr=np.array(first),latest=np.array(latest),
             metrics=np.asarray(stats).reshape(-1,len(CLIPS)),columns=np.asarray(ind),
             pointers=np.asarray(indices),types=np.asarray(roles),host=np.asarray(source),ids=np.array(ids,'S64'))
        write_file(TAPE,z)
        titles=dict(col=col,host=host)
        if not NAMES.exists():publish(NAMES,titles)
        assert titles==read(NAMES)
        publish(REGISTRY,dict(cfg=cfg,names=sha(NAMES),file=sha(TAPE),observations=len(ids),words=len(col),
                 unique_hosts=len(host),postings=len(ind),seconds=monotonic()-tic,utc=utc()))
    print(state()['observations'],state()['postings'],state()['words'])


@lru_cache(1)
def state():
    d=read(REGISTRY)
    assert d['cfg']==config()and d['names']==sha(NAMES)and d['file']==sha(TAPE)
    return d


@lru_cache(1)
def index():
    a=state()
    with np.load(TAPE,allow_pickle=False)as f:
        keys=('clock','ptr','latest','metrics','host')
        v={k:f[k]for k in keys}
        v['publishers']=v.pop('host')
        m=csr_matrix((f['types'],f['columns'],f['pointers']),shape=(a['observations'],a['words']))
    m=m.tocsc()
    assert m.has_canonical_format
    v.update(read(NAMES))
    v['word']=np.array(sorted(v['col'],key=v['col'].get),str)
    v['features']=m
    assert np.array_equal(v['clock'],calendar())
    return v


def window(d,clocks,lag=0):
    assert lag in OFFSETS
    when=np.array([issued(c,lag)for c in clocks])
    row=np.searchsorted(d['clock'],when)
    j=np.minimum(row,len(d['clock'])-1)
    present=(d['clock'][j]==when)&(d['latest'][j]>0)
    start=np.where(present,d['ptr'][j],0)
    count=np.where(present,d['ptr'][j+1]-start,0)
    latest=np.where(present,d['latest'][j],0)
    assert np.all(latest<clocks)and np.all(count>=0)
    return dict(stamp=latest,count=count,start=start,rows=j,available=present)


def postings(d,word,mask=ALL):
    assert mask>0 and mask<=ALL
    m=d['features']
    j=d['col'].get(word)
    if j is None:return np.array([],int)
    a,b=m.indptr[j:j+2]
    return m.indices[a:b][(m.data[a:b]&mask)>0]


def history(d,points):
    # Only this prefix may determine the learned vocabulary. Rows are *documents*, not tokens.
    a=window(d,points)
    n=a['count'];p=a['start']
    docs=np.repeat(p-n.cumsum()+n,n)+np.arange(n.sum())
    assert len(np.unique(docs))==len(docs)
    return docs,n


def totals(d,points):
    # At this step only small, predecision counts are exposed to a trainer.
    a=window(d,points)
    good=a['count']>0
    out=np.zeros((len(points),len(CLIPS)))
    for i in np.flatnonzero(good):
        start=a['start'][i]
        out[i]=d['metrics'][start:start+a['count'][i]].mean(0)
    return out,good


if __name__=='__main__':build()
