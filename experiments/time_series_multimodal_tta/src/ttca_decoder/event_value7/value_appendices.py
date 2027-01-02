"""Link release attachments to search by headings or exact, page-local passage offsets."""
from value_minutespages import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,digest,lru_cache,DAY,Counter,defaultdict,READY,ready,document,latest,BUCKET,ALT,
    AREA,RELEASE,hashkey,datetime,date,timezone)
from value_passagebank import split,terms,records,INVENTORY
from value_fragmentindex import (EARLY,TRAIN,CLOSE,STARTS,MAX_AGE,added,boundaries,provenance,text,
       storage,vi,signature,clean,META,LEDGER)
from value_meaningbank import (normalize,query,labels,load,calendar,state,DIM,matching,heading)
from value_pairedask import (write_file,eligible,combine,prior,SPEC,fixed,plan,jobs_path,done_path,
        prepare,write,request,REVISION,SYSTEM,LIMIT,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE)
import value_minutespages,value_passagebank,value_fragmentindex,value_meaningbank,value_pairedask

ROOT=OUT/'linked_issues'
BANK=CACHE/'linked_issues'
TRACK=ROOT/'index.json'
ASSET=BANK/'index.npz'
TAG='linked_issues_pages'
TYPE='FOMC meeting minutes'
DESCRIPTOR=RELEASE+' ('+TYPE+')'
FIRST_ID=10**8


def pieces(s):
    # Preserve every nonempty sentence group. Page numbers in receipts are one-based.
    end=0
    for a,b in split(s):
        assert a==end and a<b
        end=b
        if clean(s[a:b]):yield a,b
    assert end==len(s)


@lru_cache(1)
def sections():
    result=[]
    for n,item in enumerate(ready()):
        d=document(item['meeting'])
        for page,s in enumerate(d['pages'],1):
            result.extend((n,page,a,b)for a,b in pieces(s))
    assert len(result)>0
    return result


def passage(i):
    assert i>=0
    n,page,a,b=sections()[i]
    r=ready()[n]
    d=document(r['meeting'])
    return d['pages'][page-1][a:b]


def spans(i):
    if i<FIRST_ID:return text(i)
    return passage(i-FIRST_ID)


def ref(i):
    if i<FIRST_ID:return provenance(i)
    n,page,a,b=sections()[i-FIRST_ID]
    return FIRST_ID+n,ready()[n]['available'],'minutes','Federal Reserve Board',a,b


def title(i):
    if i<FIRST_ID:return heading(i)
    return DESCRIPTOR


@lru_cache(1)
def end():
    j,i=boundaries()
    assert max(j+len(added()['owner']),i+len(added()['rows']))<FIRST_ID
    return i+len(added()['rows'])


def visible(at,extra=0,span=BUCKET):
    # Late edits cannot make a superseded release into the latest one.
    u=latest(ready(),int(at),extra,span)
    return -1 if u is None else FIRST_ID+ready().index(u)


@lru_cache(1)
def strings():
    return sorted({clean(title(i))for i in range(end())}|{DESCRIPTOR}|
                  {clean(passage(i))for i in range(len(sections()))})


def cfg():
    return dict(parser=sha(Path(__file__)),minutes=sha(READY),articles=sha(INVENTORY),additional=sha(LEDGER),
        seed=SEED,seeds=list(SEEDS),encoder=vi.EMB.name,fragments=len(sections()),pages=expiry(),
        values=digest(strings()),parents=[sha(Path(m.__file__))for m in
              (value_minutespages,value_passagebank,value_fragmentindex,value_meaningbank)])


def expiry():return dict(max_days=BUCKET//DAY,ordinary_age=MAX_AGE//DAY,sensitivity=ALT//DAY)


def embed(physical):
    # Physical 0 and 1 map to logical 2 and 3. The loader checks the RTX 3090 UUID and model.
    assert physical in (0,1)
    with storage():vi.ingest(TAG,strings(),physical,cfg())


def arrays(vec):
    s=sections()
    n,page,a,b=np.asarray(s,dtype=np.int64).T
    labels=[clean(title(i))for i in range(end())]+[DESCRIPTOR]
    title_list,lookup=np.unique(labels,return_inverse=True)
    snippets=[clean(passage(i))for i in range(len(s))]
    def vector(keys):
        x=np.stack([vec[signature(v)]for v in keys])
        assert x.shape==(len(keys),DIM)and np.isfinite(x).all()
        np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=.001)
        return x
    ptr=np.r_[0,np.cumsum(np.bincount(n,minlength=len(ready())))]
    assert len(ptr)==len(ready())+1 and np.all(np.diff(ptr)>0)
    return dict(attach=vector(snippets),title_index=lookup,heads=vector(title_list),
        page=page,start=a,stop=b,doc=n+FIRST_ID,ptr=ptr,
        times=np.asarray([r['available']for r in ready()]))


@lru_cache(1)
def index():
    tic=monotonic();f=META/(TAG+'.json')
    spec=cfg()|dict(manifest=sha(f))
    if not TRACK.exists():
        assert read(f)['spec']['training']==cfg()and not (OUT/'frozen.json').exists()
        with storage():vec=vi.check_vectors(strings(),f)
        m=arrays(vec)
        ASSET.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        write_file(ASSET,m)
        publish(TRACK,dict(spec=spec,sha=sha(ASSET),utc=utc(),seconds=monotonic()-tic))
    a=read(TRACK);assert a['spec']==spec and sha(ASSET)==a['sha']
    with np.load(ASSET,allow_pickle=False)as m:return dict(m)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('prepare','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage=='prepare':
        print(utc(),len(ready()),end(),len(sections()),len(strings()),cfg()['values'])
    elif a.stage=='embed':embed(a.physical)
    else:
        h=index()
        print(utc(),h['heads'].shape,h['attach'].shape,len(np.unique(h['doc'])))
