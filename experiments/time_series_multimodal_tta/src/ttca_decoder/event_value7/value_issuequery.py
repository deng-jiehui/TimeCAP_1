"""Compare requested publication titles with the actual issue and the attached body as of each cutoff."""
from value_appendices import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,digest,lru_cache,DAY,Counter,defaultdict,READY,ready,document,latest,BUCKET,ALT,
    AREA,RELEASE,hashkey,datetime,date,timezone)
from value_appendices import split,terms,records,INVENTORY
from value_appendices import (EARLY,TRAIN,CLOSE,STARTS,MAX_AGE,added,boundaries,provenance,text,
       storage,vi,signature,clean,META,LEDGER)
from value_appendices import (normalize,query,labels,load,calendar,state,DIM,matching,heading)
from value_appendices import (write_file,eligible,combine,prior,SPEC,fixed,plan,jobs_path,done_path,
        prepare,write,request,REVISION,SYSTEM,LIMIT,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE)
import value_minutespages,value_passagebank,value_fragmentindex,value_meaningbank,value_pairedask
from value_appendices import (ROOT,BANK,TRACK,ASSET,TYPE,DESCRIPTOR,FIRST_ID,sections,passage,spans,ref,
    title,end,visible,index)
import value_appendices
from value_pairedask import TOPICS as OLD,saved
from value_crossproposal import TOPICS as FIRST_TOPIC,interpreted
import value_crossproposal

TAG='linked_prior_queries'
LOG=ROOT/'audit'
BOARD='board_press'
BEFORE='head_only'
ADDED='extended'
DELAYED='later'
VERSION=(BEFORE,ADDED,DELAYED)


def clean_rows(items,label):
    for v in items:
        yield dict(t=v['t'],slot=int(v['slot']),source=label,arm=v['arm'],topic=v['topic'])


@lru_cache(1)
def requests():
    return list(clean_rows(saved(),'news'))+list(clean_rows(interpreted(),'outcome'))


def strings():
    return sorted({query(u['topic'])for u in requests()if u['topic']})


def setup():
    return dict(design=sha(Path(__file__)),library=sha(TRACK),articles=sha(OLD),anchor=sha(FIRST_TOPIC),
        seed=SEED,seeds=list(SEEDS),model=vi.EMB.name,inputs=digest(strings()),
        modules=[sha(Path(m.__file__))for m in (value_appendices,value_pairedask,value_crossproposal)])


def embed(physical):
    # Visible CUDA index 2 / 3 corresponds to physical RTX 3090 0 / 1. Loader verifies the device.
    assert physical in (0,1)
    with storage():vi.ingest(TAG,strings(),physical,setup())


@lru_cache(1)
def vectors():
    u=META/(TAG+'.json');assert read(u)['spec']['training']==setup()
    with storage():return vi.check_vectors(strings(),u)


def split_by_issue(d,rows):
    if not len(rows):return []
    order=np.lexsort((d['j'][rows],d['owner'][rows]))
    pos=rows[order]
    return np.split(pos,1+np.flatnonzero(np.diff(d['owner'][pos])))


def view(d,items,m,at,delay=0,extra=True,start=None):
    # A publication clock belongs to the edition. Picking a different page never changes that clock.
    docs=[];stamp=[];ptr=[0];sections_=[];vec=[]
    for r in split_by_issue(d,items):
        a=d['time'][r]
        assert (a==a[0]).all()and 0<at-a[0]<=MAX_AGE
        if start is not None and a[0]<start:continue
        docs.append(d['owner'][r[0]]);stamp.append(a[0]);ptr.append(ptr[-1]+len(r))
        sections_.append(d['j'][r]);vec.append(d['keys'][r])
    a=visible(at,delay)if extra else -1
    if a>=0:
        k=a-FIRST_ID
        u=m['times'][k]+delay
        assert 0<at-u<=BUCKET
        if start is None or u>=start:
            g=np.arange(*m['ptr'][k:k+2])
            docs.append(a);stamp.append(u);ptr.append(ptr[-1]+len(g))
            sections_.append(FIRST_ID+g);vec.append(-1-g)
    v=np.array(docs,int)
    assert len(np.unique(v))==len(v)
    def cat(x):return np.concatenate(x)if x else np.zeros(0,int)
    return dict(ids=v,times=np.array(stamp,np.int64),ptr=np.array(ptr,int),j=cat(sections_),keys=cat(vec),
        titles=m['title_index'][np.where(v>=FIRST_ID,-1,v)])


def head_scores(m,v,q):return m['heads'][v['titles']]@q.T


def choose(score,times,ids):
    assert score.ndim==2 and score.shape[0]==len(times)==len(ids)
    if not len(ids):return np.full(score.shape[1],-1,int)
    # Recency, then stable ID, for exact ties.
    a=np.lexsort((ids,-times))
    return a[np.argmax(score[a],axis=0)]


def open_sections(v,docs):
    size=np.diff(v['ptr'])[docs]
    return np.repeat(v['ptr'][docs]-np.cumsum(size)+size,size)+np.arange(size.sum())


def take(d,m,idx):
    x=np.empty((len(idx),DIM),np.float32)
    old=idx>=0
    x[old]=d['X'][idx[old]]
    x[~old]=m['attach'][-idx[~old]-1]
    return x


def issue_lookup(v,m,d,q):
    if not len(v['ids']):return [(-1,-1,0,0.)]*len(q)
    score=head_scores(m,v,q)
    order=choose(score,v['times'],v['ids'])
    answers=[None]*len(q)
    for j in np.unique(order):
        a,b=v['ptr'][j:j+2];cols=np.flatnonzero(order==j)
        x=take(d,m,v['keys'][a:b])
        hits=np.argmax(x@q[cols].T,axis=0)
        for col,row in zip(cols,hits):
            piece=int(v['j'][a+row]);i=int(v['ids'][j]);stamp=int(v['times'][j])
            assert ref(piece)[0]==i and ref(piece)[1]<=stamp
            answers[col]=(i,piece,stamp,float(score[j,col]))
    return answers


def diagnose(t,s):
    a=[v for v in requests()if v['t']==t and v['topic']]
    topics=sorted(set(v['topic']for v in a))
    d=load(s);m=index();u=state(t,s);ptr,loc=calendar(t,s);vec=vectors()
    q=np.stack([vec[signature(query(key))]for key in topics])
    for i,at in enumerate(u['times']):
        at=int(at);items=loc[ptr[i]:ptr[i+1]]
        reuse={}
        for label in VERSION:
            delay=ALT if label==DELAYED else 0
            add=label!=BEFORE and visible(at,delay)>=0
            if add not in reuse:
                v=view(d,items,m,at,delay,extra=add)
                reuse[add]=issue_lookup(v,m,d,q)
            for term,(doc,j,ts,score)in zip(topics,reuse[add]):
                if doc>=FIRST_ID:
                    assert doc==visible(at,delay)
                    ts=int(m['times'][doc-FIRST_ID])+delay
                assert ts<at
                chan=ref(j)[2]if j>=0 else 'none'
                link=bool(chan==BOARD and title(doc).startswith(RELEASE))
                yield dict(task=t,stage=s,i=int(u['ix'][i]),at=at,name=label,topic=term,document=doc,
                           section=j,stamp=ts,score=score,kind=chan,available=int(add),notice=int(link),
                           attachment=int(doc>=FIRST_ID),page=int(m['page'][j-FIRST_ID])if j>=FIRST_ID else 0)

def audit(s):
    f=LOG/(s+'.json')
    tic=monotonic()
    cfg=setup()|dict(stage=s,variants=list(VERSION),inputs=sha(labels(s)),vectors=sha(META/(TAG+'.json')))
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        stats=[]
        for t in TASKS:
            if t not in eligible():continue
            p=LOG/(s+'_'+t+'.csv');rows=list(diagnose(t,s))
            key=table(p,rows)
            stats.append(dict(t=t,h=key,n=len(rows)))
            print(utc(),s,t,len(rows),round(monotonic()-tic,2),flush=True)
        publish(f,dict(cfg=cfg,stats=stats,seconds=monotonic()-tic,utc=utc()))
    v=read(f);assert v['cfg']==cfg
    for r in v['stats']:assert sha(LOG/(s+'_'+r['t']+'.csv'))==r['h']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('embed','prepare',EARLY,TRAIN,CLOSE,'review'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage=='embed':embed(a.physical)
    elif a.stage=='prepare':print(utc(),len(requests()),len(strings()),setup()['inputs'])
    else:audit(a.stage)
