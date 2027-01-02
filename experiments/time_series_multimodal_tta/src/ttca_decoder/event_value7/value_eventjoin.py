"""Sparse left joins on actual clocks. A missing warm-up row cannot suppress a whole source."""
from value_eventrows import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,datetime,date,timedelta,timezone,UTC,ROOM,REPO,save,
    re,NAMES,FUTURES,ASSETS,LAG,HORIZON,HOUR,MINUTE,bars,series,VERSION,MARK,write_file,
    SETUP,data,digest,save_npz,OUT,BASE,STORE,CLOCKS,POINT,WX,GROUP,CONTRACT,MARKET,SCHEMAS,
    FIELDS,LAST,ROLL,STAMP,encode,tape,dataset,manifest_)
from value_speechbank import SIGN,source,tokens,BLOCK
from value_passagebank import INDEX,INVENTORY,MAX_AGE
from value_confarchive import TRANSCRIPTS,transcript,catalog
from scipy.sparse import vstack,csr_matrix
import value_eventrows,value_speechbank,value_passagebank,value_confarchive

PAPER='news'
TYPES=(*SCHEMAS,PAPER)
COLUMNS=FIELDS|{PAPER:('age','size')}
LOCK=BASE/'linked.json'
OPEN=(PAPER,*MARKET)
MAX_LAG=MAX_AGE


def align(k,clock,support,delay):
    ok=np.isin(clock,series()['times'])
    if not ok.any():return
    assert np.all(support[~ok])and np.all(np.diff(clock[ok])>0)
    i,at,j,x,labels=tape(k,clock[ok],delay)
    ix=np.flatnonzero(ok)[i]
    assert np.array_equal(clock[ix],clock[ok][i])and np.all(at<clock[ix])
    return encode(k,clock,(ix,at,j,x,labels))


@lru_cache(1)
def news():
    # Preserve the archive's exact words, without using any full-period statistics for the policy.
    a=source()
    content=a['body']
    col=dict(a['col']);records=list(a['refs'])
    position=[];indices=[];counts=[];sizes=[]
    times=list(a['time']);names=list(a['channel'])
    for j,r in enumerate(catalog()):
        count=tokens(' '.join(transcript(j)))
        for word,n in count.items():
            position.append(j);indices.append(col.setdefault(word,len(col)));counts.append(n)
        names.append('press_conference');times.append(r['at']);records.append(r['paper'])
        sizes.append(r['chars'])
    b=content.copy();b.resize((b.shape[0],len(col)))
    p=csr_matrix((counts,(position,indices)),shape=(len(sizes),len(col)))
    m=vstack((b,p),format='csr');m.sort_indices()
    return dict(mat=m,postings=m.tocsc(),time=np.asarray(times),channel=np.array(names),extra=len(sizes),
         terms=col,records=np.asarray(records),length=np.r_[a['length'],np.asarray(sizes)],
         count=np.asarray(m.sum(1)).ravel())


@lru_cache(8)
def old(t):
    assert sha(INDEX)==read(INVENTORY)['index']
    with np.load(INDEX,allow_pickle=False)as a:return a[t+'_ix'],a[t+'_docs']


def articles(t,clock,delay):
    d=news()
    off,posts=old(t)
    row=np.repeat(np.arange(len(clock)),np.diff(off))
    assert np.all(d['time'][posts]<clock[row])
    extra=np.arange(len(d['time'])-d['extra'],len(d['time']))
    ages=clock[:,None]-d['time'][extra]
    r,i=np.nonzero((ages>delay)&(ages<=MAX_LAG))
    row=np.r_[row,r];posts=np.r_[posts,extra[i]]
    age=clock[row]-d['time'][posts]
    keep=(age>delay)&(age<=MAX_LAG)&(d['count'][posts]>0)
    if not keep.any():return
    row=row[keep];posts=posts[keep]
    # Delay removes late current editions. No substitution of future or retracted editions.
    order=np.lexsort((posts,row));row=row[order];posts=posts[order]
    at=d['time'][posts]+delay
    assert (at<clock[row]).all()
    assert not np.any((np.diff(row)==0)&(np.diff(posts)==0))
    age=(clock[row]-d['time'][posts])/HOUR
    return dict(row=row,at=at,position=posts,x=np.column_stack([age,d['count'][posts]]),
          name=d['channel'][posts],offset=np.r_[0,np.cumsum(np.bincount(row,minlength=len(clock)))])


def config():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),clock=sha(SETUP),old=sha(STAMP),
       information=[sha(p)for p in (INVENTORY,SIGN,TRANSCRIPTS)],code=[sha(Path(k.__file__))for k in
          (value_eventrows,value_speechbank,value_passagebank,value_confarchive)],
       delay=list(CLOCKS),age=MAX_LAG,fields=digest(COLUMNS))


def path(t,k,lag):return STORE/f'link_{t}_{k}_{lag}.npz'


def run():
    tic=monotonic();cfg=config()
    if LOCK.exists():verified();return
    rows=[];files={}
    for t in TASKS:
        z=data(t);ts=z['times']
        for k in OPEN:
            for lag in CLOCKS:
                if dataset(t,k,lag)is not None:continue
                p=path(t,k,lag);f=BASE/p.with_suffix('.json').name
                if not f.exists():
                    x=articles(t,ts,lag)if k==PAPER else align(k,ts,z['source']=='support',lag)
                    if x is None:continue
                    assert (x['at']<ts[x['row']]).all()
                    write_file(p,x)
                    r=dict(t=t,channel=k,delay=lag,size=len(ts),count=len(x['row']),
                         covered=int((np.diff(x['offset'])>0).sum()),distinct=len(np.unique(x['position'])))
                    publish(f,dict(spec=cfg,summary=r,file=sha(p)))
                d=read(f)
                assert d['spec']==cfg and d['file']==sha(p)
                files[p.name]=sha(f);rows.append(d['summary'])
        print(utc(),t,len(rows),round(monotonic()-tic,1),flush=True)
    publish(LOCK,dict(spec=cfg,files=files,counts=table(LOCK.with_suffix('.csv'),rows),utc=utc(),
              seconds=monotonic()-tic))


@lru_cache(1)
def verified():
    manifest_()
    m=read(LOCK)
    assert m['spec']==config()and sha(LOCK.with_suffix('.csv'))==m['counts']
    return m['files']


@lru_cache(70)
def get(t,k,delay=0):
    assert delay in CLOCKS and k in TYPES
    p=path(t,k,delay)
    if p.name not in verified():return dataset(t,k,delay)
    f=BASE/p.with_suffix('.json').name
    assert sha(f)==verified()[p.name]and sha(p)==read(f)['file']
    with np.load(p,allow_pickle=False)as a:return dict(a)


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
