"""One catalog of version comparisons. No task-specific search rules, labels, outcome clocks or scores."""
from value_spanreader import (ROOT,SEED,SEEDS,TASKS,SPEC,np,sha,Path,read,publish,digest,
   ArgumentParser,table,utc,monotonic,lru_cache,Counter,defaultdict,save_npz,book,note,EARLY,TRAIN,CLOSE,
   PHASES,FITSTAGES,informative,words,state,OBSERVED,clean,OUT,DAY,claims,voice,file as judgement,
   semantic,receipt as archive,bank as historical,query,signature,normalize,META,vi,storage)
from value_deskresults import (SUMMARY,released,documents,inspect_,column,LAGS,FRESHNESS)
from value_articlecontrast import (indices,ENOUGH,MAXIMUM,TOL,EPSILON,REGULARIZATION,UNIT,PENALTY)
from value_data import data
from value_meaningbank import DIM
from value_casebook import select as components
from value_linebatch import base,PRIOR,PRIMARY,CLOUD,ROUTES,metadata
import value_deskresults,value_spanreader,value_casebook,value_changebank
import math

HOME=ROOT/'pairs'
TAG='coinciding_pairs_'
TEXT='reading'
MEASURE='measurement'
NOW='reference'
DELAYED='delayed'
DELAYS={NOW:LAGS[0],DELAYED:LAGS[1]}
WITNESS=['submitted','accepted']


def relation(left,right):
    return 'increased'if right>left else 'decreased'if right<left else 'unchanged'


def describe(prev,new):
    assert prev['family']==new['family']
    change=' '.join('Amount '+k+' '+relation(prev[k],new[k])+'.'for k in WITNESS)
    return new['heading']+' '+change


def releases(t,s,lag):
    z=state(t,s);cut=z['times'];ix=z['ix']
    assert min(ix)>0
    past=data(t)['times'][ix-1]
    catalog=released()
    assert np.all(past<=cut)
    for name in sorted(documents()):
        today,previous=inspect_(cut,name,lag)
        for i in np.flatnonzero((today>=0)&(previous>=0)):
            a=int(previous[i]);b=int(today[i])
            left,right=catalog[a],catalog[b]
            when=right['time']+lag;old=left['time']+lag
            if when<past[i]:continue
            assert old<when<cut[i] and cut[i]-old<=FRESHNESS
            yield dict(date=int(i),time=when,old=old,begin=0.,finish=1.,source=name,issuer=right['service'],
                style=MEASURE,first=a,last=b,heading=right['heading'],label=describe(left,right),
                before=left['summary'],after=right['summary'],
                changed=any(right[k]!=left[k]for k in WITNESS))


def forecasts(t,s):
    for j,r in enumerate(claims(t,s)[0]):
        yield dict(date=r['date'],time=r['time'],old=r['old'],begin=r['begin'],finish=r['finish'],
             source=r['source'],issuer=r['issuer'],style=TEXT,first=r['document'],last=j,
             heading=r['heading'],label=r['heading'],before=r['before'],after=r['after'],
             changed=bool(r['added']or r['removed']))


@lru_cache(24)
def catalog(t,s,design=NOW):
    if t not in informative():return []
    z=state(t,s)
    available=list(forecasts(t,s))+list(releases(t,s,DELAYS[design]))
    offered=sorted(available,key=lambda v:(v['date'],-v['time'],v['issuer'],v['last']))
    for q in offered:
        assert 0<=q['begin']<q['finish']<=1 and q['old']<q['time']<z['times'][q['date']]
    return offered


def vocabulary(s):
    # This is exact string deduplication for embeddings, not admission of a future date as a hit.
    return list(dict.fromkeys(clean(v)for t in TASKS for attr in DELAYS for q in catalog(t,s,attr)
            for v in (q['label'],q['heading'])))


def names(s):return HOME/s/'catalog.json'


def setup(s):
    return dict(seed=SEED,seeds=list(SEEDS),program=sha(Path(__file__)),phase=s,operations=sha(SUMMARY),
           changes=sha(note(s)),alternatives=DELAYS,sources=[sha(Path(m.__file__))for m in
          (value_changebank,value_spanreader,value_deskresults,value_casebook)])


def prepare(s):
    tic=monotonic();f=names(s)
    if f.exists():assert read(f)['spec']==setup(s);return
    rows=[];audit={}
    for t in TASKS:
        for v in DELAYS:
            docs=catalog(t,s,v)
            z=state(t,s)
            audit[t+'_'+v]=digest(docs)
            for kind in (TEXT,MEASURE):
                h=[q for q in docs if q['style']==kind];num=Counter(q['date']for q in h)
                rows.append(dict(task=t,phase=s,lag=v,format=kind,n=len(z['ix']),served=len(num),
                      multiple=sum(int(c>1)for c in num.values()),pairs=len(h),
                      changed=sum(q['changed']for q in h),issuers=len({q['issuer']for q in h})))
    vocab=vocabulary(s)
    publish(f,dict(spec=setup(s),manifest=audit,heading=digest(vocab),count=len(vocab),
                 report=table(f.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))
    print(utc(),s,len(vocab),'labels',sum(r['pairs']for r in rows if r['lag']==NOW),'pairs')


def receipt(s):return META/(TAG+s+'.json')


def parameters(s):
    a=read(names(s))
    assert a['spec']==setup(s)and a['heading']==digest(vocabulary(s))
    return dict(phase=s,catalog=sha(names(s)),model=vi.EMB.name)


def embed(s,physical):
    assert physical in (0,1)
    # The embedding engine verifies the physical 3090 UUID with 0/1 -> 2/3.
    with storage():vi.ingest(TAG+s,vocabulary(s),physical,parameters(s))


@lru_cache(3)
def vectors(s):
    assert read(receipt(s))['spec']['training']==parameters(s)
    with storage():return vi.check_vectors(vocabulary(s),receipt(s))


def features(t,s,design=NOW):
    rows=catalog(t,s,design);v=vectors(s);x=historical(s)
    n=len(rows);left=np.empty((n,DIM),np.float32);right=np.empty_like(left)
    marks=np.zeros((n,DIM),np.float32)
    for j,q in enumerate(rows):
        head=v[signature(clean(q['heading']))]
        if q['style']==TEXT:
            left[j]=x[signature(clean(q['before']))]
            right[j]=x[signature(clean(q['after']))]
            item=claims(t,s)[0][q['last']]
            marks[j]=x[signature(clean(item['added']))]if item['added']else right[j]
        else:
            left[j]=head
            right[j]=v[signature(clean(q['label']))]
            marks[j]=right[j]
    return dict(before=left,after=right,added=marks)


def observations(t,s,design=NOW):
    rows=catalog(t,s,design);z=state(t,s);k=z['p'].shape[-1]
    # Single instrument interface. The standardized change is learned by the same training objective.
    a=voice(t,s);n=len(rows)
    x=np.zeros((n,2,max(2,k)))
    measured=[];ids=[]
    for j,q in enumerate(rows):
        if q['style']==TEXT:
            x[j,:,:k]=a[q['last'],:,:k]
        else:
            measured.append(j);ids.extend([q['first'],q['last']])
    if ids:x[np.asarray(measured),:,:2]=column(np.array(ids)).reshape(-1,2,2)
    assert np.all(np.isfinite(x))
    return x


def local_label(components_,begin,finish,full):
    # Hourly targets are attached to the left endpoints of their published observation bins.
    if len(components_)==1:return int(full)
    at=np.arange(len(components_))/len(components_)
    ok=(at>=begin)&(at<finish)
    if not ok.any():return -1
    return int(np.max(components_[ok]))


def batch(t,s,design=NOW,include=True):
    z=state(t,s);docs=catalog(t,s,design)
    assert digest(docs)==read(names(s))['manifest'][t+'_'+design]
    legal=indices(t)[s]if s in FITSTAGES else np.arange(len(z['ix']))
    on=np.isin([r['date']for r in docs],legal)
    loc=np.flatnonzero(on)
    subset=[docs[j]for j in loc]
    dates=np.array([v['date']for v in subset],int)
    pos=np.searchsorted(legal,dates)
    sizes=np.bincount(pos,minlength=len(legal))
    assert np.array_equal(legal[pos],dates)
    def field(key,dt=float):return np.array([q[key]for q in subset],dtype=dt)
    enter=field('begin');exit_=field('finish')
    storage_=dict(ix=legal,slots=loc,pos=pos,ptr=np.r_[0,sizes.cumsum()],time=field('time',np.int64),
       age=(z['times'][dates]-field('time',np.int64))/DAY,old=field('old',np.int64),start=enter,stop=exit_,
       group=field('source',str),style=field('style',str),changed=field('changed',bool),
       p=z['p'][:,legal].mean(0),clocks=z['times'][legal],ends=z['end'][legal],ids=z['ids'][legal])
    if include:storage_['obs']=observations(t,s,design)[loc]
    if t in informative() and s in FITSTAGES:
        truth=components(t,CLOSE,z['ix'][legal])
        whole=truth.max(1)
        local_=np.array([local_label(truth[i],lo,hi,whole[i])for i,lo,hi in zip(pos,enter,exit_)],int)
        storage_.update(y=whole,local=local_)
    return storage_


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=OBSERVED)
    p.add_argument('step',choices=('plan','embed'));p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.step=='plan':prepare(a.phase)
    else:embed(a.phase,a.physical)
