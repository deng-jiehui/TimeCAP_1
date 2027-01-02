"""One new and one opposing event. Measure the two sides on the very same set of documents."""
from value_clippingedit import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean)
from value_dispatchdesk import (index,window,REGISTRY,FILES,HOME,LABEL,MASKS,ALL,PARTS,postings,
       OFFSETS,csr_matrix,csc_matrix,TOKEN,CLIPS)
from value_clippingdesk import (MAX_TERMS,SUPPORT,FREQUENT,STOP,measure,
    standard,strength,summary,candidates,shortlist,expand)
from value_clippingseed import PUBLISHED,readback,side,REGISTER,initial_rows
from value_speechbank import SIGN,source
from value_pageparts import items,BILL,SUBJECT
from value_articleunits import ranges
import value_dispatchdesk,value_pageparts,value_speechbank,value_clippingdesk,value_articleunits,re

SPACE=LABEL/'paired_hypotheses'
STORAGE=HOME/'paired_hypotheses'
INTAKE=SPACE/'shelf.json'
FILE=STORAGE/'shelf.npz'
REPORTS=SPACE/'menu.json'
WIRE='event_stream'
RESERVED=3
STRENGTH=8.
RULES=('balance','presence','support_only','opposition_only','repeat','record_only','event_only','path_only')
INITIAL=RULES[0]


def config():
    return dict(module=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
       rows=sha(REGISTRY),press=sha(SIGN),web=sha(BILL),assign=sha(side(PUBLISHED)),training=sha(SEAL),
       sources=[sha(Path(v.__file__))for v in (value_dispatchdesk,value_pageparts,value_speechbank,
           value_clippingdesk,value_articleunits)],rules=list(RULES),slots=RESERVED)


def restore():
    # Retain only a verified primary body from a webpage. Exclude related cards and unverified contents.
    tic=monotonic();cfg=config()
    if not INTAKE.exists():
        a=source()
        lookup={v['uid']:v for v in items()if v['verified']}
        x=a['body'].sign().tocsr()
        articles=np.flatnonzero(a['channel']==SUBJECT)
        right=[];left=[];keep=np.ones(len(a['time']),bool);keep[articles]=False
        for j in articles:
            v=lookup.get(a['raw'][j])
            if not v:continue
            assert v['stamp']==a['time'][j]and v['signature']==a['hashes'][j]
            keep[j]=True
            for word in set(TOKEN.findall(v['text'].lower())):
                if word in a['col']:left.append(j);right.append(a['col'][word])
        u=csr_matrix((np.ones(len(left),np.uint8),(left,right)),shape=x.shape)
        x=x.multiply((a['channel']!=SUBJECT)[:,None]).tocsr()
        x.eliminate_zeros()
        x=(x+u).sign().tocsr()
        x.sort_indices()
        assert keep[articles].sum()==len(lookup)
        write_file(FILE,dict(ids=x.indices,rows=x.indptr,keep=keep,terms=a['tokens']))
        publish(INTAKE,dict(cfg=cfg,file=sha(FILE),n=int(keep.sum()),retained=len(lookup),
             seconds=monotonic()-tic,utc=utc()))
    assert read(INTAKE)['cfg']==cfg
    print('admitted',read(INTAKE)['n'],read(INTAKE)['retained'])


@lru_cache(1)
def library():
    d=read(INTAKE);assert d['cfg']==config()and d['file']==sha(FILE)
    with np.load(FILE,allow_pickle=False)as y:v=dict(y)
    h=readback(PUBLISHED)
    q=csr_matrix((np.ones(len(v['ids']),np.int16),v['ids'],v['rows']),shape=(len(v['keep']),len(v['terms'])))
    n=defaultdict(dict)
    for j,w in enumerate(h['provider']):n[str(w)][str(h['uid'][j])]=j
    return v['keep'],q.tocsc(),{k:i for i,k in enumerate(v['terms'])},dict(n),h


def local(z):
    keep,x,col,n,h=library()
    for room,work in sorted(n.items()):
        pos=np.array([work.get(w,-1)for w in z['ids']])
        valid=pos>=0;row=pos.clip(min=0)
        assert np.all(h['clock'][row[valid]]==z['times'][valid])
        first=h['ptr'][row];stop=h['ptr'][row+1]
        m=ranges(first,np.where(valid,stop,first),len(h['ref']))
        m=csr_matrix((m.data,h['ref'][m.indices],m.indptr),shape=(len(z['times']),x.shape[0]))
        m=m.multiply(keep[None,:]).tocsr()
        m.eliminate_zeros()
        when=np.where(m.getnnz(axis=1),h['latest'][row],0)
        assert np.all(when<z['times'])
        if not m.nnz:continue
        yield room,m,np.asarray(m.sum(axis=1)).ravel(),when,x,col


def global_(z):
    d=index()
    a=window(d,z['times'])
    y=a['start'];v=a['count']
    yield WIRE,ranges(y,y+v,len(d['metrics'])),v,a['stamp'],d['features'],d['col']


def services(z):
    yield from local(z)
    yield from global_(z)


def dictionary(z,a):
    pieces=[];terms=set()
    p=z['p'].mean(0)[a]
    for tag,m,vol,stamp,x,col in services(select(z,a)):
        if np.count_nonzero(vol)<SUPPORT:continue
        raw=(m@x.sign()).tocsr()
        days=raw.getnnz(axis=0)
        valid=[j for w,j in col.items()if days[j]>=SUPPORT and w.isalpha()and len(w)>=3 and w not in STOP]
        if not valid:continue
        back={v:str(k)for k,v in col.items()}
        # Train-side frequency only. The order of the global dictionary cannot resolve a tie.
        use=sorted(valid,key=lambda j:(-days[j],back[j]))[:FREQUENT]
        terms.update(back[j]for j in use)
        pieces.append((raw,vol,col))
    order=sorted(terms)
    assert len(order)>=6*RESERVED
    x=np.zeros((len(a),len(order)));hits=np.zeros_like(x,bool)
    for raw,vol,col in pieces:
        ids=np.array([col.get(s,-1)for s in order])
        y=raw[:,ids.clip(min=0)].toarray();y[:,ids<0]=0
        hits|=y>0
        x+=standard(measure(y,vol[:,None]),p)
    return dict(features=x,terms=np.asarray(order),idx=a,hits=hits)


def settings():
    return dict(self=sha(Path(__file__)),shelf=sha(INTAKE),parts=config(),seed=SEED)


def files(t):
    return SPACE/(t+'.json'),STORAGE/(t+'.npz')


def create():
    tic=monotonic();cfg=settings()
    if not REPORTS.exists():
        out={}
        for t in TASKS:
            if t not in eligible():continue
            h,p=files(t)
            if not h.exists():
                z=train(t);a,b,_,_=partition(z);assert max(z['end'][a])<min(z['times'][b])
                d=dictionary(z,a)
                write_file(p,d)
                publish(h,dict(cfg=cfg,sha=sha(p),size=len(d['terms']),end=int(max(z['end'][a]))))
            assert read(h)['cfg']==cfg and read(h)['sha']==sha(p)
            out[t]=sha(h)
            print(t,read(h)['size'],round(monotonic()-tic,2),flush=True)
        publish(REPORTS,dict(cfg=cfg,tasks=out,seconds=monotonic()-tic,utc=utc()))
    assert read(REPORTS)['cfg']==cfg


@lru_cache(7)
def menu(t):
    h,p=files(t);a=read(REPORTS)
    assert a['cfg']==settings()and a['tasks'][t]==sha(h)and read(h)['sha']==sha(p)
    with np.load(p,allow_pickle=False)as v:return dict(v)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('create','restore'))
    {'restore':restore,'create':create}[p.parse_args().step]()
