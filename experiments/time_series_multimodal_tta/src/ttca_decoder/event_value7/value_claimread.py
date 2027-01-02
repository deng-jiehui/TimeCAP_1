"""Same source, same time, same words. Distinguish support from evidence on the other side."""
from value_claimdesk import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean,index,window,REGISTRY,FILES,HOME,LABEL,MASKS,ALL,PARTS,postings,
    OFFSETS,csr_matrix,csc_matrix,TOKEN,CLIPS,MAX_TERMS,SUPPORT,FREQUENT,STOP,measure,
    standard,strength,summary,candidates,shortlist,expand,PUBLISHED,readback,side,REGISTER,
    initial_rows,SIGN,source,items,BILL,SUBJECT,ranges,SPACE,STORAGE,INTAKE,FILE,REPORTS,WIRE,RESERVED,
    STRENGTH,RULES,INITIAL,library,local,global_,services,menu,re)
import value_claimdesk
from value_clippingstudy import (vectors,storage,vi,META,signature,query,DRAFT_ARM,BASIC,
    AUTO,TRIAL as CARRIED,WIDTH,accept_topic,resolve,setup,cues,title_query,read_signal,sliced,
    DRAFTING,STATISTICAL,SEMANTIC,EXPAND,COLD,TOOLS,unique_orders)
from value_clippingask import ANGLES,header as ask,run,options
from value_clippingtrade import (DEFAULT,SAME,SAME_STAT,SAME_SEM,SAME_TOP,FORCE,BROAD,
    CONTROLS,COUNCIL,FRAMES,MARGINAL,EQUAL,FULL,price_data,agenda,appoint)
from value_clippingedit import POLICIES,SINGLE,STAGES_,present,DIRECTION
from value_inquiry import fetch
from value_incrementask import request
import value_clippingstudy,value_clippingtrade,value_clippingedit,value_inquiry,value_incrementask

_FRESH='latest'
_PREVIOUS='older'
SERVICES=('positive','negative','neutral','both')
SLOTS=(_FRESH,_PREVIOUS,'paths')


def key(u):
    if not u:return ()
    a,b=u
    assert len(a)==len(b)==RESERVED and len(set(a+b))==2*RESERVED
    return tuple(sorted(a)),tuple(sorted(b))


def readings(m,idx,x,requests,mask=ALL):
    shape=(m.shape[0],len(requests))
    out={k:np.zeros(shape,np.int32)for k in SERVICES}
    words=sorted({s for q in requests for v in q for s in v if s in idx})
    if not words or not m.nnz:return out
    h=x[:,[idx[w]for w in words]].copy()
    if mask!=ALL:
        h.data&=mask
        h.eliminate_zeros()
    h=h.sign().astype(np.int16)
    mapping={w:i for i,w in enumerate(words)}
    # Compact to paid documents in the outer call. Replicate only at the final aggregation.
    docs=np.unique(m.indices)
    if not len(docs):return out
    cover=m[:,docs]
    h=h[docs].tocsr()
    for i in range(0,len(requests),32):
        block=requests[i:i+32]
        w=np.zeros((len(words),len(block)*2),np.int16)
        for j,q in enumerate(block):
            if not q:continue
            a,b=key(q)
            for c,seq in enumerate((a,b)):
                for word in seq:
                    if word in mapping:w[mapping[word],2*j+c]=1
        counts=h@w
        yes,no=counts[:,0::2],counts[:,1::2]
        for k,y in zip(SERVICES,(yes>no,no>yes,(yes==no)&(yes>0),(yes>0)&(no>0)),strict=True):
            out[k][:,i:i+len(block)]=cover@y.astype(np.int32)
    return out


@lru_cache(1)
def rooms():return tuple(sorted(library()[3]))+(WIRE,)


def global_earlier(z):
    d=index();a=window(d,z['times'],OFFSETS[-1]);y=a['start'];v=a['count']
    return WIRE,ranges(y,y+v,len(d['metrics'])),v,a['stamp'],d['features'],d['col']


def views(z,modes):
    yield from services(z)
    if 'repeat'in modes:yield global_earlier(z)


def retrieve(z,requests,buy=None,modes=RULES):
    # Testing builds posting counts only for a requested column and its assigned decision rows.
    n=len(z['ids']);p=len(requests);cols=rooms();w=len(cols)
    if buy is None:buy=np.ones((n,p),bool)
    assert buy.shape==(n,p)
    ret={k:np.zeros((n,p,w),np.int32)for k in SERVICES}
    ret.update({k:np.zeros((n,w),np.int64)for k in ('count','stamp')})
    extra={}
    for key_ in ('older','paths'):
        if ('repeat'if key_=='older'else 'path_only')in modes:
            extra[key_]={k:np.zeros_like(v[...,0])for k,v in ret.items()}
    present=set()
    for tag,m,vol,when,x,col in views(z,modes):
        lag=tag in present
        assert not lag or tag==WIRE
        present.add(tag)
        j=cols.index(tag)
        targets=[] if lag else [(_FRESH,ALL)]
        if lag:targets=[(_PREVIOUS,ALL)]
        elif tag==WIRE and 'paths'in extra:targets.append(('paths',MASKS[0]))
        for target,mask in targets:
            a=extra[target]if target!=_FRESH else {k:v[...,j]for k,v in ret.items()}
            use=buy.any(1)&(vol>0)
            a['count'][use]=vol[use];a['stamp'][use]=when[use]
            # Queries sharing a plan may share physical scans. Never pass another query's return.
            g=defaultdict(list)
            if buy.all():g[tuple(range(p))]=np.flatnonzero(use).tolist()
            else:
                for i in np.flatnonzero(use):g[tuple(np.flatnonzero(buy[i]).tolist())].append(i)
            for ids,rows in g.items():
                if not ids or not rows:continue
                part=readings(m[rows],col,x,[requests[i]for i in ids],mask)
                for k,v in part.items():a[k][np.ix_(rows,ids)]=v
            assert np.all(a['stamp']<z['times'])
            assert np.all(a['positive']+a['negative']+a['neutral']<=a['count'][:,None])
    return ret|{k+'_'+j:v for k,m in extra.items()for j,v in m.items()}


def convert(bundle,mode):
    assert mode in RULES
    keys=(*SERVICES,'count','stamp')
    d={k:bundle[k]for k in keys}
    if mode in ('repeat','path_only'):
        other='older'if mode=='repeat'else 'paths'
        d={k:np.concatenate([a[...,:-1],bundle[other+'_'+k][...,None]],axis=-1)for k,a in d.items()}
    if mode in ('record_only','event_only'):
        mask=(np.arange(len(rooms()))==len(rooms())-1)==(mode=='event_only')
        d={k:np.where(mask,v,0)for k,v in d.items()}
    p,q=d['positive'],d['negative'];exposure=d['count'][:,None,:];ties=d['neutral']
    if mode=='support_only':raw=p;v=measure(p,exposure)
    elif mode=='opposition_only':raw=q;v=measure(q,exposure)
    elif mode=='presence':raw=p+q+ties;v=measure(raw,exposure)
    else:
        raw=p+q
        v=measure(p,exposure)-measure(q,exposure)
    return dict(raw=raw,reading=v,volume=d['count'],documents=d['count'],at=d['stamp'])


def cold(t,z,orders):
    a,b,_,_=partition(z)
    # The assignment of a search never sees returns on either retention interval.
    h=select(z,a);u=select(z,b)
    pair=convert(retrieve(select(z,np.r_[a,b]),orders,modes=(INITIAL,)),INITIAL)
    i=np.arange(len(a));j=np.arange(len(b))+len(a)
    outcome=read_signal(h,u,sliced(pair,i),sliced(pair,j))
    raw=pay(u,outcome['shift'])
    result=[]
    for j,q in enumerate(orders):
        aware=outcome['hit'][:,j]
        result.append(dict(pair=q,n=len(b),eligible=int((outcome['scanned']>0).sum()),
          visible=int(aware.sum()),mentions=int(outcome['known'][:,j].sum()),active=int(raw['active'][:,j].sum()),
          gain=float(raw['brier'][:,j].sum()),net=float(raw['net'][:,j].sum())))
    return result
