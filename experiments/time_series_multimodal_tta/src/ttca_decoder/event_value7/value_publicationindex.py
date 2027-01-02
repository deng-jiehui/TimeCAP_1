"""Index distinct passages per visible publication. Choosing a passage cannot change release time."""
from value_pairedask import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,SPEC,write_file,
    combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,possible,pay,amounts,price,accepted,MAXIMUM,
    RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,freeze,metadata,
    review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,storage,vi,META,
    signature,permutations,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,prepare)
from value_pairedask import (fixed,normalize,query,labels,load,calendar,state,MAX_AGE,DIM,
    STORE,FIRST_DIR,STORE_PAIRS,SEARCH,TOPICS,AUTO,CLASS,TASK,BASIC,HELP,DEFAULTS,
    prompt,settings,draft,saved,automatic,strings,params,embed,probes)
import value_pairedask,value_meaningbank

RECORD=STORE/'document'
LOCAL=STORE_PAIRS/'documents'
STAGES=(EARLY,TRAIN,CLOSE,'review')


def facts(values):
    # The medoid is a real passage, tied by the stable document offset.
    assert len(values)>=2 and np.isfinite(values).all()
    center=normalize(values.mean(0))
    return center,int(np.argmax(values@center))


def layout(d):
    ids=d['owner'];x=d['keys']
    order=np.lexsort((d['j'],ids))
    bounds=np.r_[0,1+np.flatnonzero(np.diff(ids[order])!=0),len(order)]
    keys=[];ptr=[0];documents=[];clocks=[];reference=[];centers=[]
    for a,b in zip(bounds,bounds[1:]):
        group=order[a:b]
        if len(group)<2:continue
        stamped=d['time'][group]
        assert np.all(stamped==stamped[0])
        i=group[np.sort(np.unique(x[group],return_index=True)[1])]
        if len(i)<2:continue
        v,index=facts(d['X'][x[i]])
        keys.extend(i.tolist());ptr.append(len(keys))
        reference.append(int(i[index]));centers.append(v)
        documents.append(ids[i[0]]);clocks.append(stamped[0])
    return dict(doc=np.asarray(documents,int),time=np.asarray(clocks,int),
           ptr=np.asarray(ptr,int),positions=np.asarray(keys,int),ref=np.asarray(reference,int),x=np.stack(centers))


def visible(t,s,d,m):
    z=state(t,s);ptr,locations=calendar(t,s);p=[0];v=[]
    address=np.full(int(m['doc'].max())+1,-1,int)
    address[m['doc']]=np.arange(len(m['doc']))
    for i,at in enumerate(z['times']):
        r=locations[ptr[i]:ptr[i+1]]
        docs=np.unique(d['owner'][r]);docs=docs[docs<len(address)]
        j=address[docs];j=j[j>=0]
        delta=at-m['time'][j]
        assert np.all((delta>0)&(delta<=MAX_AGE))
        k=m['ptr'][j];n=m['ptr'][j+1]-k
        assert np.all(n>=2)
        # Never include a passage just because another part of the document is visible.
        u=np.repeat(k-np.cumsum(n)+n,n)+np.arange(n.sum())
        assert np.isin(m['positions'][u],r).all()
        v.extend(j.tolist());p.append(len(v))
    return {t+'_ptr':np.asarray(p,int),t+'_rows':np.asarray(v,int),t+'_ix':z['ix']}


def note(s):return RECORD/(s+'.json')
def path(s):return LOCAL/(s+'.npz')


@lru_cache(None)
def cfg(s):
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=s,
          reference=sha(labels(s)),reader=sha(Path(value_meaningbank.__file__)),
          duplication='same embedding text only once per document',maximum_age=MAX_AGE)


def prepare_stage(s):
    start=monotonic();spec=cfg(s);f=note(s)
    if not f.exists():
        d=load(s);m=layout(d)
        for t in TASKS:
            if t in eligible():m.update(visible(t,s,d,m))
        path(s).parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        write_file(path(s),m)
        publish(f,dict(spec=spec,digest=sha(path(s)),n=len(m['x']),units=len(m['positions']),
          distinct=len(np.unique(d['keys'][m['positions']])),utc=utc(),seconds=monotonic()-start))
    a=read(f);assert a['spec']==spec and sha(path(s))==a['digest']
    print(utc(),s,a['n'],a['units'],a['distinct'],round(a['seconds'],1),flush=True)


@lru_cache(2)
def index(s):
    info=read(note(s));assert info['spec']==cfg(s)and sha(path(s))==info['digest']
    with np.load(path(s),allow_pickle=False)as src:return dict(src)


def mapping(m,t,ix):
    k=m[t+'_ix']
    assert np.all(k[1:]>k[:-1])
    x=np.searchsorted(k,ix)
    np.testing.assert_array_equal(k[x],ix)
    return x


def document_rank(v,times,segments,scores):
    # Issuance time and position are only tie-breakers in one cutoff's eligible menu.
    if not len(v):return np.full(scores.shape[1],-1,int)
    order=np.lexsort((segments[v],-times[v]))
    return v[order[scores[v[order]].argmax(0)]]


def shelves(t,s,ix,q):
    assert len(q)and q.shape[1]==DIM
    m=index(s)
    keys=mapping(m,t,ix)
    ptr=m[t+'_ptr'];rows=m[t+'_rows']
    scores=m['x']@q.T
    return np.stack([document_rank(rows[ptr[j]:ptr[j+1]],m['time'],m['doc'],scores)for j in keys])


def addresses(book):
    return list(dict.fromkeys(text for pair in book for text in pair))


def retrieve(t,s,ix,book,get):
    assert len(book)
    d=load(s);m=index(s)
    terms=addresses(book);lookup={item:j for j,item in enumerate(terms)}
    v=np.stack([get(u)for u in terms]).astype(np.float32)
    owner=shelves(t,s,ix,v)
    src,dst=np.array([[lookup[i],lookup[j]]for i,j in book],int).T
    selected=owner[:,src];pos=np.full_like(selected,-1);base=pos.copy()
    for doc in np.unique(selected[selected>=0]):
        i,j=np.where(selected==doc)
        p=m['positions'][m['ptr'][doc]:m['ptr'][doc+1]]
        q=d['X'][d['keys'][p]]
        # Always charge the two slots, even when the query finds the typical passage.
        x=q@v.T
        pos[i,j]=p[x.argmax(0)[dst[j]]]
        base[i,j]=m['ref'][doc]
        assert (d['owner'][p]==m['doc'][doc]).all()
    valid=selected>=0
    np.testing.assert_array_equal(valid,pos>=0)
    np.testing.assert_array_equal(valid,base>=0)
    np.testing.assert_array_equal(d['time'][pos[valid]],d['time'][base[valid]])
    return dict(owner=selected,chosen=pos,baseline=base,ix=ix)


def values(s,ledger,style='contrast'):
    d=load(s);j,k=ledger['chosen'],ledger['baseline']
    a,b=d['X'][d['keys'][j]],d['X'][d['keys'][k]]
    z={'contrast':a-b,'raw':a,'typical':b}[style]
    z[j<0]=0.
    assert np.isfinite(z).all()
    return z


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=STAGES,nargs='+')
    for s in p.parse_args().stage:prepare_stage(s)
