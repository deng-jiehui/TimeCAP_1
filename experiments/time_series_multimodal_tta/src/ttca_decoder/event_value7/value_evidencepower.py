"""Is there residual information in the source itself? All fits and checks here end before calibration."""
from value_data import (OUT,SEED,SEEDS,TASKS,SETUP,sha,read,publish,table,save_npz,np,utc,monotonic,
       ArgumentParser,Path,data,Counter,defaultdict,lru_cache,digest,vote,stats,DAY)
from value_eventclock import (EARLY,TRAIN,CLOSE,volume,catalog,receipt,informative,PLANNED,DIM)
from value_entrant import STAMP
from value_meaningbank import load as vectors,heading,calendar,text,normalize
from value_exposures import MARK as SHELF,load as numeric,FIXED_EQUIVALENT
from value_phraseplanseq import early,targets
from value_bodyresponse import prior,EPSILON,UNIT,MAXIMUM,REGULARIZATION,condition,ENOUGH
from value_backcast import moved,delivery
from value_check import metrics
from value_trials import absent
from value_linecredit import value_ as gain
import value_eventclock,value_exposures,value_meaningbank,value_bodyresponse
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.linalg import solve

ROOT=OUT/'discovery'/'increment'
MARK=ROOT/'prescreen.json'
READERS=('content','title','terms')
DAYS=('first','second')
PENALTY=1.
EXCLUDE=('UST curve','MOF curve','UST tender','MOF tender')
MAX_WORDS=2048


def sequence(t):
    a,pre=early(t);z,late,y=prior(t)
    assert a['end'][pre].max()<z['times'][late].min()
    assert len(pre)==len(set(a['ids'][pre])) and np.all(a['ix'][pre]<z['ix'][late[0]])
    ids=np.r_[a['ix'][pre],z['ix'][late]]
    p=np.concatenate([a['p'][:,pre].mean(0),z['p'][:,late].mean(0)])
    ends=np.r_[a['end'][pre],z['end'][late]]
    labels=np.r_[targets(t,a,pre),y[late]]
    assert len(labels)==len(ids) and np.all(labels>=0)
    return z,pre,late,ids,p,labels,ends


def numeric_sources(t,ids):
    d=numeric(t);clock=data(t)['times'][ids]
    np.testing.assert_array_equal(data(t)['ids'][ids],d['ids'][ids])
    for j,(group,family,name,title) in enumerate(d['records']):
        if name in EXCLUDE or group==FIXED_EQUIVALENT:continue
        cut=d['time'][ids,j]
        x=d['matrix'][ids][:,d['group']==j].copy()
        x[(cut<=0)|(cut>=clock)]=np.nan
        yield dict(group=group,source=name,feature=family,column=j,view='values',title=title),x


def packets(t,s,ix):
    q=volume(t,s);r=catalog(s)['tasks'][t]['rows']
    values=vectors(s);ptr,loc=calendar(t,s)
    assert len(q['owner'])==len(r)
    store=[]
    for i in ix:
        row=defaultdict(list);a,b=q['first'][i:i+2]
        idx=loc[ptr[i]:ptr[i+1]];by_id=defaultdict(list)
        for j in idx:by_id[int(values['owner'][j])].append(int(values['j'][j]))
        for u in range(a,b):
            if q['planned'][u]:continue
            segments=by_id[r[u]['id']]
            assert segments and q['when'][u]<q['cut'][i] and len(segments)==r[u]['pieces']
            message=' '.join(text(v)for v in segments)
            row[r[u]['kind']].append((q['X'][u],q['header'][u],message))
        store.append(row)
    return store


def documents(t,pre,late):
    training=packets(t,EARLY,pre);later=packets(t,TRAIN,late)
    rows=training+later
    for source in sorted(set().union(*(r.keys()for r in training))):
        if sum(source in r for r in training)<ENOUGH:continue
        m=len(rows);i=np.array([j for j,r in enumerate(rows)if source in r])
        meta=dict(group='publication',source=source,feature=source,column=-1,title=source)
        for k in range(2):
            x=np.full((m,DIM),np.nan)
            for j in i:x[j]=normalize(np.mean([v[k]for v in rows[j][source]],0))
            yield meta|dict(view=READERS[k]),x
        # A mechanical lexicon control. Vocabulary, IDF and counts frozen at the end of EARLY.
        texts=[' '.join(v[2]for v in r.get(source,[]))for r in rows]
        emb=TfidfVectorizer(stop_words='english',min_df=3,max_features=MAX_WORDS,sublinear_tf=True,
                            token_pattern=r'(?u)\b[a-z][a-z\-]+\b')
        if not any(texts[:len(pre)]):continue
        try:emb.fit(texts[:len(pre)])
        except ValueError:continue
        x=np.full((m,len(emb.vocabulary_)),np.nan)
        x[i]=emb.transform([texts[j]for j in i]).toarray()
        yield meta|dict(view=READERS[2]),x


def remove_expected(p,x,hist,idx):
    # An unavailable column cannot trigger a correction. Estimate its conditional mean on observed rows.
    c=condition(p)
    support=np.isfinite(x[hist]);x0=x[hist];counts_=support.sum(0)
    inside=counts_>=ENOUGH
    parts=np.r_[hist,idx]
    if not inside.any():return np.zeros((len(parts),0))
    q=x[parts][:,inside].copy()
    ok=np.isfinite(q);q[~ok]=0.
    a=c[hist];dim=a.shape[1];penalty=np.diag([0.]+[REGULARIZATION]*(dim-1))
    if np.all(ok[:len(hist)]):
        beta=solve(a.T@a+penalty,a.T@q[:len(hist)],assume_a='pos')
    else:
        gram=(ok[:len(hist)].T@(a[:,:,None]*a[:,None,:]).reshape(len(a),-1)).reshape(-1,dim,dim)
        rhs=q[:len(hist)].T@a
        beta=np.linalg.solve(gram+penalty,rhs[...,None])[...,0].T
    return np.where(ok,q-c[parts]@beta,0.)


def transfer(p,y,raw,hist,idx,scale):
    # Learn a source-specific innovation from older forecast residuals. Normalize total feature
    # energy, so more words or channels alone do not give a source a larger update budget.
    v=remove_expected(p,raw,hist,idx)
    n=len(hist);q=p.shape[1];available=(v[:n]!=0).any(1)
    if available.sum()<ENOUGH:return np.zeros((len(idx),q))
    if scale:
        dev=np.sqrt(np.sum(v[:n]**2,axis=0)/np.maximum(1.,np.count_nonzero(v[:n],axis=0)))
        v=np.clip(np.divide(v,dev,out=np.zeros_like(v),where=dev>EPSILON),-3.,3.)
    size=np.sqrt((v[:n]**2).sum()/max(1,available.sum()))
    if size<=EPSILON:return np.zeros((len(idx),q))
    v/=size
    h=v[:n];r=v[n:]
    factor=(1.-(p[hist]**2).sum(1))/(q-1)
    actual=np.eye(q)[y[hist]]-p[hist]
    z=np.sqrt(factor)[:,None]*h
    g=h.T@actual
    if len(z)<z.shape[1]:
        m=solve(z@z.T+PENALTY*np.eye(n),z@g,assume_a='pos')
        step=r@(g-z.T@m)/PENALTY
    else:step=r@solve(z.T@z+PENALTY*np.eye(z.shape[1]),g,assume_a='pos')
    step-=step.mean(1,keepdims=True)
    assert np.isfinite(step).all()
    return step/np.maximum(1.,np.max(abs(step),axis=-1,keepdims=True)/MAXIMUM)


def batches(z,pre,late,ends):
    # No knowledge of any outcome from the period that begins at the first decision of the batch.
    for n in range(0,len(late),UNIT):
        j=late[n:n+UNIT];cut=z['times'][j].min()
        hist=np.flatnonzero(ends<cut)
        i=np.arange(n,n+len(j))+len(pre)
        assert len(hist) and max(hist)<min(i) and ends[hist].max()<cut
        yield hist,i


def report(t,z,pre,late,y,meta,observed,steps):
    truth=np.full(len(z['ix']),-1,int);truth[late]=y[len(pre):]
    active=observed[len(pre):]
    assert not steps[~active].any()
    g,f=gain(z,late,steps[:,None],truth);g=g[:,0];f=f[:,0]
    correction=moved(z['p'][:,late],steps[None])
    a=z['pred'][:,late]
    b=(z['off'][:,late]+z['slope'][:,late]*correction).argmax(-1)
    c0=vote(a,z['p'].shape[-1])==truth[late];c1=vote(b,z['p'].shape[-1])==truth[late]
    for label,ix in zip(('all',*DAYS),[np.arange(len(late)),*np.array_split(np.arange(len(late)),2)]):
        old=metrics(z,truth[late[ix]],a[:,ix],z['p'][:,late[ix]])
        new=metrics(z,truth[late[ix]],b[:,ix],correction[:,ix])
        yield dict(task=t,part=label,**meta,n=len(ix),available=int(active[ix].sum()),gain=float(g[ix].sum()),
             net=float(f[ix].sum()),fixes=int(np.sum(c1[ix]&~c0[ix])),harms=int(np.sum(c0[ix]&~c1[ix])),
             delta_f1=float(new['macro_f1']-old['macro_f1']),base=old['macro_f1'],f1=new['macro_f1'],
             auroc=new['auroc'],delta_auc=float(new['auroc']-old['auroc']))


def run_one(t):
    z,pre,late,ids,p,y,ends=sequence(t)
    stats=[];moves=[];raw=[]
    from itertools import chain
    for meta,x in chain(numeric_sources(t,ids),documents(t,pre,late)):
        ok=np.isfinite(x).any(1)
        if ok[:len(pre)].sum()<ENOUGH:continue
        pieces=[transfer(p,y,x,hist,idx,meta['view']=='values') for hist,idx in batches(z,pre,late,ends)]
        step=np.concatenate(pieces)
        assert len(step)==len(late)
        stats.extend(report(t,z,pre,late,y,meta,ok,step))
        moves.append(step);raw.append(ok[len(pre):])
    return stats,dict(step=np.asarray(moves),seen=np.asarray(raw),ix=z['ix'][late],dates=z['dates'][late])


def config():
    return dict(script=sha(Path(__file__)),source=[sha(Path(m.__file__))for m in (
        value_eventclock,value_exposures,value_meaningbank,value_bodyresponse)],seed=SEED,seeds=list(SEEDS),
        train=sha(SETUP),check=sha(STAMP),numerical=sha(SHELF),fresh=[sha(receipt(s))for s in (EARLY,TRAIN)],
        vocab=MAX_WORDS,regularization=PENALTY,controls=REGULARIZATION,cap=float(MAXIMUM),
        min_count=ENOUGH,batch=UNIT,scope='original training prefix, before calibration, diagnostics only')


def run():
    tic=monotonic();cfg=config()
    if MARK.exists():assert read(MARK)['spec']==cfg;return
    overall=[];files={}
    for t in TASKS:
        if t not in informative():continue
        f=ROOT/(t+'.json');dest=f.with_suffix('.npz')
        if not f.exists():
            report_,d=run_one(t)
            if dest.exists():
                with np.load(dest,allow_pickle=False)as u:
                    for k,v in d.items():np.testing.assert_array_equal(u[k],v)
            else:save_npz(dest,**d)
            publish(f,dict(spec=cfg,report=report_,artifact=sha(dest)))
        o=read(f)
        assert o['spec']==cfg and o['artifact']==sha(dest)
        files[t]=sha(f);overall+=o['report']
        print(utc(),t,len(o['report'])//3,round(monotonic()-tic,2),flush=True)
    publish(MARK,dict(spec=cfg,files=files,table=table(MARK.with_suffix('.csv'),overall),utc=utc(),
                      seconds=monotonic()-tic))


if __name__=='__main__':ArgumentParser().parse_args();run()
