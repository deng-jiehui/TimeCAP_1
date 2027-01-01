"""Read only the earliest training publications, discover contrasting phrases and their time stability."""
from value_dispatches import (OUT,SEED,SEEDS,DAY,Path,TASKS,CACHE,SETUP,SPEC,read,utc,sha,digest,publish,
       table,np,lru_cache,Counter,defaultdict,monotonic,ArgumentParser,save_npz,data,stats,vote,training,
       signature,history,limit,controls,state,posterior,previous,ROOT,PRIVATE,LABEL,H,WIDTH,marker,normalized,
       load,ids,open_archive,closing,re)
from value_casebook import frequency,CONTRACT
from value_rehearse import current
from value_data import fixed
from value_prospect import eligible
from sklearn.feature_extraction.text import CountVectorizer,ENGLISH_STOP_WORDS
from scipy import sparse
import value_dispatches,value_casebook,sklearn

PATH=ROOT/'discovery'
INDEX=PATH/'complete.json'
PATTERN=r'(?u)\b[a-z][a-z]{1,19}\b'
STOP=ENGLISH_STOP_WORDS|set(('jan feb mar apr jun jul aug sep oct nov dec utc mon tue wed thu fri sat sun '
       'monday tuesday wednesday thursday friday saturday sunday january february march april august september '
       'october november december am pm edt est pdt pst cdt cst updated issuance previous forecast discussion').split())
POINTS=24
CUTOFF=4
FRESHNESS=DAY
BLIND=('settled','random','incidence')
RIDGE=1.


@lru_cache(6)
def details(kind=LABEL):
    with closing(open_archive(kind))as db:
        rows=db.execute('SELECT rowid,published,publisher,channel,part FROM releases ORDER BY rowid').fetchall()
    rows=[(0,0,'','',0)]+rows
    p,ts,source,chan,part=zip(*rows,strict=True)
    np.testing.assert_array_equal(p,np.arange(len(rows)))
    return dict(ts=np.array(ts),source=np.array(source),family=np.array(chan),part=np.array(part))


@lru_cache(7)
def elapsed(t):
    u=data(t);ts=u['times']
    assert np.all(np.diff(ts)>=0)
    span=np.diff(np.unique(ts),prepend=ts[0]-DAY)
    return np.maximum(FRESHNESS,span[np.searchsorted(np.unique(ts),ts)])


def visible(t,z,kind=LABEL):
    meta=details(kind);view=load(kind)
    for uid,j,cut in zip(z['ids'],z['ix'],z['times'],strict=True):
        group=ids(view,uid,cut)
        age=cut-meta['ts'][group]
        assert np.all(age>0)
        yield group[age<=elapsed(t)[j]]


def assembled(db,items):
    for i in range(0,len(items),600):
        group=[int(v)for v in items[i:i+600]]
        q='SELECT body FROM articles WHERE rowid IN ('+','.join('?'for _ in group)+') ORDER BY rowid'
        result=db.execute(q,group).fetchall()
        assert len(result)==len(group)
        for a, in result:yield a


def lexical(t,h,kind):
    # Bigram boundaries must not bridge separate paragraphs or documents.
    coverage=[];sentence=[]
    with closing(open_archive(kind))as db:
        for items in visible(t,h,kind):
            text=list(assembled(db,items))
            coverage.append(len(text))
            sentence.append(' qqbreakqq '.join(text))
    terms=CountVectorizer(token_pattern=PATTERN,binary=True,lowercase=True,
           ngram_range=(1,2),min_df=CUTOFF,max_df=.95,dtype=np.int32)
    design=terms.fit_transform(sentence)
    labels=terms.get_feature_names_out()
    keep=[i for i,q in enumerate(labels) if 'qqbreakqq'not in q and
       all(k not in STOP for k in q.split())]
    return design[:,keep].astype(float),labels[keep],coverage


def error(h,y):
    # Orthogonalize the earlier errors against a common state, including the seasonal cycle.
    p=h['p'];k=p.shape[1];x=h['context']
    delta=np.eye(k)[y]-p
    penalty=np.diag([0.]+[RIDGE]*(x.shape[1]-1))
    cal=np.linalg.solve(x.T@x+penalty,x.T@delta)
    return delta-x@cal


def relevance(design,delta):
    n,m=design.shape
    cnt=np.array(design.sum(0))[0]
    frac=cnt/n
    exposure=frac*(1.-frac)
    u=design.T@delta-cnt[:,None]*delta.mean(0)
    # Fixed chronological halves, for recurrence of direction only.
    segments=[]
    for region in np.array_split(np.arange(n),2):
        segments.append(design[region].T@(delta[region]-delta[region].mean(0)))
    r=u/np.sqrt(n*exposure[:,None]+RIDGE)
    return cnt,r,np.stack(segments)


def shortlist(labels,cnt,score,parts,mask):
    selected=[]
    # A bigram and its own root are one clue, not two distinct pieces of evidence.
    order=np.argsort(-np.where(mask,score,-np.inf),kind='stable')
    for i in order:
        if not mask[i]or score[i]<=0.:break
        phrase=labels[i]
        if any(set(phrase.split())&set(a['text'].split())for a in selected):continue
        selected.append(dict(text=str(phrase),count=int(cnt[i]),score=float(score[i]),
              consistent=bool(np.all(parts[:,i]>0))))
        if len(selected)==POINTS:break
    return selected


def derive(t,h,kind=LABEL):
    v,labels,sizes=lexical(t,h,kind)
    p=h['p'];y=h['y'];k=p.shape[1]
    n=len(p)
    result={}
    for role in BLIND:
        z=np.random.default_rng(SEED).permutation(y)if role=='random'else y
        delta=error(h,z)
        cnt,dim,parts=relevance(v,delta)
        by={}
        for j in range(k):
            support=parts[:,:,j]
            if role=='incidence':
                # A completely unlabelled vocabulary for equally sized automatic query sets.
                score=np.sqrt(cnt*(1.-cnt/n));support=np.ones_like(support)
            else:
                score=dim[:,j]*(.5+.5*(support>0.).all(0))
            by[str(j)]=shortlist(labels,cnt,score,support,cnt>=CUTOFF)
        result[role]=by
    return dict(task=t,examples=n,latest=int(h['end'].max()),first=int(limit(t,'fit')),families=kind,
       stamped=int(np.count_nonzero(sizes)),labels=np.bincount(y,minlength=k).tolist(),
       total=int(sum(sizes)),candidates=len(labels),ids=digest(h['ids'].tolist()),out=result)


def cfg():
    return dict(code=sha(Path(__file__)),posts=sha(marker()),clock=sha(SETUP),
        helpers=[sha(Path(m.__file__))for m in (value_dispatches,value_casebook)],model=sklearn.__version__,
        seed=SEED,seeds=list(SEEDS),states=list(BLIND),days=FRESHNESS,terms=PATTERN,points=POINTS,
        support=CUTOFF,ridge=RIDGE)


def build():
    start=monotonic();spec=cfg()
    if INDEX.is_file():
        evidence()
        return
    assert not (OUT/'frozen.json').exists()
    hashes={}
    for t in TASKS:
        f=PATH/(t+'.json')
        if not f.exists():
            tic=monotonic()
            h,z=history(t,'fit')
            assert h['end'].max()<z['times'].min()
            q=derive(t,h)
            publish(f,dict(spec=spec,item=q,seconds=monotonic()-tic,utc=utc()))
        r=read(f);d=r['item']
        assert r['spec']==spec and d['latest']<d['first']==limit(t,'fit')
        hashes[t]=sha(f)
        print(utc(),t,d['examples'],d['total'],d['candidates'],round(monotonic()-start,1))
    publish(INDEX,dict(cfg=spec,files=hashes,utc=utc(),seconds=monotonic()-start))


@lru_cache(1)
def evidence():
    meta=read(INDEX);assert meta['cfg']==cfg()
    items={}
    for t in TASKS:
        f=PATH/(t+'.json');r=read(f)
        assert meta['files'][t]==sha(f)and r['spec']==meta['cfg']
        items[t]=r['item']
    return items


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()
