"""Estimate how the likelihood associated with *the same claim* changes across issuance times.
Historical differences in prevalence between publishers are not evidence about the current claim.
"""
from value_data import (TASKS,SEED,SEEDS,OUT,Path,publish,sha,digest,read,table,np,Counter,
                         defaultdict,lru_cache,monotonic,utc,ArgumentParser,save_npz,training)
from value_witness import (embed,center,cycles,aligned,receipt,design,MIN_RELEASES)
from value_schemas import basis,revision,periods
from value_panel import batch,posterior
from value_contrast import condition
from value_check import metrics,brier
from value_routine import keys
from value_views import unified,mark,BASE
from value_lessons import phases
from value_timing import mark as originated
from value_factmodel import VOCAB
from scipy.sparse import hstack,csr_matrix
from scipy.special import logsumexp
from scipy.optimize import minimize
from datetime import datetime,timezone
from sklearn.feature_extraction.text import TfidfVectorizer
import value_witness
import re


ROOT=OUT/'catalogue/terms'
REGULARIZATION=3.
MIN_SUPPORT=40
PHRASES=re.compile('[a-z]{2,}')
DATES=re.compile(r'^\d\d-\d\d (\d\d):(\d\d) to \d\d-\d\d (\d\d):(\d\d)(?: UTC)?:?\s+')
VIEWS=('title','keywords','numeric','clauses')
OUTPUTS=('fresh','full','independent')
ARCHIVE=('standard','facts','constraint')


def timed(text):
    # A word in a released event interval is attributed to its start hour. No issue or calendar date.
    result=[]
    for line in text.splitlines():
        m=DATES.match(line)
        if not m:continue
        start=int(m[1])*60+int(m[2])
        end=int(m[3])*60+int(m[4])
        for shift in range(4):
            if not ((shift*360+180-start)%1440 < ((end-start)%1440 or 1440)):continue
            result.extend('v'+str(shift)+k for k in PHRASES.findall(line.lower()))
    return ' '.join(result)


def encode(train,test):
    a=embed(train,test)
    # Retain a global representation when there are no clocked clauses.
    timed_=TfidfVectorizer(**dict(VOCAB,min_df=MIN_RELEASES,token_pattern=r'\bv\d[a-z]+\b',ngram_range=(1,1)))
    try:
        fit=timed_.fit_transform(timed(d['quote'])for d in train)
        later=timed_.transform(timed(d['quote'])for d in test)
    except ValueError as err:
        if 'empty vocabulary'not in str(err) and 'terms remain'not in str(err):raise
        fit=csr_matrix((len(train),0))
        later=csr_matrix((len(test),0))
    a['period']=[fit,later]
    a['clauses']=[hstack([a['joint'][j],a['period'][j]],format='csr')for j in (0,1)]
    return dict(title=a['header'],keywords=a['text'],numeric=a['units'],clauses=a['clauses'])


def train_and_project(x,u,p,test,y):
    """Compute a within-stream score and then remove the part predicted by the original distribution."""
    n,k=p.shape
    if x.shape[1]==0:return {s:np.zeros_like(test)for s in OUTPUTS}
    means=np.asarray(x.mean(axis=0))
    empirical=(np.bincount(y,minlength=k)+1)/(n+k)
    row=np.arange(n)
    def fit(flat):
        prior=np.log(np.maximum(empirical if flat else p,1.e-9))
        def objective(theta):
            a=theta.reshape(-1,k)
            f=x@a-means@a+prior
            denom=logsumexp(f,axis=1)
            loss=np.sum(denom-f[row,y])+.5*REGULARIZATION*theta@theta
            grad=np.exp(f-denom[:,None])
            grad[row,y]-=1.
            d=x.T@grad-means.T@grad.sum(0,keepdims=True)
            return loss,d.ravel()+REGULARIZATION*theta
        q=minimize(objective,np.zeros(k*x.shape[1]),jac=True,method='L-BFGS-B',
            options=dict(ftol=1.e-10,maxiter=150))
        assert q.success,str(q.message)
        return q.x.reshape(-1,k)
    c=fit(True)
    independent=center(u@c-means@c)
    r=fit(False)
    full=center(u@r-means@r)
    a=basis(p)
    model=np.linalg.solve(a.T@a+np.diag([0.]+[2.]*(a.shape[1]-1)),a.T@center(x@r-means@r))
    fresh=full-basis(test)@model
    return dict(full=full,fresh=fresh,independent=independent)


def learning(rows,publication):
    seen=set();train=[]
    for i,(_,ts,end,p,y,options)in enumerate(rows):
        if publication not in options:continue
        d=options[publication]
        key=d['issuer'],d['published']
        if key in seen:continue
        seen.add(key)
        assert d['published']<ts
        train.append((p,y,d))
    return train


def solve(rows,queries):
    """All delivered messages get a prediction. Unseen publishers have zero residuals."""
    months=defaultdict(list)
    for i,(_,d,p)in enumerate(queries):
        months[d['source']].append(i)
    n=len(queries)
    k=len(rows[0][3])
    pred={m+'_'+r:np.zeros((n,k))for r in VIEWS for m in OUTPUTS}
    logs={}
    for genre,j in sorted(months.items()):
        train=learning(rows,genre)
        logs[genre]=dict(n=len(train),applications=len(j))
        if len(train)<MIN_SUPPORT:continue
        p,y,docs=zip(*train,strict=True)
        # Fit only to historical documents and their own prior before observing any new outcome.
        feats=encode(docs,[queries[i][1] for i in j])
        for r,(x,u)in feats.items():
            values=train_and_project(x,u,np.stack(p),np.stack([queries[i][2]for i in j]),np.asarray(y))
            for m,v in values.items():
                pred[m+'_'+r][j]=v
    return pred,logs


def candidates(t,stage,policies):
    # Current as-of documents only. Hash-identical text returned by two policies is evaluated just once.
    z= batch(t,stage)
    p=z['p'].mean(0)
    candidates={}
    items,docs=aligned(stage)
    if policies:
        panel,names=unified(t,stage,tuple(k for k in policies if k!=BASE))
    for i,uid in enumerate(z['ids']):
        for slot,ref in items[uid]['options'].items():
            d=docs[ref]
            candidates[uid+':'+slot]=dict(d)
        if policies:
            for j,arm in enumerate(names):
                doc=panel['doc'][i,j]
                if not doc:continue
                candidates[uid+':dense/'+arm]=dict(source=panel['stream'][i,j],article=doc,
                   published=panel['time'][i,j],issuer=panel['issuer'][i,j],headline=panel['headline'][i,j],
                   quote=panel['passage'][i,j],body=panel['passage_id'][i,j])
    unique={};recs=[];slots=[]
    index={str(u):i for i,u in enumerate(z['ids'])}
    for key,d in candidates.items():
        i=index[key.rsplit(':',1)[0]]
        assert d['published']<z['times'][i]
        h=i,d['body'],d['article'],d['source']
        if h not in unique:
            unique[h]=len(recs)
            recs.append((i,d,p[i]))
        slots.append(unique[h])
    return list(candidates),slots,recs


def label(stage,policies):
    return ROOT/stage/('_'.join(policies) if policies else 'diagnosis')/'complete.json'


def run(stage,policies):
    tic=monotonic()
    path=label(stage,policies)
    cfg=dict(training=design(stage),code=sha(Path(__file__)),regularization=REGULARIZATION,seed=SEED,
            min_issues=MIN_SUPPORT,inputs={p:sha(mark(stage,p))for p in policies})
    if path.exists():
        assert read(path)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    files={};log=[]
    for tasks,rows in cycles(stage):
        jobs={t:candidates(t,stage,policies)for t in tasks}
        total=[entry for t in tasks for entry in jobs[t][2]]
        assert max(r[2]for r in rows)<min(batch(t,stage)['times'].min()for t in tasks)
        pred,summary=solve(rows,total)
        j=0
        for t in tasks:
            fields,slots,issued=jobs[t]
            n=len(issued)
            dest=path.parent/(t+'.npz')
            payload=dict(keys=np.asarray(fields),indices=np.array(slots),
                         **{k:v[j:j+n]for k,v in pred.items()})
            if dest.exists():
                with np.load(dest,allow_pickle=False)as h:
                    for k,v in payload.items():np.testing.assert_array_equal(h[k],v)
                files[t]=sha(dest)
            else:files[t]=save_npz(dest,**payload)
            j+=n
        assert j==len(total)
        log.append(dict(fit=digest([r[0]for r in rows]),matured=len(rows),last=int(max(r[2]for r in rows)),
                        applications=len(total),issues=summary))
        print(utc(),tasks,len(rows),len(total),round(monotonic()-tic,1))
    publish(path,dict(spec=cfg,files=files,support=log,seconds=monotonic()-tic,utc=utc()))


@lru_cache(14)
def known(t,stage,policies=()):
    path=label(stage,policies)
    file=path.parent/(t+'.npz')
    assert read(path)['files'][t]==sha(file)
    with np.load(file,allow_pickle=False)as h:
        position=dict(zip(h['keys'],h['indices'],strict=True))
        bank={k:h[k]for k in h.files if k not in ('keys','indices')}
    return position,bank


def fetch(t,stage,method,arms,policies=()):
    pos,pred=known(t,stage,policies)
    ids=batch(t,stage)['ids']
    idx=np.array([pos.get(str(uid)+':'+arm,-1) for uid,arm in zip(ids,arms,strict=True)])
    return idx>=0,np.where((idx>=0)[:,None],pred[method][idx.clip(min=0)],0.)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    p.add_argument('--policies',nargs='*',default=[])
    a=p.parse_args()
    run(a.stage,tuple(a.policies))
