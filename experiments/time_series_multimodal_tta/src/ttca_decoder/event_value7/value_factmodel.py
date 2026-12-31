"""A shared report encoder. Learn conditional log odds relative to the immutable probability forecast."""
from value_data import (OUT,SEED,SEEDS,TASKS,SPEC,SETUP,np,read,training,table,sha,publish,utc,
                        Path,lru_cache,Counter,defaultdict,digest,monotonic,ArgumentParser)
from value_panel import batch,PROMPTS
from value_offers import offers,mark,AUTOMATIC
from value_lessons import phases,frontiers
from scipy.sparse import csr_matrix,hstack
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize
import re

ROOT=OUT/'catalogue/conditional'
TYPES=('content','header','quantity','all')
REG=12.
VOCAB=dict(lowercase=True,binary=True,ngram_range=(1,2),min_df=12,max_features=5500,
           use_idf=False,norm='l2',dtype=np.float64,token_pattern=r'(?u)\b[a-zA-Z]{2,}\b')
ORDER=3
TEXT=re.compile(r'[a-z]+',re.I)
AMOUNT=re.compile(r'(?<![a-z0-9.])([-+]?(?:\d{1,4}(?:\.\d{1,5})?|\.\d{1,5}))(?![a-z0-9]|\.\d)',re.I)
CLOCK=re.compile(r'\b\d\d-\d\d \d\d:\d\d (?:to|through) \d\d-\d\d \d\d:\d\d(?: utc)?[: ]*')
PERCENT=re.compile(r'^\s*(?:%|percent\b)',re.I)
NONE=defaultdict(str)
FAMILIES=(*PROMPTS,AUTOMATIC)


@lru_cache(maxsize=22000)
def measurements(text):
    """Numbers keyed by their local measurement phrase. No station, topic or class-specific rules."""
    series=defaultdict(list)
    value={}
    for line in text.lower().splitlines():
        line=CLOCK.sub(' ',line)
        if ':' in line:
            head,rest=line.split(':',1)
            if len(head)<=55 and not re.search(r'\d\d:\d\d',line):
                values=[float(x)for x in AMOUNT.findall(rest)]
                if len(values)>1 and len(TEXT.findall(rest))<2:
                    name=' '.join(TEXT.findall(head)[:3])
                    if name:series['sequence '+name].extend(values)
                    continue
        for m in AMOUNT.finditer(line):
            s=float(m[0])
            if s>999 or s< -999:continue
            begin,end=line[max(0,m.start()-64):m.start()],line[m.end():m.end()+48]
            words=TEXT.findall(re.split('[.!?;,]',begin)[-1])
            for width in [2,3]:
                if len(words)<width:continue
                name=' '.join(words[-width:])
                kind='percent' if '%' in begin[-7:]or PERCENT.match(end) else 'raw'
                series[kind+' '+name].append(s)
    for key,v in series.items():
        values=np.array(v,float)
        scale=100. if key.startswith('percent ') else 1.
        if scale==1.:values=np.arcsinh(values)/4.
        else:values=values/scale
        for op,score in (('max',values.max()),('mean',values.mean()),('min',values.min())):
            value[key+' '+op]=float(np.clip(score,-2.,2.))
        value[key+' stated']=.25
    return value


def vectors(train,test,mode):
    """Only the fit prefix determines the vocabulary and scale."""
    assert mode in TYPES
    a=[];b=[]
    if mode!='quantity':
        key='headline' if mode=='header'else 'quote'
        vec=TfidfVectorizer(**VOCAB)
        a.append(vec.fit_transform(x[key]for x in train))
        b.append(vec.transform(x[key]for x in test))
    if mode in ('all','quantity'):
        numeric=DictVectorizer()
        x=numeric.fit_transform(measurements(v['quote']) for v in train)
        y=numeric.transform(measurements(v['quote']) for v in test)
        support=np.asarray((x!=0).sum(0)).ravel()>=12
        a.append(normalize(x[:,support],norm='l2'))
        b.append(normalize(y[:,support],norm='l2'))
    return hstack(a,format='csr'),hstack(b,format='csr')


def population(stage,when):
    """Expose the exploratory alternatives only in the already resolved period."""
    stories=[];probs=[];truths=[];weights=[];ids=[];times=[];groups=[]
    for part in phases(stage):
        rows,docs=offers(part)
        for t in read(SETUP)['eligible']:
            z=batch(t,part)
            eligible=np.flatnonzero(z['end']<when)
            if not len(eligible):continue
            target=training(t)[z['ix'][eligible]]
            for i,y in zip(eligible,target,strict=True):
                uid=z['ids'][i]
                row=rows[uid]
                assert row['time']==z['times'][i] and row['task']==t
                valid=list(dict.fromkeys(row['options'].values()))
                assert valid
                p=z['p'][:,i].mean(0)
                for k in valid:
                    v=docs[k]
                    assert v['published']<row['time']<=z['end'][i]<when
                    stories.append(v)
                    probs.append(np.pad(p,(0,ORDER-len(p))))
                    truths.append(y);ids.append(uid);groups.append(v['source'])
                    times.append(z['end'][i]);weights.append(1./len(valid))
    assert len(set(ids))==round(sum(weights)) and max(times)<when
    return dict(text=stories,p=np.stack(probs),y=np.array(truths),w=np.asarray(weights),
           id=np.asarray(ids),group=groups,latest=int(max(times)))


def empirical(stats,slopes,case_weights):
    # Subtract the mean lexical contribution in the observed genre. No task-specific parameters.
    means={}
    for g in set(stats):
        ix=np.flatnonzero(np.asarray(stats)==g)
        tmp=np.average(slopes[ix],axis=0,weights=case_weights[ix])
        means[g]=tmp*len(ix)/(len(ix)+REG)
    return means


def objective(theta,x,off,label,w,reg):
    b=theta.reshape(-1,ORDER)
    scores=x@b+off
    normal=logsumexp(scores,axis=1)
    f=np.sum(w*(normal-scores[np.arange(len(w)),label]))+.5*reg*(theta@theta)
    gradient=np.exp(scores-normal[:,None])
    gradient[np.arange(len(w)),label]-=1.
    g=x.T@(gradient*w[:,None])+reg*b
    return float(f),g.ravel()


def learn(x,p,labels,w,reg=REG):
    off=np.log(np.maximum(p,1.e-12))
    off[p==0]=-np.inf
    assert (p[np.arange(len(labels)),labels]>0.).all()
    m=minimize(objective,np.zeros(x.shape[1]*ORDER),args=(x,off,labels,w,reg),jac=True,
               method='L-BFGS-B',options=dict(maxiter=150,ftol=1.e-11,gtol=1.e-6))
    if not m.success:raise ValueError(str(m.message))
    return m.x.reshape(x.shape[1],ORDER),dict(steps=int(m.nit),loss=float(m.fun),
             norm=float(np.linalg.norm(m.x)),max_gradient=float(abs(m.jac).max()))


def direction(past,present,mode):
    x,y=vectors(past['text'],present,mode)
    theta,info=learn(x,past['p'],past['y'],past['w'])
    raw=y@theta
    centers=empirical(past['group'],x@theta,past['w'])
    current=raw-np.stack([centers.get(d['source'],np.zeros(ORDER))for d in present])
    return raw,current,info


def key(stage,t):return ROOT/stage/(t+'.npz')


def spec(stage):
    return dict(before=[sha(mark(p))for p in (*phases(stage),stage)],source=sha(Path(__file__)),
                seed=SEED,seeds=list(SEEDS),system='one shared likelihood, probability offset',
                regularization=REG,roles=list(TYPES))


def run(stage):
    from value_data import save_npz
    start=monotonic()
    flag=ROOT/stage/'complete.json'
    config=spec(stage)
    if flag.exists():
        assert read(flag)['spec']==config
        return
    assert not (OUT/'frozen.json').exists()
    present,lookup=offers(stage)
    ledger={};weights=[]
    for when,tasks in frontiers(stage).items():
        past=population(stage,when)
        ids={}
        for t in tasks:
            ids[t]=list(dict.fromkeys(k for uid in batch(t,stage)['ids']for k in present[uid]['options'].values()))
        docs=[lookup[k] for t in tasks for k in ids[t]]
        cuts=np.cumsum([len(ids[t])for t in tasks])[:-1]
        output={t:dict(keys=ids[t])for t in tasks}
        print(utc(),when,len(past['text']),len(docs),tasks)
        for h in TYPES:
            raw,current,info=direction(past,docs,h)
            weights.append(dict(head=h,when=when,training=len(past['text']),latest=past['latest'],**info))
            for name,a in ((h,raw),(h+'_centered',current)):
                for t,pack in zip(tasks,np.split(a,cuts),strict=True):output[t][name]=pack
        for t in tasks:
            ledger[t]=save_npz(key(stage,t),**output[t])
    publish(flag,dict(spec=config,files=ledger,optimization=weights,utc=utc(),seconds=monotonic()-start))


@lru_cache(14)
def fitted(t,stage):
    rec=read(ROOT/stage/'complete.json')
    path=key(stage,t)
    assert rec['spec']==spec(stage) and rec['files'][t]==sha(path)
    with np.load(path,allow_pickle=False)as f:
        d=dict(f)
    return {k:{uid:q for uid,q in zip(d['keys'],v)}for k,v in d.items()if k!='keys'}


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=['cal','review'])
    run(p.parse_args().stage)
