"""Independent likelihood and conditional innovation of an actual report. No task identifiers as features."""
from value_data import (OUT,CACHE,Path,np,read,sha,table,publish,utc,SEEDS,SEED,TASKS,SPEC,SETUP,ArgumentParser,
                       defaultdict,lru_cache,monotonic,save_npz,digest,training,Counter)
from value_unique import aligned,numeric,feasible,logical_clock,mark,pool,periods
from value_panel import batch,posterior
from value_contrast import condition,center
from value_factmodel import phases,VOCAB
from scipy.sparse import hstack,csr_matrix
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import normalize
import value_unique
import value_timing
import re

ROOT=OUT/'catalogue/witness'
REPRESENTATIONS=('text','header','units','joint')
VARIANTS=('increment','independent')
REG=3.
MIN_RELEASES=24
NUM_WORD=re.compile(r'\b[0-9]+(?:[.:][0-9]+)*\b')
SPACE=re.compile(r'\s+')
SIZES=dict(text=1.,header=1.,units=1.)


def text_features(items,field):
    # Remove timestamps and numeric magnitudes from prose. Keep measurement words.
    return [SPACE.sub(' ',NUM_WORD.sub(' ',v[field]))for v in items]


def amounts(x):
    return {k:q for k,q in numeric(x['quote']).items()if feasible(k)}


def units(source,observed):
    # Stable measurements must appear in different releases. Document presence is not a magnitude.
    counts=defaultdict(set)
    for row in source:
        for f in amounts(row):counts[f].add((row['issuer'],row['published']))
    keep={k for k,dates in counts.items()if len(dates)>=MIN_RELEASES}
    if not keep:return [csr_matrix((len(x),0))for x in [source,observed]]
    numeric_data=DictVectorizer()
    lookup=lambda row:{k:v for k,v in amounts(row).items()if k in keep}
    fit=numeric_data.fit_transform(lookup(v)for v in source)
    test=numeric_data.transform(lookup(v)for v in observed)
    sums=np.asarray(fit.sum(axis=0)).ravel()
    n=np.bincount(fit.indices,minlength=fit.shape[1])
    mu=sums/n
    sd=np.sqrt(np.maximum(np.asarray(fit.power(2).sum(0)).ravel()/n-mu**2,0.))
    for x in (fit,test):
        j=x.indices
        x.data=np.where(sd[j]>1.e-7,np.clip((x.data-mu[j])/np.maximum(sd[j],1.e-7),-3,3),0.)
        x.eliminate_zeros()
    return [normalize(v)for v in (fit,test)]


def embed(early,observed):
    matrix={}
    for name,field in (('text','quote'),('header','headline')):
        vec=TfidfVectorizer(**dict(VOCAB,use_idf=True,min_df=MIN_RELEASES))
        fit=text_features(early,field)
        try:x=vec.fit_transform(fit)
        except ValueError as e:
            if 'terms remain'not in str(e) and 'empty vocabulary'not in str(e):raise
            matrix[name]=[csr_matrix((len(a),0)) for a in (early,observed)]
            continue
        matrix[name]=[x,vec.transform(text_features(observed,field))]
    matrix['units']=units(early,observed)
    matrix['joint']=[hstack((matrix['text'][i],matrix['units'][i]),format='csr')for i in (0,1)]
    return matrix


def flatten(rows):
    group=defaultdict(list)
    flat=[]
    for i,(uid,issue,end,p,y,docs)in enumerate(rows):
        seen=set()
        for topic,d in sorted(docs.items()):
            if d['body']in seen:continue
            seen.add(d['body'])
            assert d['published']<issue
            edition=(d['issuer'],d['published'],d['article'])
            group[edition].append(i)
            flat.append((d,i,edition))
    total=Counter(k for _,k,_ in flat)
    w=np.array([1./(total[j]*len(group[ed])) for _,j,ed in flat])
    priors=np.stack([row[3]for row in rows])
    labels=np.array([row[4]for row in rows])
    ix=np.array([j for _,j,_ in flat])
    return [d for d,_,_ in flat],priors[ix],labels[ix],w


def optimize(flat,x,p,y,w):
    k=p.shape[-1]
    base=np.bincount(y,weights=w,minlength=k)+1.
    base=base/base.sum()
    mu=np.broadcast_to(base,p.shape) if flat else p
    offset=np.log(np.maximum(mu,1.e-10))
    rows=np.arange(len(y))
    def criterion(theta):
        mat=theta.reshape(-1,k)
        z=offset+x@mat
        normal=logsumexp(z,axis=1)
        err=normal-z[rows,y]
        loss=w@err+.5*REG*(theta@theta)
        deriv=np.exp(z-normal[:,None])
        deriv[rows,y]-=1.
        grad=x.T@(deriv*w[:,None])+REG*mat
        return float(loss),grad.ravel()
    if not x.shape[-1]:return np.zeros((0,k)),dict(iterations=0,loss=None,base=base.tolist())
    r=minimize(criterion,np.zeros(x.shape[1]*k),method='L-BFGS-B',jac=True,
           options=dict(maxiter=150,ftol=1.e-11,gtol=1.e-6))
    assert r.success, str(r.message)
    return r.x.reshape(-1,k),dict(iterations=int(r.nit),loss=float(r.fun),base=base.tolist())


def estimate(rows,visible):
    src,p,y,w=flatten(rows)
    projections=embed(src,visible)
    outputs={};logs={}
    for key in REPRESENTATIONS:
        x,q=projections[key]
        for mode in VARIANTS:
            label=mode+'_'+key
            coef,summary=optimize(mode=='independent',x,p,y,w)
            outputs[label]=center(q@coef)
            logs[label]=dict(**summary,features=x.shape[-1])
    return outputs,dict(fit=len(src),issued=len(visible),unique=len(rows),total=float(w.sum()),
              fits=logs,latest=max(int(r[2])for r in rows),parents=digest([v[0]for v in rows]))


def cycles(stage):
    members=defaultdict(list)
    with logical_clock():
        for t in TASKS:
            rows=pool(t,stage)
            stamp=digest([r[0]for r in rows])
            members[stamp].append((t,rows))
    for group in members.values():
        yield [t for t,_ in group],group[0][1]


def design(stage):
    return dict(source=sha(Path(__file__)),rules=sha(Path(value_unique.__file__)),
       timing=sha(Path(value_timing.__file__)),background=sha(SETUP),seed=SEED,seeds=list(SEEDS),
       inputs=[sha(mark(s))for s in (*phases(stage),stage)],min=MIN_RELEASES,lambda_l2=REG,
       reads='one statement at a time, no other statement score is an input')


def receipt(stage):
    return ROOT/stage/'complete.json'


def apply(stage):
    tick=monotonic()
    note=receipt(stage)
    spec=design(stage)
    if note.exists():
        assert read(note)['spec']==spec
        for t in TASKS:known(t,stage)
        return
    assert not (OUT/'frozen.json').exists()
    items,docs=aligned(stage)
    files={};cost=[]
    for tasks,rows in cycles(stage):
        paths={t:note.parent/(t+'.npz')for t in tasks}
        key=note.parent/('models_'+tasks[0]+'.json')
        if key.exists():
            record=read(key)
            assert record['spec']==spec
            for t,h in record['files'].items():assert sha(paths[t])==h
            files.update(record['files'])
            cost.append(record['logs'])
            continue
        assert max(r[2]for r in rows)<min(batch(t,stage)['times'].min()for t in tasks)
        ptr={t:list(dict.fromkeys(k for uid in batch(t,stage)['ids']for k in items[uid]['options'].values()))
              for t in tasks}
        requests=[docs[k]for t in tasks for k in ptr[t]]
        pred,log=estimate(rows,requests)
        cursor=0;hashes={}
        for t in tasks:
            n=len(ptr[t])
            package=dict(keys=np.array(ptr[t]),**{k:v[cursor:cursor+n]for k,v in pred.items()})
            assert len(package['keys'])==n
            if paths[t].exists():
                with np.load(paths[t],allow_pickle=False)as prior:
                    for name,v in package.items():np.testing.assert_array_equal(prior[name],v)
                hashes[t]=sha(paths[t])
            else:hashes[t]=save_npz(paths[t],**package)
            cursor+=n
        assert cursor==len(requests)
        files.update(hashes)
        cost.append(log)
        publish(key,dict(spec=spec,files=hashes,logs=log,utc=utc()))
        print(utc(),tasks,log['fit'],log['issued'],log['unique'],round(monotonic()-tick,1))
    publish(note,dict(spec=spec,files=files,history=cost,seconds=monotonic()-tick,utc=utc()))


@lru_cache(14)
def known(t,stage):
    rec=read(receipt(stage))
    path=receipt(stage).parent/(t+'.npz')
    assert rec['spec']==design(stage)and rec['files'][t]==sha(path)
    with np.load(path,allow_pickle=False)as data:
        return {k:dict(zip(data['keys'],data[k],strict=True))for k in data.files if k!='keys'}


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    apply(p.parse_args().stage)
