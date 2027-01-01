"""Surface reproducible, conditional leads without fixing a menu of search actions."""
from value_data import (OUT,CACHE,TASKS,SPEC,SETUP,SEED,SEEDS,DAY,Path,read,sha,digest,publish,
    np,training,save_npz,monotonic,utc,ArgumentParser,table,defaultdict,Counter,lru_cache)
from value_validity import prior,informative,STAMP,CLOSE,PHASES,state,origin,PRIMARY,PRIOR
from value_regional import period,before,PHASE1,PHASE2,EFFECTS,CHUNK
from value_speechbank import articles,signature,source,layout,BLOCK,SIGN
from itertools import chain,product
from hashlib import sha256
from fcntl import LOCK_EX,LOCK_NB,flock
import gzip,re,os,json
import value_speechbank,value_validity,value_regional
from value_concordance import HERE,DOCS,CATALOGUE,WORDS,MAX_WORDS,normalize,parse,corpus,reduce_group,windows
from value_validity import controls
from value_purchases import ENOUGH
from scipy.sparse import csr_matrix
import value_concordance

LEADS=HERE/'leads.json'
POS='above'
NEG='below'
SIGNS={POS:1,NEG:-1}
ACTOR='feedback'
SHAM='placebo'
OPEN='blind'
AUTO='statistic'
STYLES=(ACTOR,SHAM,OPEN)
PERIOD=DAY
TOTAL=36
TOPICS=3
CLOSEST=1.e-9
MASK=frozenset(BLOCK)-{'not','never','none','no','without'}
HALF=2
L2=8.


def alphabet(sentence):
    for line in sentence.split(' | '):
        seq=line.split()
        for a,w in enumerate(seq):
            if len(w)<2 or w in MASK or not w.isalpha():continue
            prev=w
            for b in range(a,min(a+3,len(seq))):
                if b>a:
                    if not seq[b].isalpha():break
                    prev+=' '+seq[b]
                if len(seq[b])>2 and seq[b]not in MASK:yield prev


def dates(t,z):
    d=windows(t)
    return tuple(d[i]for i in z['ix'])


def incidence(seq,clock):
    docs=sorted(set(chain.from_iterable(seq)))
    pos={j:i for i,j in enumerate(docs)}
    stamp=source()['time']
    indices=[];values=[];ptr=[0]
    for ids,cut in zip(seq,clock,strict=True):
        times=stamp[list(ids)]
        assert (times<cut).all()
        if len(ids):
            u=np.exp((times-cut)/PERIOD)
            indices.extend(pos[j]for j in ids)
            values.extend(u/u.sum())
        ptr.append(len(indices))
    return docs,csr_matrix((values,indices,ptr),shape=(len(seq),len(docs)))


def matrix(docs):
    text=corpus();df=Counter()
    for j in docs:df.update(set(alphabet(text[j][1])))
    names=sorted(x for x,n in df.items()if n>=ENOUGH)
    index={n:i for i,n in enumerate(names)}
    ptr=[0];cols=[]
    for j in docs:
        cols.extend(sorted(index[w]for w in set(alphabet(text[j][1]))if w in index))
        ptr.append(len(cols))
    x=csr_matrix((np.ones(len(cols)),cols,ptr),shape=(len(docs),len(names)))
    return names,x


def association(x,u,p,y):
    # Residualize outcome against the very same historical prior, season and horizon.
    # Document incidence of a phrase is saturated before aggregating observations.
    r=np.eye(p.shape[1])[y]-p
    penalty=np.eye(u.shape[1])*L2;penalty[0,0]=CLOSEST
    residual=r-u@np.linalg.solve(u.T@u+penalty,u.T@r)
    avg=x.mean(axis=0)
    numer=x.T@residual
    b=(x-avg)**2
    scale=b.T@(p*(1.-p))+1.
    return numer/np.sqrt(scale)


def rank(terms,x,order):
    if not len(order):return []
    out=[];sets=[];keys=[]
    for j in order:
        if len(out)>=TOTAL:break
        atoms=set(terms[j].split())-MASK
        col=x[:,j]>0.
        if any((atoms==a)or (atoms & a and np.array_equal(col,b))for a,b in zip(sets,keys)):continue
        sets.append(atoms);keys.append(col);out.append(j)
    return out


def stable(cov,sign):
    # A lead must exhibit the same empirical direction on both successive halves.
    return np.minimum.reduce(cov*sign,axis=0)


def leads(t):
    v=prior(t);ix=before(t,PHASE1)
    assert v['end'][ix].max()<v['times'][period(t)[1][0]]
    seq=dates(t,v)
    docs,w=incidence([seq[i]for i in ix],v['times'][ix])
    terms,arr=matrix(docs)
    root=np.sqrt((w@arr).toarray())
    p=v['p'].mean(0)[ix];u=controls(v)[ix];y=training(t)[v['ix'][ix]]
    counts=(root>0).sum(0)
    stages=np.array_split(np.arange(len(ix)),HALF)
    eligible=(counts>=ENOUGH)&(counts<=len(ix)-ENOUGH)
    data={}
    for style in STYLES:
        truth=np.roll(y,len(y)//2)if style==SHAM else y
        vec=np.stack([association(root[k],u[k],p[k],truth[k])for k in stages])
        for c in range(p.shape[1]):
            for side,sign in SIGNS.items():
                a=stable(vec[:,:,c],sign)
                if style==OPEN:a=root.mean(0)
                qual=eligible&(a>0.)
                order=np.argsort(-a,kind='stable')
                idx=rank(terms,root,order[qual[order]])
                items=[dict(word=terms[j],appearances=int(counts[j]),score=float(a[j]))for j in idx]
                data.setdefault(style,{})[key(c,side)]=items
    return dict(terms=len(terms),eligible=int(eligible.sum()),n=len(ix),last=int(v['end'][ix].max()),
             documents=len(docs),leads=data)


def key(c,side):return str(c)+'_'+side


def spec():
    return dict(code=sha(Path(__file__)),documents=sha(CATALOGUE),control=sha(STAMP),ridge=L2,
        seed=SEED,seeds=list(SEEDS),count=ENOUGH,limit=TOTAL,days=PERIOD/DAY,
        dependencies=[sha(Path(m.__file__))for m in (value_validity,value_regional,value_concordance)])


def run():
    start=monotonic();cfg=spec()
    if LEADS.exists():assert read(LEADS)['spec']==cfg;return
    tasks={}
    for t in TASKS:
        if t not in informative():continue
        f=HERE/'early'/(t+'.json')
        if not f.exists():publish(f,dict(spec=cfg,entries=leads(t)))
        b=read(f);assert b['spec']==cfg
        tasks[t]=sha(f)
        v=b['entries'];print(utc(),t,v['n'],v['documents'],v['eligible'],round(monotonic()-start,2),flush=True)
    publish(LEADS,dict(spec=cfg,tasks=tasks,seconds=monotonic()-start,utc=utc()))


@lru_cache(7)
def panel(t):
    record=read(LEADS);f=HERE/'early'/(t+'.json')
    assert record['spec']==spec()and record['tasks'][t]==sha(f)
    return read(f)['entries']['leads']


if __name__=='__main__':
    ArgumentParser().parse_args();run()
