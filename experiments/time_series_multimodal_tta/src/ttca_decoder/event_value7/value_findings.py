"""Evolve a falsifiable question and a bounded conditional forecast from two disjoint periods of feedback."""
from value_predicates import (SEED,SEEDS,OUT,CACHE,TASKS,DAY,ROOT,Path,sha,digest,read,publish,np,Counter,
        defaultdict,lru_cache,monotonic,utc,table,ArgumentParser,available,STAGES,LEXICAL,NUMERIC,PLANNED,
        VIEWS,limit,receipt,store,MINIMUM)
from value_data import training,SPEC
from value_contracts import phases,DEPLOY
from value_transfer import adjust
from scipy.special import expit,logsumexp
from scipy.sparse import csr_matrix
import value_predicates,value_transfer

BASE=ROOT/'effects'
TILTS=np.array([-4.,-2.,-1.,-.5,.5,1.,2.,4.])
MODES=('screened','pooled','earliest','latest','shuffle','uncorrected','twice')
EPS=1.e-10


def assignments(k):
    if k==2:return np.array([[0.,v]for v in TILTS])
    return np.concatenate([np.eye(k)[i]*TILTS[:,None] for i in range(k)])


def increments(p,y,fix=True,context=None):
    """Proper log score gain conditional on a hit. A missed request gets exactly zero gain."""
    assert p.ndim==2 and len(p)==len(y)
    n,k=p.shape
    alternatives=assignments(k)
    truth=np.eye(k)[y]
    if fix:
        x=context
        # Remove correctable background bias from the reward for the event, including known seasonality.
        # No measured event value is used in this projection. Corrected gains are not Bayes factors.
        beta=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@(truth-p))
        truth=truth-x@beta
    loggain=truth@alternatives.T-np.log(p@np.exp(alternatives).T)
    assert np.isfinite(loggain).all()
    return loggain


def history(t,s):
    horizon=limit(t,s)
    segments=[];labels=None
    for stage in ('early',*phases(s)):
        z,defs,flag,sel=available(t,stage)
        if labels is None:labels=defs
        assert defs==labels
        next_stage={'early':'fit','fit':'cal','cal':'review'}[stage]
        ii=sel[z['end'][sel]<min(horizon,limit(t,next_stage))]
        assert len(ii)>0
        p=z['p'][:,ii].mean(0)
        block=flag[ii]
        y=training(t)[z['ix'][ii]]
        control=adjust(z)[ii]
        previous=segments[-1]if segments else None
        if previous is not None:
            assert previous['end']<min(z['times'][ii])
        mat=csr_matrix(block.T,dtype=float)
        bogus=np.random.default_rng(SEED).permutation(y)
        g=mat@increments(p,y,True,control)
        random_=mat@increments(p,bogus,True,control)
        raw=mat@increments(p,y,False)
        segments.append(dict(k=p.shape[1],start=int(min(z['times'][ii])),end=int(max(z['end'][ii])),
            part=stage,m=len(ii),ids=digest(z['ids'][ii].tolist()),n=block.sum(0),gain=g,random=random_,raw=raw))
    assert segments[-1]['end']<horizon
    return labels,segments


def penalty(defs):
    # Equal total prior mass per type of question. All searched phrases count, including correlated duplicates.
    counts=Counter(r[0]for r in defs)
    return np.log([len(counts)*counts[r[0]]for r in defs])


def split_score(early,late):
    # Require support from the same directional intervention in both periods before giving it any weight.
    return np.where((early>0.)&(late>0.),early+late,-np.inf)


def learn(defs,rows,mode):
    assert mode in MODES and len(rows)>=2
    k=rows[0]['k']
    shifts=assignments(k)
    parts=[h[{'shuffle':'random','uncorrected':'raw'}.get(mode,'gain')]for h in rows]
    count=sum(r['n'] for r in rows)
    n=sum(r['m']for r in rows)
    joint=sum(parts)
    a,b=parts[0],sum(parts[1:])
    score=split_score(a,b)
    prior=penalty(defs)
    if mode=='earliest':score=a
    elif mode=='latest':score=b
    elif mode=='pooled':score=joint
    elif mode=='twice':score=np.where(np.isfinite(score),2.*np.minimum(a,b),-np.inf)
    score=score-np.log(len(shifts))
    normal=logsumexp(score,axis=-1)
    incl=expit(normal-prior)
    div=np.where(np.isfinite(normal),normal,0.)
    weights=np.exp(score-div[:,None])
    delta=weights@shifts
    assert np.isfinite(delta).all()and np.all(np.abs(delta)<=np.max(abs(TILTS))+EPS)
    same=np.isfinite(normal)
    shift=delta*incl[:,None]
    assert not np.any(shift[~same])
    # A query is priced using past opportunities only. A refusal and a miss preserve the prior exactly.
    freq=count/n
    return dict(shift=shift,raw=delta,strength=incl,amount=count,prob=freq,odds=normal-prior)


def canonical(rule):
    v,g,source,f,op,x=rule
    if v==PLANNED:return source+' schedule for '+f
    if v==LEXICAL:return g+' mentions "'+f+'"'
    return source+' '+g+' '+f+' '+op+' '+format(x,'.6g')


def report(t,s,mode,defs,records,data):
    score=data['odds']
    lines=[]
    for group in VIEWS:
        ix=[i for i,r in enumerate(defs)if r[0]==group]
        for j in sorted(ix,key=lambda j:-score[j])[:10]:
            p=data['shift'][j];fav=int(np.argmax(p))
            lines.append(dict(task=t,stage=s,mode=mode,kind=group,action=j,claim=canonical(defs[j]),
                     first=int(records[0]['n'][j]),later=int(sum(d['n'][j]for d in records[1:])),
                     inclusion=float(data['strength'][j]),contrast=float(np.ptp(p)),label=SPEC[t]['classes'][fav]))
    return lines


def fpath(t,s):return BASE/s/(t+'.json')


def config(t,s):
    return dict(t=t,s=s,early_only=[sha(receipt(t,k))for k in ('early',*phases(s))],seed=SEED,
         tilts=TILTS.tolist(),versions=list(MODES),program=sha(Path(__file__)),states=sha(Path(value_transfer.__file__)))


def run(t,s):
    note=fpath(t,s);file=note.with_suffix('.npz')
    tic=monotonic()
    cfg=config(t,s)
    if not note.exists():
        assert not (OUT/'frozen.json').exists()
        defs,rows=history(t,s)
        info=[{k:r[k]for k in ('part','start','end','m','ids')}for r in rows]
        log=[];packed={}
        for mode in MODES:
            values=learn(defs,rows,mode)
            log+=report(t,s,mode,defs,rows,values)
            packed.update({mode+'_'+k:v for k,v in values.items()})
        publish(note,dict(cfg=cfg,digest=store(file,packed),subjects=digest(defs),support=info,
                    log=table(file.with_suffix('.csv'),log),utc=utc(),seconds=monotonic()-tic))
    r=read(note)
    assert r['cfg']==cfg and r['digest']==sha(file)
    print(utc(),t,s,'settled',sum(v['m']for v in r['support']),round(monotonic()-tic,2))


@lru_cache(14)
def rules(t,s):
    note=fpath(t,s);file=note.with_suffix('.npz')
    r=read(note)
    assert r['cfg']==config(t,s)and sha(file)==r['digest']
    with np.load(file,allow_pickle=False)as q:return dict(q)


def decode(t,s,version='screened'):
    return {k[len(version)+1:]:v for k,v in rules(t,s).items()if k.startswith(version+'_')}


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    a=p.parse_args()
    for t in TASKS:run(t,a.stage)
