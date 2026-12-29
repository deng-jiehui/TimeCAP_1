"""Estimate the value of a read using earlier resolved information only. Shared across all domains."""
from stream_config import *
from stream_base import load,labels,vote
from replay import LOSS_CAP
from reader import AXES,cache,apply,width
from act import target
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize
from collections import Counter,defaultdict
from functools import lru_cache
from cohort import CONFIG
from scores import table

GATE=OUT/"judgment"
RULES=("conditional","semantic","agree","checked","learned","guard","literal","anchor")
LETTERS=("lower","neutral","higher")


@lru_cache(maxsize=None)
def decisions(t,split,action="inspect"):
    f=target(action,split,t)
    meta=read(f)
    assert meta["config"]["base"]==sha(SCREEN) and meta["config"]["code"]==sha(HERE/("action_"+action+".py"))
    out={}
    for r in meta["rows"]:
        assert r["status"]=="scores" and r["mode"]==3 and not r["hide"]
        key=(r["i"],r["uid"])
        assert key not in out
        value=np.array(r["raw"],float)
        assert value.shape==(3,) and np.isclose(value.sum(),1) and np.isfinite(value).all()
        out[key]=value
    return out


def direction(logit):
    k=logit.shape[-1]
    return logit@np.linspace(-1,1,k)


def features(lr,judgment):
    # Every column represents a log odds change. No intercept, anonymous task feature or label shortcut.
    assert lr.shape[:2]==(len(AXES),len(SEEDS))
    k=lr.shape[-1]
    center=lr-lr.mean(axis=-1,keepdims=True)
    normalized=center/np.maximum(1.,width(center)/LOSS_CAP)
    raw,conditional,levels,dif,head,direct,language=normalized
    semantic=np.broadcast_to((judgment[2]-judgment[0])*np.linspace(-1.,1.,k),conditional.shape)
    agreement=(direction(conditional)*direction(semantic)>0).astype(float)[:,None]
    decisive=float(judgment.argmax()!=1)
    compatible=conditional*agreement
    return np.stack([conditional,raw,levels,dif,language,semantic,compatible,compatible*decisive,
                     conditional*(1.-judgment[1]),language*(1.-judgment[1])],axis=-1)


def fit_one(x,p,y,w):
    # Penalized conditional likelihood with the original probabilities as a fixed offset.
    # Deterministic convex optimization, one fit for each paired training seed.
    scale=np.sqrt((w[:,None,None]*x*x).sum((0,1))/(w.sum()*x.shape[1])).clip(.05)
    z=x/scale
    lam=CONFIG.precision
    target=np.eye(p.shape[-1])[y]
    def objective(theta):
        scores=np.log(p)+z@theta
        nll=w@(logsumexp(scores,axis=1)-(scores*target).sum(1))
        residual=softmax(scores,axis=-1)-target
        grad=np.einsum("n,nc,ncf->f",w,residual,z)
        return nll+.5*lam*(theta@theta),grad+lam*theta
    result=minimize(objective,np.zeros(z.shape[-1]),jac=True,method="L-BFGS-B")
    assert result.success,result.message
    return result.x/scale


def train(t):
    z=load(t)
    y=labels(t,"fit")
    actions=decisions(t,"dev")
    jobs=sorted(x for x in actions if z["practice"][x[0]])
    effects=cache(t,"practice",jobs)
    idx=np.array([k[0] for k in jobs],int)
    assert z["end"][idx].max()<z["times"][rows(t,"cal")[0]]
    weights=1./np.bincount(idx)[idx]
    x=np.stack([features(effects[k],actions[k]) for k in jobs])
    p=z["p"][:,idx]
    return np.stack([fit_one(x[:,s],p[s],y[idx],weights) for s in range(len(SEEDS))])


@lru_cache(maxsize=7)
def fitted(t):
    note=GATE/(t+".json")
    source=target("inspect","dev",t)
    if not note.exists():
        start=monotonic()
        value=train(t)
        publish(note,dict(input=sha(source),code=sha(Path(__file__)),train_seeds=SEEDS,
               training="early practice only",penalty=CONFIG.precision,coefs=value.tolist(),
               utc=utc(),seconds=monotonic()-start))
    d=read(note)
    assert d["input"]==sha(source) and d["code"]==sha(Path(__file__))
    return np.array(d["coefs"])


def shift(lr,judge,weights,rule):
    f=features(lr,judge)
    if rule=="conditional":return f[...,0]
    if rule=="semantic":return f[...,5]
    if rule=="agree":return f[...,6]
    if rule=="checked":return f[...,7]
    if rule=="literal":return f[...,8]
    if rule=="anchor":return f[...,4]
    learned=np.einsum("scf,sf->sc",f,weights)
    if rule=="learned":return learned
    if rule=="guard":
        agree=direction(learned)*direction(f[...,5])>0
        return learned*(agree&(judge.argmax()!=1))[:,None]
    raise KeyError(rule)


def estimate(t,base,plans,score,judge,model):
    weights=fitted(t)
    v=np.zeros((len(plans),len(SEEDS),base.shape[-1]))
    for j,(i,uids) in enumerate(plans):
        for uid in uids:v[j]+=shift(score[i,uid],judge[i,uid],weights,model)
    return v.transpose(1,0,2)


def audit(t):
    z=load(t)
    y=labels(t,"fit")
    values=decisions(t,"dev")
    records=[]
    k=z["p"].shape[-1]
    for (i,uid),v in values.items():
        if not z["practice"][i]:continue
        p=z["p"][:,i].mean(0)
        error=int(np.sign(y[i]-p@np.arange(k)))
        dr=v.argmax()-1
        records.append(dict(task=t,id=str(z["ids"][i]),uid=uid,dir=LETTERS[dr+1],confidence=float(max(v)),
                          aligned=int(dr!=0 and dr==error),opposed=int(dr!=0 and dr!=error)))
    return records


if __name__=="__main__":
    from calibrate import aggregate,line,CAL
    from strategy import Study
    from novel import fresh
    from counter_eval import counters
    from search import route
    assert not LOCK.exists()
    start=monotonic()
    if (GATE/"complete.json").exists():raise SystemExit()
    summary,records=[],[]
    def reference(t,i,split):
        return dict(auto_strict=route(t,i,split,subset="strict"),regular=())
    for t in TASKS:
        fitted(t)
        aud=audit(t)
        records+=aud
        print(utc(),t,len(aud),Counter(r["dir"] for r in aud),sum(r["aligned"] for r in aud),flush=True)
        if t not in qualified():continue
        st=Study(t,"dev",[fresh,reference])
        y=labels(t,"cal")
        for name in st.keys:
            plans=[(i,arms[name]) for i,arms in st.plan.items()]
            for rule in RULES:
                a=estimate(t,st.base,plans,st.scores,decisions(t,"dev"),rule)
                p=apply(st.base,a,1.,LOSS_CAP)
                for key,pred,old in (("balanced",st.classify(p),st.ref),("mode",p.argmax(-1),st.base.argmax(-1))):
                    summary.append(line(t,name,key+"_"+rule,y,p,pred,old))
    table(GATE/"training.csv",records)
    table(GATE/"cal.csv",summary)
    table(GATE/"mean.csv",aggregate(summary))
    publish(GATE/"complete.json",dict(code=sha(Path(__file__)),fits={t:sha(GATE/(t+".json")) for t in TASKS},
            utc=utc(),results=sha(GATE/"mean.csv"),seconds=monotonic()-start,review=False))
