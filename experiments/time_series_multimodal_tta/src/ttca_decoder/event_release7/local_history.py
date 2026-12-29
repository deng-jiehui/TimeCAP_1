"""History similarity from only the observations available before a query."""
from release_vec import *
from ask import STATE
from replay import memory
from density import Density
from cohort import CONFIG

PRIOR=RUN/"sensitivity"


def later_states(t):
    f=PRIOR/(t+".json")
    if not f.exists():
        start=monotonic()
        d,*_=inputs(t)
        models=[Density(d,len(d.y),s,CONFIG) for s in SEEDS]
        ix=late(t)
        p=np.stack([np.stack([v.posterior(ix,key) for v in models]).mean(0)
                    for key in ((),(0,),(1,))],axis=1)
        assert p.shape==(len(ix),3,d.k)
        publish(f,dict(code=sha(Path(__file__)),base=sha(SCREEN_RELEASE),states=p.tolist(),
                       utc=utc(),seconds=monotonic()-start))
    a=read(f)
    assert a["code"]==sha(Path(__file__)) and a["base"]==sha(SCREEN_RELEASE)
    return a["states"]


@lru_cache(maxsize=14)
def precursors(t,later):
    z=state(t)
    orig=read(STATE/(t+".json"))["states"]
    seen={i:orig[str(i)]["prior"] for s in ("practice","cal") for i in locations(t,s)}
    if later:seen.update(dict(zip(late(t),later_states(t),strict=True)))
    ids=sorted(seen.keys())
    h=np.stack([vec(formatted(auto(t,z,i))) for i in ids])
    u=np.stack([np.vstack([seen[i],z["p"][:,i].mean(0)]) for i in ids])
    dx=1.-h@h.T
    dp=np.sqrt(((u[:,None]-u[None,:])**2).mean((2,3)))
    return {i:j for j,i in enumerate(ids)},dx,dp


@lru_cache(maxsize=5000)
def neighbors_by_id(t,i):
    z=state(t)
    known=[r for r in memory(t) if r["end"]<int(z["times"][i])]
    if not known:return []
    idx,dx,dp=precursors(t,i in late(t))
    ref=np.asarray([idx[r["i"]] for r in known])
    def scale(a):
        v=np.median(a[np.ix_(ref,ref)])
        return v if v>1.e-6 else 1.
    d=dx[idx[i],ref]/scale(dx)+dp[idx[i],ref]/scale(dp)
    return sorted([(max(0.,float(g)),r) for g,r in zip(d,known,strict=True)],key=lambda v:(v[0],v[1]["i"]))


def neighbors(t,z,i):
    return neighbors_by_id(t,int(i))


if __name__=="__main__":
    activate()
    for t in TASKS:
        from replay import neighbors as earlier
        for i in locations(t,"cal"):
            assert [r["i"] for _,r in neighbors(t,state(t),i)]==[r["i"] for _,r in earlier(t,load(t),i)]
        print(utc(),t,len(later_states(t)),flush=True)
