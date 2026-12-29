"""Convert disagreement between fixed inputs into a search need. No data source shortlist."""
from stream_config import *
from stream_base import load,support
from density import Density
from cohort import CONFIG
from opening import context,stamp

QUERY=OUT/"query"
STATE=QUERY/"states"


def folds(t):
    m,a,b=parts(t)
    j=3*m//5
    return (("practice",j-1,np.arange(j,m)),("cal",m,rows(t,"cal")),("review",a.stop,rows(t,"review")))


def indices(t,split):
    return np.concatenate([ix for tag,_,ix in folds(t) if (tag=="review")==(split=="review")])


def summary(t,probs):
    return ", ".join(f"{name} {v:.0%}" for name,v in zip(SPEC[t]["classes"],probs,strict=True))


def prompt(t,z,i,probs):
    independent="\n".join(f"- with {name}: {summary(t,p)}" for name,p in zip(z["fields"],probs[1:],strict=True))
    s=context(t,z,i)
    return (s+f'\nPrediction window ends {stamp(z["end"][i])}.'
          f'\nAblating routine inputs, history alone gives {summary(t,probs[0])}.'
          f'\nRestoring one at a time gives:\n{independent}\n'
          "You can search a historical archive containing time-stamped observations, changes, notices, "
          "official forecast revisions, scheduled events and public news. Which one missing development "
          "could materially change this forecast? Consider which routine input moved it and which "
          "uncertainty is unresolved. Write a targeted query in the words a source would use. Name the location "
          "or entity and a specific change or driver. No invented incident, hindsight, question mark, "
          "date or explanation. Output only one English search string, ideally 6 to 14 words.")


def init():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    previous()
    for t in TASKS:
        f=STATE/(t+".json")
        if f.exists():
            assert read(f)["code"]==sha(Path(__file__))
            continue
        now=monotonic()
        d,*_=support(t)
        z=load(t)
        by_origin={}
        for period,m,ix in folds(t):
            assert z["end"][m-1]<z["times"][ix[0]]
            settings=[Density(d,m,s,CONFIG) for s in SEEDS]
            cols=[np.stack([model.posterior(ix,mask) for model in settings]) for mask in ((),(0,),(1,))]
            for i,p in zip(ix,np.array(cols).mean(1).transpose(1,0,2),strict=True):
                assert np.all(p>0) and np.isfinite(z["p"][:,i]).all()
                msg=prompt(t,z,i,p)
                by_origin[str(i)]=dict(id=str(z["ids"][i]),phase=period,prior=p.tolist(),prompt=msg)
        publish(f,dict(code=sha(Path(__file__)),base=sha(SCREEN),seconds=monotonic()-now,
                       utc=utc(),states=by_origin))
        print(utc(),t,len(by_origin),flush=True)


def ask(t,split):
    if split=="review":assert LOCK.is_file() and not SCORE.exists()
    state=read(STATE/(t+".json"))
    assert state["base"]==sha(SCREEN) and state["code"]==sha(Path(__file__))
    result=[]
    for i in indices(t,split):
        v=state["states"][str(i)]
        result.append(dict(id=v["id"],i=int(i),prompt=v["prompt"]))
    return result


if __name__=="__main__":init()
