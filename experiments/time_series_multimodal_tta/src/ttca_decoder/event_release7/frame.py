"""Forecast just the new time interval. Mask all other non-training rows."""
from windows_release import *
from stream_base import prob,qualified
from check_base import vote
BASE_DIR=RUN/"context"
SCREEN_RELEASE=BASE_DIR/"complete.json"
PRETEST=OUT/"calibration/matched/baseline.csv"
PHASES=("practice","cal","later")


@lru_cache(maxsize=16)
def locations(t,phase):
    if phase=="practice":return np.flatnonzero(load(t)["practice"])
    if phase=="cal":return rows(t,"cal")
    if phase=="later":return late(t)
    raise ValueError(phase)


def build(t):
    report=BASE_DIR/(t+".json")
    if report.exists():return sha(report)
    started=monotonic()
    d,ids,dates,end=inputs(t)
    m=len(d.y)
    n=len(ids)
    ix=late(t)
    assert np.all(d.cutoff[ix]<end[ix])
    old=load(t)
    assert np.array_equal(d.cutoff[ix],clock(t)["times"])
    assert list(d.names)==list(old["fields"])
    assert len(set(str(x) for x in ids))==len(ids)
    np.testing.assert_array_equal(old["ids"][:m],ids[:m])
    p,v,o,s=prob(d,m,ix)
    full=np.full((len(SEEDS),n,d.k),np.nan)
    label=np.full(full.shape[:2],-1,dtype=int)
    full[:,:m],full[:,ix]=old["p"][:,:m],p
    label[:,:m],label[:,ix]=old["pred"][:,:m],v
    dates=dates.astype("str")
    summary=np.array(d.texts)
    usable=np.r_[np.arange(m),ix]
    visible=np.zeros(n,bool)
    visible[usable]=True
    ts=np.where(visible,d.cutoff,0)
    ends=np.where(visible,end,0)
    summary[~visible]=""
    assert (full[:,ix]>0).all() and np.isnan(full[:,~visible]).all()
    for label_set in ("practice","cal"):
        for j in locations(t,label_set):
            assert ts[j]==old["times"][j] and summary[j]==old["summary"][j]
    sig=save_npz(report.with_suffix(".npz"),ids=ids,dates=dates,summary=summary,times=ts,
         end=ends,p=full,pred=label,fields=old["fields"],valid=visible,seeds=SEEDS)
    publish(report,dict(data=sig,prefix=m,n=len(ix),since=str(dates[ix[0]]),until=str(dates[ix[-1]]),
                  code=sha(Path(__file__)),base=sha(SCREEN),utc=utc(),seconds=monotonic()-started))
    print(utc(),t,len(ix),"targets",m,"past labels only",flush=True)
    return sha(report)


@lru_cache(maxsize=7)
def state(t):
    f=BASE_DIR/(t+".json")
    meta=read(f)
    assert meta["data"]==sha(f.with_suffix(".npz")) and meta["code"]==sha(Path(__file__))
    with np.load(f.with_suffix(".npz"),allow_pickle=False) as z:
        return dict(z)


def controls():
    import csv
    source=read(PRETEST.parent/"complete.json")
    assert source["files"][PRETEST.name]==sha(PRETEST)
    baseline=list(csv.DictReader(PRETEST.open()))
    for r in baseline:
        assert int(r["permutations"])==10000
        if r["task"] in qualified():assert float(r["permutation_p"])<.05
        print(r["task"],r["kappa"],r["balanced_accuracy"],r["permutation_p"],flush=True)
    return sha(PRETEST)


def main():
    if SCREEN_RELEASE.exists():return
    assert not FROZEN.exists()
    started=monotonic()
    test=controls()
    files={t:build(t) for t in TASKS}
    publish(SCREEN_RELEASE,dict(seeds=SEEDS,seed=SEED,files=files,dates=sha(DATES),previous=previous(),
             calibration_roles=qualified(),baseline=test,source=sha(LOCK),n=LATER,
             utc=utc(),seconds=monotonic()-started,scored=False))


if __name__=="__main__":main()
