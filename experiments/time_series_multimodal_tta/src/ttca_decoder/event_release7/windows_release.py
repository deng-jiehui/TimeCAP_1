"""Chronological stress period from the earlier calibration, with the intervening outcomes skipped."""
from release_config import *
from audit_fit import prefix
from unittest.mock import patch
from registry import library
import baseline

DATES=RUN/"windows.json"
SPLIT="older_calibration"
LATER=375
FROZEN=RUN/"configuration.json"
PANEL=RUN/"frozen/complete.json"
SUMMARY=RUN/"comparison/complete.json"


def late(t):return np.array(previous_parts(t)[1],int)


def bounds(t):
    m,a,_=parts(t)
    return m,a,previous_parts(t)[1]


def inputs(t):
    # Truncate labels at the end of the original inner calibration, before all 231 reviewed points.
    with patch.object(baseline,"parts",bounds):
        d,ids,dates,end=baseline.inputs(t)
    assert len(d.y)==parts(t)[1].stop and len(ids)==previous_parts(t)[1].stop
    assert len(d.y)<parts(t)[2].start<min(late(t))
    assert np.max(end[:len(d.y)])<min(d.cutoff[late(t)])
    return d,ids,dates,end


@lru_cache(maxsize=1)
def calendar():
    return read(DATES)["days"]


def clock(t):
    return {k:np.asarray(v) for k,v in calendar()[t].items()}


def main():
    if DATES.exists():
        assert read(DATES)["code"]==sha(Path(__file__))
        return
    begun=monotonic()
    _,clocks,days=library(False)
    periods={}
    for t in TASKS:
        ix=late(t)
        n=ix[-1]+1
        file=baseline.get_input(t)
        labels=prefix(file,"dates",n).ravel()
        ids=prefix(file,"ids",n).ravel()
        np.testing.assert_array_equal(days[t][:n],labels.astype("datetime64[D]").astype(int)*DAY)
        old=load(t)
        assert len(set(ids[ix])&set(old["ids"]))==0
        assert np.all(clocks[t][ix]>0)
        periods[t]=dict(times=clocks[t][ix].tolist(),end=clocks[t][ix+1].tolist(),
                dates=labels[ix].astype("str").tolist(),ids=ids[ix].tolist())
        print(utc(),t,len(ix),labels[ix[0]],labels[ix[-1]],flush=True)
    assert sum(len(late(t)) for t in TASKS)==LATER
    publish(DATES,dict(seed=SEED,code=sha(Path(__file__)),period=SPLIT,days=periods,source=sha(LOCK),
         utc=utc(),seconds=monotonic()-begun,n=LATER,labels=False,previous=previous(),
         description="A previously observed calibration period. No reuse of any earlier review outcomes."))


if __name__=="__main__":main()
