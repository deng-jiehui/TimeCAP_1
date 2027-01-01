"""An empty interval between identical decision clocks cannot contain a new document."""
from value_publishnow import (HOME,EARLY,TRAIN,CLOSE,STARTS,SEED,SEEDS,TASKS,SETUP,DAY,
    monotonic,utc,Path,sha,digest,np,data,labels,publish,save_npz,table,ArgumentParser,lru_cache,
    signature,clean,read,lookup,normalize,heading,informative,META,vi,storage,calendar,state,
    text,Counter,defaultdict,DIM,PLANNED,TODAY,SCHEDULED,CAUSES,card,grouped,identifier,
    schedules,plan,marker,receipt,params as initial)
from contextlib import contextmanager
from unittest.mock import patch
import value_publishnow as base


def interval(then,now,timestamps):
    assert 0<then<=now
    return (timestamps>=then)&(timestamps<now)


def current(t,s):
    if t not in informative():return
    z=state(t,s);d=base.load(s);prior=data(t);ptr,ix=calendar(t,s);entries=schedules()
    for i,q in enumerate(z['ix']):
        now=int(z['times'][i])
        assert int(prior['times'][q])==now and q>0
        before=int(prior['times'][q-1]);loc=ix[ptr[i]:ptr[i+1]]
        for owner,x in grouped(d['owner'],loc[interval(before,now,d['time'][loc])]):
            j=x[0];a=int(d['time'][j])
            assert before<=a<now and (d['time'][x]==a).all()
            yield i,owner,a,str(d['groups'][j]),str(d['publisher'][j]),x,''
        w,events=plan(entries,now,int(z['start'][i]),int(z['end'][i]))
        if events:
            r=entries[w]
            assert int(r['release'])<now
            yield i,identifier()+w,int(r['release']),PLANNED,r['issuer'],np.empty(0,int),card(r,events)


def spec(s):
    cfg=initial(s)
    if s in (EARLY,TRAIN):return cfg
    return cfg|dict(equal_times='empty publication interval',clock=sha(Path(__file__)))


@contextmanager
def version(s):
    if s in (EARLY,TRAIN):
        yield
    else:
        with patch.multiple(base,params=spec,available=current):yield


def catalog(s):
    with version(s):return base.catalog(s)


def volume(t,s):
    with version(s):return base.volume(t,s)


def run(s,action,physical=None):
    with version(s):
        if action=='list':base.create(s)
        elif action=='embed':base.embed(s,physical)
        elif action=='pack':base.compile_(s)
        else:raise KeyError(action)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=STARTS);p.add_argument('step',choices=('list','embed','pack'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args();run(a.stage,a.step,a.physical)
