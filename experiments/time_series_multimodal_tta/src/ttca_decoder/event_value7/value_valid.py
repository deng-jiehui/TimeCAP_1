"""Resume the signed reader. Explicitly zero unusable total weights before normalizing a pooled signal."""
import value_response as history
from value_response import (np,Path,read,sha,publish,topics_at,stamp,load,EPS,choices,expanded,TASKS,
              STAGES,ArgumentParser,monotonic,utc,AREA)
from unittest.mock import patch


def protect(rows,style):
    selected=choices(rows,style)
    # If even the sum of maximum weights cannot pass the old guard, every body is a no-op.
    # Preserve measurement and topic availability. The original threshold and formula remain binding.
    if sum(r['support']**2 for r in selected)<=EPS:
        return [dict(r,slope=0.)for r in selected]
    return selected


def note(s):return AREA/s/'verified_readings.json'


def config(s):return dict(input=sha(stamp(s)),reader=sha(Path(history.__file__)),guard=sha(Path(__file__)))


def verify(s):
    tic=monotonic()
    f=note(s);meta=config(s)
    if f.exists():
        assert read(f)['spec']==meta
        return
    counts={}
    for t in TASKS:
        z,a,labels,items=load(t,s)
        counts[t]={}
        for v in history.VIEWS:
            blocked=~items[v+'_ok']
            np.testing.assert_array_equal(items[v][blocked],0.)
            counts[t][v]=int(blocked.sum())
        for source in (False,True):
            x,y=topics_at(t,s,source)
            for rules in [a['rules']for a in x.values()]+[[b]for b in y.values()]:
                for style in history.VIEWS:
                    row=choices(rules,style)
                    guarded=protect(rules,style)
                    if guarded!=row:
                        assert sum(r['support']**2 for r in row)<=EPS
                        assert not any(r['slope']for r in guarded)
    publish(f,dict(spec=meta,blocked=counts,utc=utc(),seconds=monotonic()-tic))
    print(s,'verified all unsupported signals are zero')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    args=p.parse_args()
    db=None
    for s in args.stages:
        if not stamp(s).exists():
            if db is None:db=expanded()
            with patch.object(history,'choices',protect):
                history.assess(s,db)
        verify(s)
