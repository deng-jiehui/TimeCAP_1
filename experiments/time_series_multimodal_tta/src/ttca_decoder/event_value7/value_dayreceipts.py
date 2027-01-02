"""Separate changes in questions, returned text, probability vectors and decisions on all seven tasks."""
from value_daytest import (np,Path,read,publish,table,sha,digest,TASKS,SEED,SEEDS,TRIAL,PAST,ARMS,
   REFERENCE,mark,result,pick,CLOSE,FINAL,FULL,MUST,MEAN,EMPTY,PEER,MATCH_FORCE,IMPOSE,
   REPLAY,AUTOALL,REDACT,DESIGN,ALWAYS,INTEGRATE,REPLACE,FILLED,UNAIDED,RANDOM,
   eligible,monotonic,utc,ArgumentParser,FIXED,HIST,DUAL,BROAD,MATCH)
from itertools import combinations
import value_daytest

DETAIL=('untaken','failed','withheld','flat','no_signal','unpriced','rejected','modified')


def differences(x,y,trace,other,paired):
    a=trace['q']>=0;b=other['q']>=0
    if paired:
        np.testing.assert_equal(a,b)
        for k in ('cost','slots','seen','failed','hits'):
            np.testing.assert_equal(trace[k],other[k])
    shared=trace['seen']&other['seen']
    token=trace['token']==other['token']
    altered=(x['p']!=y['p']).any((0,2))
    flip=(x['pred']!=y['pred']).any(0)
    assert not flip[~altered].any()
    return dict(n=len(a),ordered=int(a.sum()),reference=int(b.sum()),either=int((a|b).sum()),
           both=int((a&b).sum()),matched_hits=int(shared.sum()),
           same_passage=int((shared&(trace['chosen']==other['chosen'])).sum()),
           same_prompt=int((shared&token).sum()),different_prompt=int((shared&~token).sum()),
           one_hit=int((trace['seen']!=other['seen']).sum()),different_p=int(altered.sum()),
           different_class=int(flip.sum()),diff_by_seed=','.join(str(int(i))for i in
                      (x['pred']!=y['pred']).sum(1)))


def single(z,old,x):
    q=old['q'];changed=(x['p']!=z['p']).any((0,2))
    flipped=(x['pred']!=z['pred']).any(0)
    assert np.all(np.stack([old[k]for k in DETAIL]).sum(0)==1)
    assert not changed[~old['modified']].any()
    np.testing.assert_equal(old['flip'],flipped)
    assert not flipped[~changed].any() and np.array_equal(q<0,old['untaken'])
    return {k:int(old[k].sum())for k in (*DETAIL,'specific','incidental','outside','seen','words','cost')}|dict(
            n=len(q),bought=int((q>=0).sum()),changed=int(changed.sum()),flipped=int(flipped.sum()),
            same_after_order=int(((q>=0)&~changed).sum()),same_without_order=int(((q<0)&~changed).sum()))


def compare(t,s,note):
    f=PAST/s/(t+'.json')
    assert note['files'][t]==sha(f)and read(f)['sha']==sha(f.with_suffix('.npz'))
    trial=result(TRIAL,t,s)
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as g:
        data=dict(g)
    np.testing.assert_equal(trial['ids'],data.pop('ids'))
    labels=data.pop('arms').tolist()
    assert labels==list(ARMS)and set(labels)|set(REFERENCE)==set(trial['arms'])
    traces={key:{k:v[j]for k,v in data.items()}for j,key in enumerate(labels)}
    arms={k:pick(trial,k)for k in labels}
    singles=[];pairs=[]
    for k,h in traces.items():
        count=single(pick(trial,MEAN),h,arms[k])
        if t not in eligible():assert not count['bought']
        singles.append(dict(task=t,arm=k,**count))
    matched=[(FULL,PEER),(MUST,MATCH_FORCE),(IMPOSE,REPLAY),(IMPOSE,AUTOALL),
        (FULL,REDACT),(FULL,ALWAYS),(INTEGRATE,REPLACE),*((v,k)for k,v in EMPTY.items()),
        *((FULL,v)for v in MATCH.values()),*((IMPOSE,v)for v in FILLED.values())]
    for a in DESIGN.values():matched.extend(combinations(a,2))
    unmatched=[(FULL,BROAD),(FULL,MUST),(FULL,UNAIDED),(FULL,RANDOM)]
    for x,y in matched+unmatched:
        report=differences(arms[x],arms[y],traces[x],traces[y],(x,y)in matched)
        pairs.append(dict(task=t,left=x,right=y,paid_equal=int((x,y)in matched),**report))
    return singles,pairs


def audit(s):
    path=PAST/s;tic=monotonic();f=path/'complete.json';n=read(f)
    assert n['trial']==sha(mark(TRIAL,s)) and n['table']==sha(f.with_suffix('.csv'))
    dst=path/'routing.json'
    base=dict(stratum=s,seed=SEED,seeds=list(SEEDS),traces=sha(f),parent=sha(Path(value_daytest.__file__)),
                    program=sha(Path(__file__)))
    if not dst.exists():
        counts=[];comparisons=[]
        for t in TASKS:
            a,b=compare(t,s,n);counts+=a;comparisons+=b
        assert sum(u['n']for u in counts if u['arm']==FULL)==(1067 if s==CLOSE else 1071)
        files={k:table(path/(k+'.csv'),a)for k,a in [('directions',counts),('differences',comparisons)]}
        publish(dst,dict(spec=base,files=files,utc=utc(),seconds=monotonic()-tic))
    d=read(dst);assert d['spec']==base
    for k,stamp in d['files'].items():assert sha(path/(k+'.csv'))==stamp
    print(s,d['files'])


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=(CLOSE,FINAL))
    audit(parser.parse_args().phase)
