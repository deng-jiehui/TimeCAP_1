"""Normalize by arm name. Read verified partial receipts in place and only supply missing tasks."""
from value_substitute import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
       ArgumentParser,CLOSE,mark,freeze,pick,review_calibration,evaluate,suite,setting,reuse,value_trials)
import value_substitute,value_warrantseq

TRIAL='reconciled'


def canonical(arms,scores):
    assert len(set(arms))==len(arms)==len(scores)and set(arms)==set(scores)
    return {k:scores[k]for k in sorted(arms)}


def stored(exp,t,s,source):
    f=mark(exp.TRIAL,s).parent/(t+'.json')
    if not f.exists():return None
    meta=read(f);p=f.with_suffix('.npz')
    assert meta['spec']['source']==source and meta['spec']['stage']==s
    assert meta['spec']['experiment']==exp.TRIAL and meta['digest']==sha(p)
    assert meta['spec']['recorder']==sha(Path(value_trials.__file__))
    batch=value_trials.batch(t,s)
    with np.load(p,allow_pickle=False)as z:d=dict(z)
    assert d['arms'].tolist()==meta['arms']
    for k in value_trials.SIDES:np.testing.assert_equal(batch[k],d[k])
    trace=exp.RUN/s/(t+'.json')
    assert read(trace)['cfg']==source and read(trace)['file']==sha(trace.with_suffix('.npz'))
    return canonical(meta['arms'],{k:pick(d,k)for k in meta['arms']})


def run(exp,name,s):
    if s=='details':evaluate(name,'secondary',exp.further());return
    tic=monotonic();reuse.reserve_all(exp,s);cfg=setting(exp,s)
    src=cfg|dict(standardize=sha(Path(__file__)),arm_order='alphabetical',saved_as=name)
    def aligned(t,stage):
        values=stored(exp,t,stage,cfg)if name!=exp.TRIAL else None
        if values is not None:
            print(utc(),t,'verified existing predictions',len(values),flush=True)
            return values
        v=suite(exp,t,stage)
        print(utc(),t,'completed missing predictions',len(v),flush=True)
        return canonical(list(v),v)
    freeze(name,s,src,aligned,False)
    f=exp.RUN/s/'complete.json';rows=[];files={}
    for t in TASKS:
        path=f.parent/(t+'.json');m=read(path)
        assert m['cfg']==cfg and m['file']==sha(path.with_suffix('.npz'))
        files[t]=sha(path);rows+=m['rows']
    if not f.exists():
        publish(f,dict(cfg=src,files=files,trial=sha(mark(name,s)),table=table(f.with_suffix('.csv'),rows),
                 seconds=monotonic()-tic,utc=utc()))
    v=read(f)
    assert v['cfg']==src and files==v['files']and sha(mark(name,s))==v['trial']
    assert sha(f.with_suffix('.csv'))==v['table']
    if s==CLOSE:review_calibration(name)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review','details'))
    run(value_warrantseq,TRIAL,p.parse_args().stage)
