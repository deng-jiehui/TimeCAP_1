"""Is the chosen quantity any better than repeating the writer's own most common earlier request?"""
from value_cluepast import (np,Path,SEED,SEEDS,TASKS,sha,read,publish,table,digest,utc,ArgumentParser,
     monotonic,Counter,lru_cache,prior,eligible,TURN,FOLDER,STORE,GUIDED,COLD,DIRECT,DEFAULT,ACTIONS,
     pay,write_file,history,mark,observe,mapped)
import value_cluepast

REPLAY='last'
REPEAT='modal'
AUTO='basic'
INITIAL='draft'
ORDERS=(REPEAT,REPLAY,AUTO,INITIAL)
FILE=FOLDER/'repeat'/'done.json'


def repeat(clock,available):
    """Same purchase slots, only use earlier queries. Simultaneous clocks do not inform one another."""
    assert len(clock)==len(available) and np.all(np.diff(clock)>=0)
    past=Counter();last=-1
    out=np.full((len(clock),2),-1,int)
    for t in np.unique(clock):
        j=np.flatnonzero((clock==t)&(available>=0))
        if not len(j):continue
        if past:
            out[j,0]=past.most_common(1)[0][0]
            out[j,1]=last
        else:out[j]=available[j,None]
        past.update(available[j].tolist())
        last=available[j[-1]]
    return out


def slots(tape):
    q=tape['field'][:,ACTIONS.index(DIRECT)]
    v=repeat(tape['times'],q)
    ref=tape['field'][:,ACTIONS.index(DEFAULT[0])]
    first=tape['field'][:,ACTIONS.index(COLD)]
    alt=np.where(first>=0,first,ref)
    choices=np.c_[v,np.where(q>=0,ref,-1),np.where(q>=0,alt,-1)]
    assert np.all((choices>=0)==(q[:,None]>=0))
    return choices


def compare(t):
    rec=history(t,GUIDED)
    z=prior(t,TURN);np.testing.assert_equal(rec['ids'],z['ids'])
    q=slots(rec)
    contents=observe(z,mapped(t,TURN),q)
    raw=pay(z,contents['shift'])
    leader=ACTIONS.index(DIRECT)
    same=q==rec['field'][:,leader,None]
    for key in ('stamp','hit','shift'):
        wanted=np.repeat(rec[key][:,leader,None],len(ORDERS),axis=1)
        np.testing.assert_equal(contents[key][same],wanted[same])
    results=[]
    for j,key in enumerate(ORDERS):
        valid=q[:,j]>=0
        gain=rec['brier'][:,leader]-raw['brier'][:,j]
        delta=rec['net'][:,leader]-raw['net'][:,j]
        np.testing.assert_allclose(gain[same[:,j]],0.,rtol=0.,atol=1.e-11)
        assert not delta[same[:,j]].any()
        results.append(dict(task=t,arm=key,n=len(q),ordered=int(valid.sum()),
           repeated=int((same[:,j]&valid).sum()),received=int(contents['hit'][:,j].sum()),
           gain=float(raw['brier'][:,j].sum()),net=float(raw['net'][:,j].sum()),
           extra_gain=float(gain.sum()),extra_net=float(delta.sum())))
    return dict(ids=z['ids'],other=q,stamp=contents['stamp'],gain=raw['brier'],net=raw['net']),results


def run():
    tic=monotonic()
    cfg=dict(program=sha(Path(__file__)),policy=sha(Path(value_cluepast.__file__)),orders=list(ORDERS),
         source=sha(mark(GUIDED)),seed=SEED,seeds=list(SEEDS),trial=TURN)
    if not FILE.exists():
        files={};total=[]
        for t in TASKS:
            p=STORE/'repeat'/(t+'.npz');f=FILE.parent/(t+'.json')
            if not f.exists():
                x,rec=compare(t)
                write_file(p,x)
                publish(f,dict(cfg=cfg,rows=rec,data=sha(p)))
            d=read(f);assert d['cfg']==cfg and d['data']==sha(p)
            total.extend(d['rows']);files[t]=sha(f)
            print(utc(),t,round(monotonic()-tic,2),flush=True)
        publish(FILE,dict(cfg=cfg,table=table(FILE.with_suffix('.csv'),total),
                   files=files,utc=utc(),seconds=monotonic()-tic))
    assert read(FILE)['cfg']==cfg and read(FILE)['table']==sha(FILE.with_suffix('.csv'))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('period',choices=[TURN])
    parser.parse_args()
    run()
