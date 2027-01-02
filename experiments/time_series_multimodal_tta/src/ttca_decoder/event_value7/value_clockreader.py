"""Use the receiving reader's identifier for both sources. Reuse only verified unaffected checkpoints."""
from value_matchingclock import (STUDY,CLOSE,COST,DIR,JOINT,EXCHANGE,PRIMARY,PRIOR,READERS,
       read_once,prediction,context,pick,result,spec,np,ArgumentParser,sha,read,Path,mark,labels,
       DRAWS,save_npz,comparisons,lock,freeze,review_calibration,evaluate,simulate,publish,utc,TASKS)
import value_matchingclock

NOTICE=DIR/'reader_correction.json'


def receiving(first,peer,mode):
    # one_am stores the agent's order in 'request', evaluated by the statistical reader.
    # The reader's identity is the same as in one_mm.
    assert mode in READERS
    np.testing.assert_array_equal(first['request']>=0,peer['request']>=0)
    return (first if mode=='agent'else peer)['request'][0]


def compose(t,s):
    assert s==CLOSE
    q=result(JOINT,t,s);r=result(EXCHANGE,t,s)
    np.testing.assert_array_equal(q['ids'],r['ids'])
    records=read_once(t);ix=records['active'];reader=context(t,s)if len(ix)else None
    out={k:pick(q,k)for k in (PRIMARY,PRIOR)}
    simulation={'ix':ix}
    for mode,(a,b,c)in READERS.items():
        base=pick(q,a);f=pick(r,b);g=pick(r,c)
        for key in ('p','pred'):
            source=f if mode=='agent'else g
            np.testing.assert_allclose(base[key][:,ix],source[key][:,ix],rtol=0.,atol=1.e-12)
        if not len(ix):
            for label in labels(mode):out[label]=base
            continue
        assert np.all(f['observed'][:,ix])and np.all(g['observed'][:,ix])
        idx=receiving(f,g,mode);values=records['measured']
        assert values.shape==(len(ix),4+2*DRAWS)
        simulations=[]
        for block in range(0,values.shape[1],16):
            group=prediction(reader,idx,values[:,block:block+16],ix)
            for row in group:simulations.append({k:row[k][:,ix]for k in ('p','pred')})
        for key in ('p','pred'):
            z=np.stack([m[key]for m in simulations])
            np.testing.assert_allclose(z[0],f[key][:,ix],rtol=0.,atol=1.e-12)
            np.testing.assert_allclose(z[1],g[key][:,ix],rtol=0.,atol=1.e-12)
            simulation[mode+'_'+key]=z[4:]
        for j,label in enumerate(labels(mode)):
            entry={k:v.copy()for k,v in base.items()}
            for k in ('p','pred'):entry[k][:,ix]=simulations[j][k]
            # These request indicators describe positions in the last step only.
            out[label]=entry
    f=DIR/(t+'_random.npz')
    if not f.exists():save_npz(f,**simulation)
    with np.load(f,allow_pickle=False)as d:
        for k,v in simulation.items():np.testing.assert_array_equal(v,d[k])
    return out


def verify():
    lock()
    note=dict(config=spec(),measurements=sha(COST),correction=sha(Path(__file__)),
              rule='bind donor receipt to the receiver query, verify all four frozen crossings')
    if not NOTICE.exists():
        # Recovery is permitted only before completion and outside the affected rows.
        assert not mark(STUDY,CLOSE).exists()
        preserved={}
        for t in TASKS:
            prev=mark(STUDY,CLOSE).parent/(t+'.json')
            if prev.exists():
                assert not len(read_once(t)['active'])
                assert read(prev)['digest']==sha(prev.with_suffix('.npz'))
                preserved[t]=sha(prev)
        publish(NOTICE,dict(spec=note,utc=utc(),preserved=preserved))
    m=read(NOTICE);assert m['spec']==note
    for t,v in m['preserved'].items():
        assert sha(mark(STUDY,CLOSE).parent/(t+'.json'))==v


def run(stage):
    verify()
    if stage=='compare':
        evaluate(STUDY,'matched',comparisons());simulate();return
    source=spec()|dict(measurements=sha(COST),comparisons=comparisons())
    freeze(STUDY,CLOSE,source,compose,False)
    review_calibration(STUDY)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=(CLOSE,'compare'))
    run(p.parse_args().mode)
