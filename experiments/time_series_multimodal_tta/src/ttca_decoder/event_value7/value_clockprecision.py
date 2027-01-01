"""Audit numerical amplification in title-only controls. Preserve previously valid predictions."""
from value_evidencepower import (SEED,SEEDS,TASKS,SETUP,sha,read,publish,table,save_npz,Path,digest,
     monotonic,utc,np,ArgumentParser,Counter,defaultdict,lru_cache,EARLY,TRAIN,CLOSE,informative,
     transfer as raw_transfer,batches,report,sequence)
from value_timeeffect import CONTROL,ROOT,WORDS,WHEN,STALE,COUNT,collect
import value_evidencepower,value_timeeffect

REPAIRED=ROOT/'corrected.json'
TOL=64.*np.finfo(np.float32).eps


def constant(x,h):
    a=x[h]
    q=a[np.isfinite(a).all(-1)]
    if not len(q):return True
    # Dense report and title vectors have unit norm. Float32 averaging/re-normalizing repeated
    # copies of one fixed headline can leave tiny variations that must not be standardized.
    return np.max(np.linalg.norm(q-q[0],axis=-1))<TOL


def transfer(p,y,x,hist,idx,scale):
    if not scale and constant(x,hist):return np.zeros((len(idx),p.shape[-1]))
    return raw_transfer(p,y,x,hist,idx,scale)


def repair(step,x,parts):
    corrected=step.copy();offset=0;zeroed=0
    for hist,idx in parts:
        if constant(x,hist):
            corrected[offset:offset+len(idx)]=0.
            zeroed+=len(idx)
        offset+=len(idx)
    assert offset==len(step)
    num=int(np.sum(np.any(corrected!=step,axis=-1)))
    return corrected,zeroed,num


def config():
    return dict(seed=SEED,seeds=list(SEEDS),controls=sha(CONTROL),script=sha(Path(__file__)),
           algorithm=sha(Path(value_evidencepower.__file__)),inputs=sha(Path(value_timeeffect.__file__)),
           tolerance=float(TOL),scale='unit-length normalized vectors only',setup=sha(SETUP))


def run_one(t):
    f=ROOT/(t+'.json');v=f.with_suffix('.npz')
    assert read(CONTROL)['files'][t]==sha(f)and read(f)['file']==sha(v)
    with np.load(v,allow_pickle=False)as values:
        a,b=values['step'],values['seen']
    archive=read(f)['rows'];scores=[];stats=[]
    z,pre,late,ids,p,y,ends=sequence(t)
    parts=list(batches(z,pre,late,ends))
    features={(k,v):x for k,d in collect(t,pre,late)for v,x in d.items()}
    assert len(archive)==len(a)*3
    for i,step in enumerate(a):
        original=archive[3*i:3*i+3];r=original[0];name=r['source'];view=r['view']
        if view==COUNT:scores+=original;continue
        x=features[name,view]
        np.testing.assert_array_equal(b[i],np.isfinite(x[len(pre):]).any(1))
        corrected,bound,changed=repair(step,x,parts)
        if changed:
            meta={k:r[k]for k in ['group','source','feature','column','view','title']}
            scores+=list(report(t,z,pre,late,y,meta,np.isfinite(x).any(1),corrected))
            a[i]=corrected
        else:scores+=original
        stats.append(dict(task=t,source=name,view=view,unidentified=bound,corrected=changed))
    return scores,stats,a


def run():
    tic=monotonic();cfg=config()
    if REPAIRED.exists():assert read(REPAIRED)['spec']==cfg;return
    scores=[];audit=[];trace={}
    for t in TASKS:
        if t not in informative():continue
        out,stats,step=run_one(t)
        trace[t]=step;scores.extend(out);audit.extend(stats)
        print(utc(),t,sum(v['corrected']for v in stats),round(monotonic()-tic,2),flush=True)
    blob=REPAIRED.with_suffix('.npz')
    if blob.exists():
        with np.load(blob,allow_pickle=False)as v:
            for k,q in trace.items():np.testing.assert_array_equal(v[k],q)
    else:save_npz(blob,**trace)
    publish(REPAIRED,dict(spec=cfg,actions=sha(blob),changes=table(ROOT/'precision.csv',audit),
             summary=table(REPAIRED.with_suffix('.csv'),scores),utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':ArgumentParser().parse_args();run()
