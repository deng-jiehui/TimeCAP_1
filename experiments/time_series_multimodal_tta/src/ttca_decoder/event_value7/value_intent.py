"""Reuse only the previously captured, pre-retrieval representations of the 9B writer."""
from value_data import (CACHE,SETUP,SEED,SEEDS,PARTS,OUT,Path,TASKS,SPEC,utc,read,sha,digest,publish,
                   table,Counter,np,ArgumentParser,lru_cache,monotonic,defaultdict,data,save_npz)
from value_capture import features,note,examples,torch
from value_examples import ROLES
from replay_data import REVISION,LIMIT,SYSTEM
import value_capture,value_examples

ROOT=OUT/'initiative'
TENSORS=CACHE/'intent'
CHANNELS=('pre','projection','initial','different')


def settings(s):
    return dict(code=sha(Path(__file__)),program=sha(Path(value_capture.__file__)),
         parent=sha(Path(value_examples.__file__)),queries=sha(note(s)),stage=s,
         channels=list(CHANNELS),model=REVISION,seed=SEED,max_tokens=LIMIT,
         temperature=0.,top_p=1.,system=digest(SYSTEM),source=sha(SETUP))


def mark(s):return ROOT/'representations'/(s+'.json')


def normalized(x):
    return torch.nn.functional.normalize(x.float(),dim=0).numpy().astype('float16')


def encode(row,bank):
    a,b,c=(bank[k]for k in row['keys'])
    # Position 0 predicts the first word from just the prompt. Later positions know the query, never its return.
    assert len(c['y'])>=2
    u=c['u'][0];x=c['x'][0]
    assert x.ndim==u.ndim==1
    out=[normalized(u),normalized(x)]
    for d in (a,b):
        assert len(d['u'])==len(d['y'])and len(d['y'])>=2
        out.append(normalized(d['u'][1:].float().mean(0)))
    return out


def save(s):
    torch.set_num_threads(1)
    start=monotonic();cfg=settings(s)
    if mark(s).exists():
        for t in TASKS:load(t,s)
        return
    assert not (OUT/'frozen.json').exists()
    _,mapping=examples(s)
    files={};bank=None
    for t in TASKS:
        f=TENSORS/s/(t+'.npz')
        q=f.with_suffix('.json')
        ordered=[r for r in mapping if r['t']==t]
        ix=np.array([v['i']for v in ordered])
        ids=np.array([v['id']for v in ordered])
        np.testing.assert_array_equal(ids,data(t)['ids'][ix])
        assert (np.diff(ix)>0).all()
        if q.exists():
            assert read(q)['spec']==cfg and read(q)['sha']==sha(f)
        else:
            if bank is None:bank=features(s)
            collected=[encode(v,bank)for v in ordered]
            arrays={k:np.stack(a)for k,a in zip(CHANNELS,zip(*collected,strict=True),strict=True)}
            if f.exists():
                with np.load(f,allow_pickle=False)as d:
                    for name,a in arrays.items():np.testing.assert_array_equal(a,d[name])
            else:save_npz(f,ids=ids,ix=ix,**arrays)
            publish(q,dict(spec=cfg,sha=sha(f),ids=digest(ids.tolist()),n=len(ix),
                           width={k:a.shape[1]for k,a in arrays.items()},utc=utc()))
        files[t]=sha(q)
        print(utc(),s,t,len(ix),round(monotonic()-start,1))
    publish(mark(s),dict(cfg=cfg,files=files,seconds=monotonic()-start,utc=utc()))


@lru_cache(6)
def load(t,s):
    cfg=read(mark(s));f=TENSORS/s/(t+'.npz')
    flag=f.with_suffix('.json')
    assert cfg['cfg']==settings(s) and cfg['files'][t]==sha(flag)
    assert read(flag)['sha']==sha(f)
    with np.load(f,allow_pickle=False)as q:r=dict(q)
    np.testing.assert_array_equal(r['ids'],data(t)['ids'][r['ix']])
    for k in CHANNELS:
        np.testing.assert_allclose(np.linalg.norm(r[k].astype(float),axis=1),1.,atol=.002)
    return r


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',choices=PARTS,nargs='+')
    for s in p.parse_args().stages:save(s)
