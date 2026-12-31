"""A common, portable conditional forecast of the residual. Never reuse an article as multiple labels."""
from value_data import (OUT,SEEDS,TASKS,SETUP,SPEC,Path,np,read,sha,save_npz,publish,digest,utc,monotonic,
                training,ArgumentParser,lru_cache,Counter,defaultdict)
from value_views import mark,BASE,projected
from value_increment import post_inputs
from value_moments import fit_ensemble,temporal,post_action
from value_unique import numeric,feasible
from value_panel import TITLE,TEXT
from value_lessons import phases,frontiers
from value_trees import flatten,predict
import value_moments
import value_increment
import value_trees

DIR=OUT/'catalogue/conditional_forecasts'
K=3
MODES=('before','header','article')
SUPPORT=80


def data_before(stage,when):
    for s in phases(stage):
        for t in read(SETUP)['eligible']:
            z=projected(t,s)
            eligible=z['end']<when
            if not eligible.any():continue
            segment={k:(a[:,eligible] if k in ('p','pred','off','slope')else a[eligible])
                     for k,a in z.items()}
            assert segment['end'].max()<when
            yield t,segment,training(t)[segment['ix']]


def unique(z,key):
    return np.array([[bool(k) and k not in r[:j] for j,k in enumerate(r)]for r in z[key]])


def fields(bank):
    known=defaultdict(set)
    for t,z,y in bank:
        a,b=np.nonzero(unique(z,'passage_id'))
        for i,j in zip(a,b,strict=True):
            uid=z['issuer'][i,j],int(z['time'][i,j])
            for f in numeric(z['passage'][i,j]):
                if feasible(f):known[f].add(uid)
    return sorted(k for k,ed in known.items()if len(ed)>=SUPPORT)


def measured(z,header):
    items=np.zeros((*z['doc'].shape,2*len(header)))
    pos={k:2*i for i,k in enumerate(header)}
    for i,j in zip(*np.nonzero(z['doc']!='')):
        for key,r in numeric(z['passage'][i,j]).items():
            if key in pos:
                idx=pos[key]
                items[i,j,idx:idx+2]=(r,1.)
    return items


def features(z,vocabulary,view):
    if view=='before':return temporal(z)[:,None,:]
    if view=='header':return post_action(z,TITLE)
    assert view=='article'
    return np.concatenate((post_inputs(z),measured(z,vocabulary)),axis=-1)


def cases(data,vocabulary,view):
    matrices=[];labels=[];weights=[];ids=[];current=[]
    for t,z,y in data:
        f=features(z,vocabulary,view)
        if view=='before':
            chosen=np.ones((len(y),1),bool)
        else:chosen=unique(z,'doc' if view=='header'else 'passage_id')
        x=f[chosen]
        i,j=np.nonzero(chosen)
        # One unit of mass for all exposed alternatives at a time, three forecast seeds share the same outcome.
        w=1./chosen.sum(1)[i]
        p=z['p'].mean(0)[i]
        target=np.eye(p.shape[1])[y[i]]-p
        target=np.pad(target,((0,0),(0,K-p.shape[1])))
        matrices.append(x);labels.append(target);weights.append(w);ids.extend(z['ids'][i].tolist())
        current.extend(z['end'][i].tolist())
    assert np.isclose(np.concatenate(weights).sum(),len(set(ids)))
    return tuple(np.concatenate(v)for v in (matrices,labels,weights)),dict(latest=max(current),
            n=len(ids),times=len(set(ids)),id=digest(ids))


def contract(stage):
    return dict(implementation=sha(Path(__file__)),fit=sha(Path(value_moments.__file__)),
               reading=sha(Path(value_increment.__file__)),portable=sha(Path(value_trees.__file__)),
               train=[sha(mark(part,BASE))for part in phases(stage)],priors=sha(SETUP),
               seeds=list(SEEDS),count=64,leaf=40,depth=9,support=SUPPORT,origin=stage)


def complete(stage):return DIR/stage/'complete.json'


def file(stage,when,view,seed):
    return DIR/stage/f'{when}_{view}_trees64_leaf40_s{seed}.npz'

def learn(stage):
    tic=monotonic()
    spec=contract(stage)
    output=complete(stage)
    if output.exists():
        assert read(output)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    ledger={}
    for when,tasks in frontiers(stage).items():
        note=output.parent/(str(when)+'.json')
        if not note.exists():
            bank=list(data_before(stage,when))
            vocabulary=fields(bank)
            hist={};checks={}
            for view in MODES:
                (x,y,w),info=cases(bank,vocabulary,view)
                hist[view]=info
                assert info['latest']<when
                for seed in SEEDS:
                    p=file(stage,when,view,seed)
                    done=p.with_suffix('.json')
                    loc=dict(spec=spec,when=when,view=view,seed=seed,field=digest(vocabulary),inputs=info)
                    if done.exists():
                        rec=read(done)
                        assert rec['spec']==loc and rec['sha']==sha(p)
                    else:
                        fitted=fit_ensemble(x,y,seed,w)
                        arr=flatten(fitted)
                        np.testing.assert_array_equal(fitted.predict(x[:200]),predict(arr,x[:200]))
                        if p.exists():
                            with np.load(p,allow_pickle=False)as saved:
                                for k,v in arr.items():np.testing.assert_array_equal(v,saved[k])
                            h=sha(p)
                        else:h=save_npz(p,**arr)
                        publish(done,dict(spec=loc,sha=h,utc=utc()))
                    checks[p.name]=sha(p)
                print(utc(),stage,when,view,len(x),len(vocabulary),round(monotonic()-tic,2))
            publish(note,dict(spec=spec,fields=vocabulary,history=hist,files=checks,targets=tasks,utc=utc()))
        entry=read(note)
        assert entry['spec']==spec and entry['targets']==tasks
        for p,h in entry['files'].items():assert sha(note.parent/p)==h
        ledger[str(when)]=sha(note)
    publish(output,dict(spec=spec,policies=ledger,utc=utc(),seconds=monotonic()-tic))


@lru_cache(None)
def ledger(stage,when):
    receipt=read(complete(stage))
    assert receipt['spec']==contract(stage)
    note=DIR/stage/(str(when)+'.json')
    assert sha(note)==receipt['policies'][str(when)]
    meta=read(note)
    assert max(r['latest']for r in meta['history'].values())<when
    return meta


def apply(z,stage):
    k=z['p'].shape[-1]
    when=int(z['times'].min())
    profile=ledger(stage,when)
    bank={}
    for m in MODES:
        x=features(z,profile['fields'],m)
        result=[]
        for seed in SEEDS:
            path=file(stage,when,m,seed)
            assert sha(path)==profile['files'][path.name]
            with np.load(path,allow_pickle=False)as f:a=dict(f)
            u=predict(a,x.reshape(-1,x.shape[-1])).reshape(*x.shape[:2],K)
            r=u[:,:,:k]
            result.append(r-r.mean(-1,keepdims=True))
        bank[m]=np.stack(result)
    return bank


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    learn(p.parse_args().stage)
