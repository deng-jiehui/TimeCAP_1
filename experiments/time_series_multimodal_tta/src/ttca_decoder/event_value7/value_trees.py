"""Portable snapshots for evaluating truly new phrases, without refitting or unpickling a regressor."""
from value_data import np,save_npz,sha,read,publish,utc,SEEDS
from value_increment import FIELDS,post_inputs


def flatten(model):
    trees=[s.tree_ for s in model.estimators_]
    size=[t.node_count for t in trees]
    base=np.cumsum([0,*size[:-1]])
    def cat(key,offset=False):
        return np.concatenate([getattr(tree,key)+(i if offset else 0)for i,tree in zip(base,trees)])
    return dict(roots=base,left=cat('children_left',True),right=cat('children_right',True),
                features=cat('feature'),boundary=cat('threshold'),value=cat('value')[:,:,0])


def predict(tree,x):
    """Apply trees in sklearn summation order. Split comparisons use float32 feature values."""
    features=tree['features']
    x=x.astype(np.float32)
    assert np.isfinite(x).all()
    rows=np.arange(len(x))
    y=np.zeros((len(x),tree['value'].shape[1]))
    for root in tree['roots']:
        u=np.full(len(x),root,int)
        for _ in range(16):
            idx=rows[features[u]>=0]
            if len(idx)==0:break
            k=u[idx]
            left=x[idx,features[k]]<=tree['boundary'][k]
            u[idx]=np.where(left,tree['left'][k],tree['right'][k])
        assert np.all(features[u]<0)
        y+=tree['value'][u]
    return y/len(tree['roots'])


def checkpoint(folder,when,seed):
    return folder/'models'/('read_%d_leaf40_t64_s%d.npz'%(when,seed))


def persist(folder,when,seed,model,x,config):
    path=checkpoint(folder,when,seed)
    tree=flatten(model)
    np.testing.assert_array_equal(predict(tree,x),model.predict(x))
    if path.exists():
        with np.load(path,allow_pickle=False) as got:
            for key,v in tree.items():np.testing.assert_array_equal(v,got[key])
    else:save_npz(path,**tree)
    rec=path.with_suffix('.json')
    note=dict(spec=config,when=int(when),seed=int(seed),model=sha(path))
    if rec.exists():assert read(rec)==note
    else:publish(rec,note)


def project(z,folder,config):
    x=post_inputs(z)
    when=z['times'].min()
    out=[]
    for seed in SEEDS:
        path=checkpoint(folder,when,seed)
        assert read(path.with_suffix('.json'))==dict(spec=config,when=int(when),seed=int(seed),model=sha(path))
        with np.load(path,allow_pickle=False)as pack:
            v=predict(dict(pack),x.reshape(-1,x.shape[-1]))
        out.append(v.reshape(*x.shape[:2],len(FIELDS)))
    return np.stack(out)
