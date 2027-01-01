"""A forecast with unpurchased measurements integrated out. No access to their values in the bidding pass."""
import numpy as np
from numba import njit


def extract(tree,source):
    tr=tree.tree_
    l=tr.children_left.copy()
    r=tr.children_right.copy()
    v=tr.feature.copy()
    threshold=tr.threshold.copy()
    q=tr.value[:,0,:].copy()
    q=q/q.sum(1,keepdims=True)
    observed=l>=0
    frac=np.zeros(len(l))
    frac[observed]=tr.weighted_n_node_samples[l[observed]]/tr.weighted_n_node_samples[observed]
    index=np.full(len(v),-2,np.int64)
    index[observed]=source[v[observed]]
    assert np.all((frac[observed]>0.)&(frac[observed]<1.))
    return l,r,v,threshold,frac,q,index


@njit
def price(free,intercept,slope,groups,l,r,v,threshold,frac,q,index):
    """Decompose dispersion and decision information by source before opening any reports.

    Revealing features in tree order telescopes to the hidden-branch variation on each tree.
    The attribution is path dependent, not a claim of the exact gain of buying just one source.
    """
    n,m,k=len(free),len(l),q.shape[1]
    belief=np.empty((n,k))
    risk=np.zeros((n,groups,k))
    reward=np.zeros((n,groups))
    routes=np.zeros((n,groups))
    utility=np.zeros((n,2))
    leaves=np.zeros((n,k))
    mu=np.empty((m,k));score=np.empty(m);mass=np.zeros(m)
    for i in range(n):
        for u in range(m-1,-1,-1):
            a=l[u];b=r[u];g=index[u]
            if a<0:
                for c in range(k):mu[u,c]=q[u,c]
            elif g<0:
                follow=a if free[i,v[u]]<=threshold[u] else b
                for c in range(k):mu[u,c]=mu[follow,c]
            else:
                f=frac[u]
                for c in range(k):mu[u,c]=f*mu[a,c]+(1.-f)*mu[b,c]
            s=-np.inf
            for c in range(k):s=max(s,intercept[i,c]+slope[i,c]*mu[u,c])
            score[u]=s
        mass[0]=1.
        utility[i,0]=score[0]
        for c in range(k):belief[i,c]=mu[0,c]
        for u in range(m):
            a=l[u];b=r[u];g=index[u];w=mass[u]
            if a<0:
                for c in range(k):leaves[i,c]+=w*(mu[u,c]-mu[0,c])**2
                utility[i,1]+=w*score[u]
            elif g<0:
                choose=free[i,v[u]]<=threshold[u]
                mass[a]=w if choose else 0.
                mass[b]=0. if choose else w
            else:
                f=frac[u]
                mass[a]=w*f
                mass[b]=w*(1.-f)
                routes[i,g]+=w
                reward[i,g]+=w*(f*score[a]+(1.-f)*score[b]-score[u])
                for c in range(k):
                    risk[i,g,c]+=w*f*(1.-f)*(mu[a,c]-mu[b,c])**2
    return belief,risk,reward,routes,utility,leaves


@njit
def reveal(free,facts,columns,groups,l,r,v,threshold,frac,q,index):
    """Offline paired interventions. Each column of the output sees one source and no other external answer.

    columns[j] is the global source ID of the intervention in column j. Input facts are the external
    columns alone, indexed relative to free. NaN is never a branch choice. It leaves a question hidden.
    """
    n=len(free);k=q.shape[1]
    observed=np.zeros((n,len(columns),k))
    values=np.empty((len(v),len(columns),k))
    for i in range(n):
        for u in range(len(v)-1,-1,-1):
            a=l[u];b=r[u];g=index[u]
            if a<0:
                for j in range(len(columns)):
                    for c in range(k):values[u,j,c]=q[u,c]
            elif g<0:
                follow=a if free[i,v[u]]<=threshold[u]else b
                for j in range(len(columns)):
                    for c in range(k):values[u,j,c]=values[follow,j,c]
            else:
                for j in range(len(columns)):
                    if columns[j]==g or columns[j]==groups:
                        value=facts[i,v[u]-free.shape[1]]
                    else:value=np.nan
                    if np.isnan(value):
                        f=frac[u]
                        for c in range(k):values[u,j,c]=f*values[a,j,c]+(1.-f)*values[b,j,c]
                    else:
                        follow=a if value<=threshold[u]else b
                        for c in range(k):values[u,j,c]=values[follow,j,c]
        for j in range(len(columns)):
            for c in range(k):observed[i,j,c]=values[0,j,c]
    return observed


def verify(values):
    base,risk,reward,_,utility,leaves=values
    np.testing.assert_allclose(risk.sum(1),leaves,atol=1.e-9)
    np.testing.assert_allclose(reward.sum(1),utility[:,1]-utility[:,0],atol=1.e-9)
    assert np.min(reward)>=-1.e-10 and np.min(risk)>=0.
    np.testing.assert_allclose(base.sum(1),1.,atol=1.e-8)


def infer(model,free,facts,assignment,intercept,slope,groups):
    """Two stages with fixed fitted trees. No task name or model response can enter the first one."""
    trees=[extract(tree,assignment)for tree in model.estimators_]
    assert (assignment[:free.shape[1]]==-1).all()
    assert np.all((assignment[free.shape[1]:]>=0)&(assignment[free.shape[1]:]<groups))
    free=np.ascontiguousarray(free,dtype=np.float32)
    results=None
    for tree in trees:
        x=price(free,intercept,slope,groups,*tree)
        if results is None:results=list(x)
        else:
            for j,v in enumerate(x):results[j]+=v
    for v in results:v/=len(trees)
    verify(results)
    # Freeze bids before this function can even coerce the answer matrix into a numeric array.
    base,risk,reward,routes,_,_=results
    facts=np.ascontiguousarray(facts,dtype=np.float32)
    assert facts.shape==(len(free),len(assignment)-free.shape[1])
    columns=np.arange(groups+1,dtype=np.int64)
    observed=np.zeros((len(free),len(columns),base.shape[1]))
    for tree in trees:observed+=reveal(free,facts,columns,groups,*tree)
    observed/=len(trees)
    np.testing.assert_allclose(observed.sum(2),1.,atol=1.e-8)
    return dict(base=base,dispersion=risk,option=np.maximum(0.,reward),count=routes,
             opened=observed[:,:-1],complete=observed[:,-1])
