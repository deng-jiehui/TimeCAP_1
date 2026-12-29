"""History-only statistics cards, deterministic neighbors and light probes."""
import numpy as np
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from scipy.special import softmax


def scaled(x, train):
    return np.clip(StandardScaler().fit(x[train]).transform(x), -12, 12).astype("float32")


def text_coordinates(text, train, rank=24):
    pca = PCA(n_components=min(rank,len(train)-1), svd_solver="randomized", random_state=2026)
    return pca.fit(text[train]).transform(text)


def numeric_cards(ds, x):
    v = x.astype(float)
    delta = np.diff(v, axis=1)
    slope = np.linspace(-1, 1, v.shape[1])
    generic = np.concatenate([v[:, -1], v.mean(1), v.std(1), v.ptp(1), delta.std(1),
                              (v*slope[None,:,None]).sum(1)/np.dot(slope,slope),
                              (v[:,-1]-v.mean(1))/np.maximum(v.std(1),1e-5),
                              v[:,-3:].mean(1)-v[:,-6:-3].mean(1)],axis=1)
    if ds.startswith("healthcare"):
        t = 6.26 if ds.endswith("positive") else 7.84
        s = v[:,:,3] - t
        extra = np.stack([s[:,-1],s[:,-1]+np.diff(s,axis=1)[:,-2:].mean(1),
                          np.sign(s[:,-1]),np.mean(s[:,-4:]>0,axis=1)],axis=1)
    elif ds.startswith("finance"):
        target = 0 if ds.endswith("sp500") else 2
        ret = np.diff(np.log(np.maximum(v,1e-8)),axis=1)
        s = ret[:,:,target]
        extra = np.column_stack([s[:,-1]-.01,s[:,-1]+.01,abs(s[:,-1])-.01,
                                 np.mean(abs(s)>.01,axis=1),ret[:,-5:].std(1),ret[:,-1]])
    else:
        # Weather pickle order is humidity, pressure, temperature, wind speed, direction.
        rh, pr, temp, speed, angle = v.transpose(2,0,1)
        rad = np.deg2rad(angle)
        extra = np.column_stack([rh[:,-6:].mean(1),pr[:,-6:].mean(1)-pr[:,:6].mean(1),
                                 temp[:,-6:].mean(1)-temp[:,:6].mean(1),
                                 (speed*np.sin(rad))[:,-6:].mean(1),
                                 (speed*np.cos(rad))[:,-6:].mean(1),
                                 np.mean(rh[:,-6:]>90,axis=1)])
    return generic, extra


def regression(x, y, train, c=.1, weight=None):
    head = LogisticRegression(C=c, max_iter=400, class_weight=weight, random_state=2026)
    head.fit(x[train], y[train])
    return head.predict_proba(x)


def distilled_time(stats, teacher, alternate, train, use_agreement):
    # Distil two independently generated summaries into a vector student.
    similarity = (normalize(teacher[train])*normalize(alternate[train])).sum(1)
    selected = train[similarity >= np.median(similarity)] if use_agreement else train
    target = normalize(teacher + alternate) if use_agreement else teacher
    model = Ridge(alpha=10.).fit(stats[selected], target[selected])
    return model.predict(stats),len(selected)


def neighbor_data(stats, text, train, queries, k, alpha, lam=1., method="similarity", seed=2026):
    a, b = normalize(stats), normalize(text)
    relevance = alpha*(a[queries]@a[train].T) + (1-alpha)*(b[queries]@b[train].T)
    rng=np.random.default_rng(seed)
    if method == "random":
        return np.stack([rng.choice(train,k,replace=False) for _ in queries])
    if method in ("fixed","recent"):
        fixed = train[-k:] if method=="recent" else train[np.linspace(0,len(train)-1,k,dtype=int)]
        return np.tile(fixed,(len(queries),1))
    pool = np.argsort(-relevance,kind="stable")[:,:min(32,len(train))]
    if lam == 1:
        return train[pool[:,:k]]
    chosen = []
    for row, indices in enumerate(pool):
        aa, bb = a[train[indices]], b[train[indices]]
        sim = alpha*(aa@aa.T)+(1-alpha)*(bb@bb.T)
        selected = [0]
        while len(selected)<k:
            score = lam*relevance[row,indices]-(1-lam)*sim[:,selected].max(1)
            score[selected] = -np.inf
            selected.append(int(score.argmax()))
        chosen.append(train[indices[selected]])
    return np.stack(chosen)


def posterior(neighbors,y,classes):
    counts = np.eye(classes)[y[neighbors]].sum(1)
    return (counts+.5)/(counts.sum(1,keepdims=True)+.5*classes)


def entropy(p):
    return -(p*np.log(p.clip(1e-9))).sum(1)/np.log(p.shape[1])


def calibrate(p, t):
    return softmax(np.log(p.clip(1e-8))/t,axis=1)
