"""Local claim queries, executable evidence, and source-preserving interventions."""
from dataclasses import replace
from collections import Counter
from types import SimpleNamespace
import hashlib
import math
import numpy as np
import torch
from ground_claims import extract, verify, OPS, unit_for
from ground_data import sha, read, HERE

MAX_CLAIMS = 24
NUM_QUERY = len(OPS)+5
NUM_SIGNAL = 9


def cache(root):
    d = root/'snippets'
    meta = read(d/'meta.json')
    assert meta['parser']==sha(HERE/'ground_claims.py')
    assert meta['inputs']==sha(d/'text.json') and meta['emb']==sha(d/'emb.npy')
    return {s:i for i,s in enumerate(read(d/'text.json'))}, np.load(d/'emb.npy',mmap_mode='r')


def intervention(ds, c, x, kind):
    """Change one coordinate while preserving all available observations."""
    if kind=='shift':
        span = c.stop-c.start
        start = (c.start + max(1,len(x)//2)) % (len(x)-span+1)
        if start==c.start and span<len(x):
            start = (start+1) % (len(x)-span+1)
        new = replace(c,start=start,stop=start+span)
    elif kind=='variable':
        compatible = [j for j in range(x.shape[1]) if unit_for(ds,j)==unit_for(ds,c.var)]
        if len(compatible)<2 and c.op=='change' and not math.isfinite(c.value):
            compatible = list(range(x.shape[1]-int(ds.startswith('weather'))))
        if c.var not in compatible or len(compatible)<2:
            return c
        j = compatible[(compatible.index(c.var)+1)%len(compatible)]
        new = replace(c,var=j,unit=unit_for(ds,j))
    elif kind=='direction':
        new = replace(c,direction=-c.direction) if c.direction else c
    else:
        raise ValueError(kind)
    return verify(ds,new,x)


def diagnose(d, parsed, idx):
    count = Counter()
    for i in idx:
        group = parsed[i]
        count['windows'] += 1
        count['no_claim'] += int(not group)
        count['distinct_var'] += int(len({c.var for c in group})>=2)
        count['distinct_time'] += int(len({(c.start,c.stop) for c in group})>=2)
        count['checked'] += int(any(c.status for c in group))
        count['contradiction'] += int(any(c.status==-1 for c in group))
        count['claims'] += len(group)
        count['discarded'] += max(0,len(group)-MAX_CLAIMS)
        for c in group[:MAX_CLAIMS]:
            count[('contradicted','unresolved','supported')[c.status+1]] += 1
            count['localized'] += int(c.stop-c.start < len(d.x[i]))
            count['explicit'] += int(c.precision==2)
            if c.status!=1:
                continue
            for k in ('shift','variable','direction'):
                v = intervention(d.ds,c,d.x[i],k)
                if (v.var,v.start,v.direction)==(c.var,c.start,c.direction):
                    continue
                count[k+'_probed'] += 1
                count[k+'_rejected'] += int(v.status==-1)
    return dict(count)


def span_features(values):
    # Last point, initial point, mean, SD, min, max, net change, path variation, extent.
    return [values[-1],values[0],values.mean(),values.std(),values.min(),values.max(),
            values[-1]-values[0],np.abs(np.diff(values)).mean() if len(values)>1 else 0.,
            np.ptp(values)]


def build(d, bank):
    lookup, vectors = bank
    n, steps, cols = d.x.shape
    parsed = [extract(d.ds,t,x) for t,x in zip(d.texts,d.x)]
    stats = {s:diagnose(d,parsed,getattr(d,s)) for s in ('tr','cal','hold')}
    # Constant output width for all arms. Embeddings are standardized by one train-only mean.
    m = MAX_CLAIMS
    qid = np.zeros((n,m),dtype=int)
    perm = np.broadcast_to(np.arange(m),(n,m)).copy()
    mask = np.zeros((n,m),bool)
    q = np.zeros((n,m,NUM_QUERY),dtype=np.float32)
    # Evidence consists of variable, interval, measurement and verification, in that order.
    width = cols+5+NUM_SIGNAL+3
    full = np.zeros((n,m,width),dtype=np.float32)
    whole = np.zeros_like(full)
    pooled = np.zeros_like(full)
    x = d.x
    mu = x[d.tr].mean((0,1))
    sd = x[d.tr].std((0,1)).clip(1e-6)
    z = np.clip((x-mu)/sd,-8,8)
    hot = np.eye(cols)
    status = np.eye(3)
    ops = np.eye(len(OPS))
    for i,row in enumerate(parsed):
        count = min(m,len(row))
        mask[i,:count] = True
        if count>1:
            # Derangement preserves the full multiset of evidence including validation status.
            seed = int(hashlib.sha256(('2026'+d.ids[i]).encode()).hexdigest()[:8],16)
            order = np.random.default_rng(seed).permutation(count)
            perm[i,order] = np.roll(order,1)
        for j,c in enumerate(row[:count]):
            assert d.texts[i][c.begin:c.end]==c.text
            a,b,k = c.start,c.stop,c.var
            qid[i,j] = lookup[c.text]
            q[i,j] = [*ops[OPS.index(c.op)], c.direction, float(math.isfinite(c.value)),
                      float(c.monotone), float(c.decidable), b-a==1 and c.op=='level']
            times = [a/steps,b/steps,(b-a)/steps,c.precision/2.,float(b-a==1)]
            full[i,j] = [*hot[k],*times,*span_features(z[i,a:b,k]),*status[c.status+1]]
            whole[i,j] = [*hot[k],0.,1.,1.,0.,0.,*span_features(z[i,:,k]),0.,0.,0.]
            pooled[i,j] = [*np.zeros(cols),*times,*span_features(z[i,a:b].mean(1)),0.,0.,0.]
    train_ids = qid[d.tr][mask[d.tr]]
    center = vectors[train_ids].mean(0)
    emb = torch.from_numpy((vectors-center)*np.sqrt(vectors.shape[1])).float()
    return SimpleNamespace(qid=torch.as_tensor(qid),q=torch.tensor(q),mask=torch.tensor(mask),
        vectors=emb,full=torch.tensor(full),whole=torch.tensor(whole),pooled=torch.tensor(pooled),
        perm=torch.tensor(perm),stats=stats,dim=width,center=center,mu=mu,sd=sd)


def inputs(h,arm):
    full = h.full
    if arm=='no_time':
        return h.whole
    if arm=='no_var':
        return h.pooled
    if arm=='no_check':
        result = full.clone()
        result[:,:,-3:] = 0.
        return result
    if arm=='shuffle':
        return full.gather(1,h.perm.unsqueeze(-1).expand_as(full))
    if arm=='text':
        return torch.zeros_like(full)
    if arm=='no_status_link':
        result = full.clone()
        result[:,:,-3:] = full[:,:,-3:].gather(1,h.perm.unsqueeze(-1).expand(-1,-1,3))
        return result
    if arm=='no_numeric':
        result = full.clone()
        result[:,:,-3-NUM_SIGNAL:-3] = 0.
        return result
    return full

