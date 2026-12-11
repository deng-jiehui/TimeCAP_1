"""Projected summary-score range and exact acquisition of summary and reader outputs."""
import math
import numpy as np
from scipy.linalg import helmert
from scipy.spatial import ConvexHull


def scores(prob):
    z=np.log(np.maximum(np.asarray(prob,dtype=np.float64),np.finfo(float).tiny))
    return z-z.mean(axis=-1,keepdims=True)


class ScoreRange:
    """Centered log scores for TimeCAP's two- or three-class tasks."""
    def __init__(self,vertices):
        self.points=np.asarray(vertices,dtype=float)
        if self.points.ndim!=2 or self.points.shape[1] not in (2,3) or len(self.points)==0:
            raise ValueError('Expected at least one binary or ternary score vector')
        self.basis=helmert(self.points.shape[1],full=False)
        self.coords=np.unique(self.points@self.basis.T,axis=0)
        self.hull=None
        if self.coords.shape[1]==2 and len(self.coords)>2 and np.linalg.matrix_rank(self.coords-self.coords[0])==2:
            self.hull=ConvexHull(self.coords)
            self.coords=self.coords[self.hull.vertices]

    def nearest(self,target):
        point=np.asarray(target,dtype=float)
        q=self.basis@point
        if len(self.coords)==1:
            nearest=self.coords[0]
        elif len(q)==1:
            nearest=np.clip(q,self.coords.min(),self.coords.max())
        else:
            if self.hull is not None:
                eq=self.hull.equations
                if np.max(eq[:,:-1]@q+eq[:,-1])<=0:
                    return point.copy(),0.
            a=self.coords;b=np.roll(a,-1,axis=0)
            if self.hull is None:
                # The points are collinear. Their farthest pair spans the entire segment.
                i,j=np.unravel_index(np.argmax(((a[:,None]-a[None,:])**2).sum(-1)),(len(a),len(a)))
                a,b=a[[i]],a[[j]]
            v=b-a
            t=np.clip(((q-a)*v).sum(1)/np.maximum((v*v).sum(1),1e-300),0,1)
            candidates=a+t[:,None]*v
            nearest=candidates[np.argmin(((candidates-q)**2).sum(1))]
        z=nearest@self.basis
        return z,float(np.linalg.norm(point-z))

    def restrict(self,target,radius):
        if not np.isfinite(radius):return np.asarray(target)
        z,d=self.nearest(target)
        if d<=radius:return np.asarray(target)
        return z+(radius/d)*(target-z)

    def certified(self,radius,lam,box=False):
        if not np.isfinite(radius) or lam>=1:return None
        # A vote for a rival is the worst permitted reader outcome.
        c=np.argmax(self.points.mean(0))
        rivals=np.arange(self.points.shape[1])!=c
        if box:
            gap=self.points[:,c].min()-self.points[:,rivals].max(0)-2*radius
        else:
            gap=(self.points[:,[c]]-self.points[:,rivals]).min(0)-math.sqrt(2)*radius
        return int(c) if np.min((1-lam)*gap-lam)>1e-10 else None


def radius_from(calibration_errors,alpha=.05):
    rank=math.ceil((len(calibration_errors)+1)*(1-alpha))
    return float(np.sort(calibration_errors)[rank-1]) if rank<=len(calibration_errors) else math.inf


def final_class(z,lam,label):
    ans=(1-lam)*z.copy();ans[label]+=lam
    return int(np.argmax(ans))


def read_vote(z,lam,fetch_reader,always=False):
    opts=[final_class(z,lam,k) for k in range(len(z))]
    if not always and len(set(opts))==1:return opts[0]
    return opts[fetch_reader()]


def classify(rng,radius,lam,fetch_summary,fetch_reader, *, box=False, eager=False):
    if not eager:
        label=rng.certified(radius,lam,box)
        if label is not None:return label
    z=rng.restrict(fetch_summary(),radius)
    return read_vote(z,lam,fetch_reader,always=eager and lam>0)
