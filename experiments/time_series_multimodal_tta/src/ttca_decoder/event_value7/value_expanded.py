"""Full automatic controls and language baselines for an expanded, dated search space."""
from value_contact import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,DEPOT,NEW,archive,Counter,memory,base,original,resolved,
    text,SUPPORT,DATA,LOW)
import value_contact as catalog
import value_wiremenu as old
from itertools import combinations
from value_unmet import EXT

MATERIAL=DEPOT/'numeric.json'
CLEAN='old_vetted'
CURRENT='new_raw'
PREVIOUS='old_raw'
UNFILTERED='new_any'
ORIGINAL='previous'
NO_FURTHER='unassisted'
ALL='union'
STRICT='checked'
FULL='expanded'
CATALOG=('old','new')
STATS=base.STATS
BOTH=base.BOTH
SINGLE=old.SINGLE
WIDE=old.WIDE
AUTO=old.AUTO
TARGET=old.TARGET
QUERY=old.QUERY


def score(t,first=-1):
    d=archive(t);a=memory(t)
    if first<0:return a['corr'],a['counts'],a['mature']
    c,ok,n=base.measure(a['x'],a['ok'],a['segments'],a['labels'],first)
    eligible=a['mature']&ok.all(0)&(d['issuer']!=d['issuer'][first])
    return c,n,eligible


def best(c,n,ok,a,b,rank=0):
    x=c[:,:,b,a]
    s=base.stable(x)*np.sqrt(n.min(0))
    j=np.flatnonzero(ok)
    if not len(j):return -1
    order=j[np.lexsort((j,-np.abs(x[:,j].mean(0)),-s[j]))]
    return int(order[rank%len(j)])


def propose(t):
    # All first fields receive the same opportunity for a follow-up; generation is never needed here.
    c,n,valid=score(t);k=c.shape[-1]
    d=archive(t);before=~d['inserted']
    init={i:best(c,n,valid,r['a'],r['b'],r['aim']+len(base.MOTIVE)*int(r['a']>r['b']))
        for i,r in base.plan(t).items()}
    stats={};pairs=[];legacy=[]
    for j in np.flatnonzero(valid):
        x,m,good=score(t,int(j))
        suggested={}
        pairs.append([int(j),-1])
        if before[j]:legacy.append([int(j),-1])
        for a,b in combinations(range(k),2):
            h=best(x,m,good,a,b)
            if h>=0:pairs.append([int(j),h])
            if before[j]:
                y=best(x,m,good&before,a,b)
                if y>=0:legacy.append([int(j),y])
            suggested[str(a)+'/'+str(b)]=h
            suggested[str(b)+'/'+str(a)]=h
        stats[str(j)]=suggested
    return dict(first=init,second=stats,pairs=pairs,legacy=legacy)


def spec():
    return dict(source=sha(SUPPORT),code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
        dependencies=[sha(Path(m.__file__))for m in (base,catalog)])


@lru_cache(1)
def generate():
    c=spec();tic=monotonic()
    if not MATERIAL.exists():
        assert not (OUT/'frozen.json').exists()
        data={}
        for t in TASKS:
            if t not in base.eligible():continue
            path=DEPOT/(t+'_automatic.json')
            if not path.exists():publish(path,dict(cfg=c,task=t,proposal=propose(t)))
            r=read(path);assert r['cfg']==c and r['task']==t
            data[t]=r['proposal']
            print(utc(),t,len(set(map(tuple,data[t]['pairs']))),len(data[t]['second']),round(monotonic()-tic,2),flush=True)
        publish(MATERIAL,dict(cfg=c,proposals=data,digest=digest(data),utc=utc(),seconds=monotonic()-tic))
    a=read(MATERIAL)
    assert a['cfg']==c and a['digest']==digest(a['proposals'])
    return a['proposals']


def follow(t,j,r):
    if j<0:return -1
    options=generate()[t]['second'].get(str(j))
    return options[str(r['a'])+'/'+str(r['b'])]if options else -1


class Options:
    def __init__(self,t,names):
        self.t=t;self.data=archive(t);self.m=memory(t)
        self.values={k:[]for k in names}
        assert len(names)==len(self.values)
        self.pairs={}
        self.items=[]

    def buy(self,name,j,k=-1):
        if j<0:return
        assert j<len(self.data['kind'])
        if k>=0:assert self.data['issuer'][j]!=self.data['issuer'][k]
        index=self.pairs.setdefault((int(j),int(k)),len(self.pairs))
        if index not in self.values[name]:self.values[name].append(index)

    def both(self,name,j,k):
        self.buy(name,j)
        if k>=0:self.buy(name,j,k)

    def defaults(self):
        h=generate()[self.t]
        for j,k in h['pairs']:
            self.buy(WIDE,j,k)
            if k<0:self.buy(SINGLE,j)
        for j,k in h['legacy']:self.buy(ORIGINAL,j,k)
        for i,r in base.plan(self.t).items():
            j=h['first'][i]
            self.both(AUTO,j,follow(self.t,j,r))
        return self

    def finish(self):
        links=[self.pairs[(j,-1)]for j,k in self.pairs]
        self.values[ALL]=list(range(len(self.pairs)))
        return dict(forms=[list(v)for v in self.pairs],options=self.values,single=links,
                  log=self.items,through=int(self.m['last']))


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),len(generate()))
