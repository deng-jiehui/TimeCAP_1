"""Discover a concrete, recurring observation in settled text. Compare stability with circular time shifts."""
from value_unite import (TASKS,SEED,SEEDS,BASE,OUT,sha,digest,Path,read,publish,table,combined,extraction,
           np,monotonic,utc,ArgumentParser,Counter,defaultdict,lru_cache,joint,unique,literal,stamp as raw)
from value_data import training,SETUP,SPEC
from value_lens import previous
from value_repeatable import lead,periods,FRACTION
from value_supplement import LOCK
from value_changes import MIN,REG
from scipy.stats import rankdata
import value_unite,value_repeatable

AREA=BASE/'recurrence'
STAGES=('fit','cal','review')
SIMULATIONS=127
EPS=1.e-9
MAX_LOG=2.
BIN=8


def state(z):
    p=z['p'].mean(0)
    return np.column_stack([np.ones(len(p)),p,p**2,lead(z)])


def collected(t,s,random=False):
    start=joint(t,s)[0]['times'].min()
    db=combined()
    history=defaultdict(list)
    for part in previous(s):
        z=joint(t,part)[0]
        take=z['end']<start
        idx=z['ix'][take]
        entries=dict(uid=z['ids'][take],ix=idx,p=z['p'][:,take].mean(0),x=state(z)[take],
                y=training(t)[idx],times=z['times'][take],end=z['end'][take])
        for k,r in entries.items():history[k].append(r)
    h={k:np.concatenate(v)for k,v in history.items()}
    assert h['end'].max()<start and np.all(np.diff(h['ix'])>0)and len(set(h['uid']))==len(h['uid'])
    if random:h['y']=np.random.default_rng(SEED).permutation(h['y'])
    # Distinct passages per provider, one report per completed decision. No future coverage estimates.
    rows=defaultdict(list)
    used=defaultdict(set)
    for i,uid in enumerate(h['uid']):
        offers=literal(db,uid)
        records=sorted(offers.values(),key=lambda r:(-db['facts'][r]['time'],r))
        used_here=set()
        for key in records:
            d=db['facts'][key]
            group=subject(d)
            assert d['time']<h['times'][i]
            if group in used_here or d['passage']in used[group]:continue
            rows[group].append((i,key))
            used_here.add(group);used[group].add(d['passage'])
    return h,rows,start


def subject(d):return d['kind']+' | '+d['issuer']


def magnitude(z,features):
    """Mid-rank of a physical measurement, with the common expected value removed."""
    a=z@np.linalg.pinv(z,rcond=1.e-7)
    return features-a@features


def candidate(h,g,rows,sides):
    facts=combined()['facts']
    i=np.array([v for v,_ in rows])
    vals=[facts[k]['fields']for _,k in rows]
    key=sorted({k for d in vals for k in d})
    if not key:return
    x=np.array([[d.get(k,np.nan)for k in key]for d in vals],float)
    mask=np.isfinite(x)
    valid=(mask.sum(0)>=MIN)
    for ok in sides:valid&=mask[ok[i]].sum(0)>=MIN//2
    if not valid.any():return
    fields=np.array(key)[valid]
    x=x[:,valid]
    # In a group of columns with identical support the outcome residuals and null permutations coincide.
    bins=defaultdict(list)
    for j,ok in enumerate(np.isfinite(x).T):bins[ok.tobytes()].append(j)
    for columns in bins.values():
        a=np.asarray(columns,int);b=np.isfinite(x[:,a[0]])
        rs=i[b]
        assert np.isfinite(x[b][:,a]).all()
        yield dict(group=g,i=rs,x=x[b][:,a],keys=fields[a],refs=[rows[j][1]for j in np.flatnonzero(b)])


def part(x,p,y,measure,rng):
    n=len(p)
    q=rankdata(measure,axis=0)/n
    dx=magnitude(x,q)
    truth=np.eye(p.shape[-1])[y]
    dy=magnitude(x,truth-p)
    # A shift keeps class correlation, ordered errors and the repeated measurements intact.
    dx/=np.maximum(EPS,np.linalg.norm(dx,axis=0))
    dy/=np.maximum(EPS,np.linalg.norm(dy,axis=0))
    shifts=np.r_[0,rng.integers(min(BIN,n//2),n-min(BIN,n//2)+1,SIMULATIONS)]
    index=(np.arange(n)[:,None]-shifts)%n
    return ((dx.T@dy[index].reshape(n,-1))*np.sqrt(n)).reshape(q.shape[1],len(shifts),-1)


def strength(h,pack,sides):
    strength=[]
    ids=pack['i']
    for k,mask in enumerate(sides):
        use=mask[ids]
        idx=ids[use]
        rng=np.random.default_rng(SEED+k)
        strength.append(part(h['x'][idx],h['p'][idx],h['y'][idx],pack['x'][use],rng))
    scores=np.stack(strength)
    # A disagreement cannot become a positive bid. A zero signed residual communicates no value.
    both=np.where((scores>0).all(0)|(scores<0).all(0),abs(scores).min(0),0.)
    return scores[:,:,0,:],both


def contract(h,pack,c,k,evidence,score):
    """Freeze an empirical CDF, conditional expectation and one-step conditional odds slope."""
    ids=pack['i'];x=h['x'][ids];p=h['p'][ids]
    measure=pack['x'][:,c]
    order=rankdata(measure)/len(ids)
    coef=np.linalg.pinv(x,rcond=1.e-7)@order
    r=order-x@coef
    unit=max(np.sqrt((r**2).mean()),EPS)
    residual=np.clip(r/unit,-3.,3.)
    truth=np.eye(p.shape[-1])[h['y'][ids]]
    target=magnitude(x,truth-p)
    # A logit tilt for the confirmed class against its complement retains odds among other classes.
    gradient=residual@target[:,k]
    curvature=np.square(residual)@(p[:,k]*(1.-p[:,k]))
    rate=gradient/(REG+curvature)
    if rate*evidence[0,c,k]<=0.:rate=0.
    return dict(group=pack['group'],key=str(pack['keys'][c]),outcome=int(k),n=len(measure),
       slope=float(rate),levels=sorted(measure.tolist()),unit=float(unit),coef=coef.tolist(),
       history=digest(pack['refs']),period=evidence[:,c,k].tolist(),support=float(score),
       mean_square=float(np.mean((np.clip(rate*residual,-MAX_LOG,MAX_LOG))**2)))


def estimate(t,s,random=False):
    h,rows,start=collected(t,s,random)
    sides=periods(h['times'],h['end'],True)
    assert h['end'][sides[0]].max()<h['times'][sides[1]].min()
    winners={};null={};counts=Counter()
    for g,item in sorted(rows.items()):
        if len(item)<MIN:continue
        for pack in candidate(h,g,item,sides):
            scores,recurring=strength(h,pack,sides)
            counts[g]+=len(pack['keys'])
            null[g]=np.maximum(null.get(g,0.),recurring[:,1:].max((0,2)))
            k=int(np.argmax(recurring[:,0,:]))
            field,outcome=np.unravel_index(k,recurring[:,0,:].shape)
            strength_=recurring[field,0,outcome]
            if strength_<=winners.get(g,{}).get('support',0.):continue
            winners[g]=contract(h,pack,field,outcome,scores,strength_)
    global_null=np.maximum.reduce(list(null.values())) if null else np.zeros(SIMULATIONS)
    out=[]
    for group,item in sorted(winners.items()):
        for key,base in [('local',null[group]),('global',global_null)]:
            # Heuristic shrinkage using maxima under the time-shift controls, not a significance claim.
            item[key]=float(max(0.,1.-np.mean(base**2)/item['support']**2))
            item[key+'_tail']=float((1+(base>=item['support']).sum())/(1+len(base)))
        item['choices']=int(counts[group])
        out.append(item)
    return dict(task=t,until=int(max(h['end'])),before=int(start),n=len(h['ix']),
           fields=sum(counts.values()),pools=len(null),null90=float(np.quantile(global_null,.9)),rules=out)


def innovation(rule,x,xval):
    """The only observation is the scalar printed in the delivered passage."""
    levels=np.asarray(rule['levels'])
    lower=np.searchsorted(levels,xval,side='left')
    upper=np.searchsorted(levels,xval,side='right')
    # Same mid-rank convention as rankdata. Cap an out-of-range observation.
    q=np.clip((lower+upper+1.)/2.,1.,len(levels))/len(levels)
    r=(q-x@np.asarray(rule['coef']))/rule['unit']
    return np.clip(rule['slope']*np.clip(r,-3.,3.),-MAX_LOG,MAX_LOG)


def stamp(s):return AREA/s/'contracts.json'


def config(s):
    return dict(stage=s,parents=[sha(raw(p))for p in (*previous(s),s)],data=sha(SETUP),
          facts=[sha(LOCK),sha(extraction)],program=sha(Path(__file__)),simulations=SIMULATIONS,
          columns=sha(Path(value_unite.__file__)),split=FRACTION,block=BIN,minimum=MIN,seed=SEED,
          training=sha(Path(value_repeatable.__file__)),regularizer=REG,cap=MAX_LOG)


def run(s):
    tick=monotonic()
    dst=stamp(s);spec=config(s)
    if dst.is_file():
        assert read(dst)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    rows=[];rules={}
    for label,permuted in [('learn',False),('negative',True)]:
        rules[label]={}
        for t in TASKS:
            d=estimate(t,s,permuted)
            rules[label][t]=d
            if permuted:continue
            n=sum(r['global']>0. for r in d['rules'])
            print(utc(),s,t,d['fields'],d['pools'],n,'above shifted mean square')
            for r in d['rules']:
                rows.append(dict(task=t,**{k:v for k,v in r.items()if k not in ('levels','coef','history')},
                     null90=d['null90']))
    publish(dst,dict(spec=spec,content=rules,hash=digest(rules),fields=table(dst.parent/'rules.csv',rows),
                         utc=utc(),seconds=monotonic()-tick))


@lru_cache(3)
def records(s):
    x=read(stamp(s))
    assert x['spec']==config(s)and x['hash']==digest(x['content'])
    return x['content']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    for s in p.parse_args().stages:run(s)
