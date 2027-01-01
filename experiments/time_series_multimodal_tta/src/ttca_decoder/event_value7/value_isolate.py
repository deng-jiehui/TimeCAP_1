"""Counterfactual replacements keep today's prior, calendar, publication, slot, equation and query fixed."""
from value_transfer import (SEED,SEEDS,TASKS,STAGES,OUT,Path,sha,read,publish,table,digest,Counter,np,
         monotonic,utc,lru_cache,ArgumentParser,training,adjust,settled,MIN,profile,TOL,CAP,logistic,cdf,
         design,combined,literal,features,store,effects,stamp)
from value_reroute import (TRIAL as PARENT,ROOT,DEPLOY,slot,topics,support,condition,posterior,
        strict,freeze,review_calibration,mark,result,pick,load,token,record_ids,newest,phases)
from value_data import DAY
from collections import defaultdict
import value_transfer,value_reroute

BASE=ROOT/'replacement'
TRIAL='isolate'
LAGS=(1,4,8)
DRAWS=16
COMPARISONS=('reference','missing','numbers','prior_shift','zero','past','matched','width')
CASES=(*COMPARISONS,*(f'draw{i}'for i in range(DRAWS)),*(f'lag{l}'for l in LAGS))


def link(t,s):
    if s=='fit':
        z,_,_,d,m=effects(t,s)
        return z,{**d,'family':m['family'],'domestic':m['domestic']}
    z,_,r=load(t,s)
    return z,r


def shown(z,r):
    index=combined();offers=[literal(index,uid)for uid in z['ids']]
    fields=[]
    for i,key,b,kind in zip(*(r[k]for k in ('i','key','body','source')),strict=True):
        values={}
        if kind=='temporal':values=features(key)
        if kind=='printed':values=index['facts'][offers[i][key,b]]['fields']
        fields.append(values)
    return fields


def mapping(z,rows,ix):
    by_source=defaultdict(list)
    for index,j in enumerate(ix):by_source[rows['issuer'][j]].append(index)
    n=len(ix)
    time=z['times'][rows['i'][ix]]
    positions={k:np.full(n,-1,int)for k in LAGS}
    for members in by_source.values():
        arr=np.asarray(members)
        order=np.lexsort((rows['key'][ix[arr]],rows['time'][ix[arr]],time[arr]))
        idx=arr[order]
        unique,rev=np.unique(time[idx],return_inverse=True)
        last=np.searchsorted(time[idx],unique,side='right')-1
        for lag in LAGS:
            ok=rev>=lag
            j=idx[ok]
            positions[lag][j]=idx[last[rev[ok]-lag]]
            assert np.all(time[positions[lag][j]]<time[j])
    return positions


def residuals(h,g,cols,now,inputs):
    # Recover the exact unclipped expected observation without relying on today's measurement values.
    rows=h['entries'][g]
    i=np.array([j for j,_ in rows])
    x=design([r for _,r in rows],cols)
    u=design(inputs,cols)
    values,active=cdf(x,u)
    w=1./np.bincount(i)[i]
    past=h['x'][i]
    correction=np.linalg.solve(past.T@(past*w[:,None])+np.eye(past.shape[1])*1.e-4,
                         past.T@(values[:len(i)]*w[:,None]))
    expected=now@correction
    return values[len(i):],active[len(i):],expected,values[:len(i)],active[:len(i)]


def cap(x):return x/np.maximum(1.,np.abs(x).max(-1,keepdims=True)/CAP)


def delta(body,shown_,expected,coef):
    return cap(np.where(shown_,(body-expected).clip(-3.,3.),0.)@coef)


def build(t,s):
    tic=monotonic()
    z,d=link(t,s)
    clock=z['times'].min()
    history=settled(t,s,int(clock))
    material=shown(z,d)
    output={k:np.zeros_like(d['domestic'])for k in CASES}
    comparable={k:np.zeros(len(d['i']),bool)for k in LAGS}
    residual=np.zeros_like(d['domestic'])
    rng=np.random.default_rng(SEED)
    for g in sorted(set(d['family'])-{''}):
        source=history['entries'].get(g,())
        if len(set(i for i,_ in source))<MIN:continue
        cols=sorted({k for _,v in source for k in v})
        if not cols:continue
        ix=np.flatnonzero(d['family']==g)
        live=adjust(z)[d['i'][ix]]
        fields=[material[j]for j in ix]
        p=profile(history,g,cols,live,fields)
        scale=np.sqrt(np.average((p['x']**2).sum(-1),weights=p['w']))
        if scale<TOL or len(np.unique(p['y']))<2:continue
        # Recover the coefficients for new placebo inputs. Check the frozen calibration on every archived row.
        beta=logistic(p['x']/scale,p['p'],p['y'],p['w'])/scale
        values,mask,expected,other,earlier=residuals(history,g,cols,live,fields)
        real=delta(values,mask,expected,beta)
        np.testing.assert_allclose(d['domestic'][ix],real,atol=2.e-9,rtol=1.e-7)
        residual[ix]=real
        zeros=np.zeros_like(values)
        output['reference'][ix]=delta(zeros,mask,expected,beta)
        output['missing'][ix]=delta(zeros,np.ones_like(mask),expected,beta)
        output['numbers'][ix]=delta(values,mask,zeros,beta)
        output['prior_shift'][ix]=delta(np.broadcast_to(np.average(other,axis=0,weights=p['w']),values.shape),
                                            mask,expected,beta)
        output['width'][ix]=np.abs(real)*np.sign(output['reference'][ix])
        # The reference draw is precommitted and independent of today's release. No future article can be sampled.
        for j in range(DRAWS):
            positions=rng.integers(0,len(other),len(ix))
            output[f'draw{j}'][ix]=delta(other[positions],earlier[positions],expected,beta)
        old=mapping(z,d,ix)
        for lag,positions in old.items():
            ok=positions>=0
            same=ix[ok];earlier_i=positions[ok]
            comparable[lag][same]=True
            output[f'lag{lag}'][same]=delta(values[earlier_i],mask[earlier_i],expected[ok],beta)
            if lag==1:
                output['past'][same]=real[earlier_i]
                output['matched'][same]=real[ok]
    np.testing.assert_allclose(residual,d['domestic'],atol=2.e-9,rtol=1.e-7)
    return dict(**output,**{'paired'+str(j):v for j,v in comparable.items()},body=d['body'],ids=z['ids'],
            i=d['i']),dict(task=t,phase=s,checked=len(residual),matched=int(comparable[1].sum()),
                           discrepancy=float(np.max(np.abs(residual-d['domestic']))),seconds=monotonic()-tic)


def note(t,s):return BASE/s/(t+'.json')


def spec(t,s):
    return dict(task=t,phase=s,seed=SEED,inputs=sha(stamp(s)if s=='fit'else token(t,s)),lag=list(LAGS),
         repetitions=DRAWS,code=sha(Path(__file__)),program=sha(Path(value_transfer.__file__)))


def prepare(t,s):
    f=note(t,s);p=f.with_suffix('.npz')
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        x,summary=build(t,s)
        publish(f,dict(spec=spec(t,s),output=store(p,x),summary=summary,utc=utc()))
    r=read(f)
    assert sha(p)==r['output']and r['spec']==spec(t,s)
    print(utc(),r['summary'])


@lru_cache(21)
def replacements(t,s):
    f=note(t,s);p=f.with_suffix('.npz')
    r=read(f)
    assert r['spec']==spec(t,s) and r['output']==sha(p)
    z,items=link(t,s)
    with np.load(p,allow_pickle=False)as fp:h=dict(fp)
    np.testing.assert_array_equal(h['ids'],z['ids'])
    np.testing.assert_array_equal(h['body'],items['body'])
    np.testing.assert_array_equal(h['i'],items['i'])
    return h


def replace(z,item,access,alternative):
    request=item['request'][0]
    i=np.arange(len(request))
    pos=access[i,request]
    obs=item['observed'][0]
    assert ((pos>=0)|~obs).all()
    shift=np.where(obs[:,None],alternative[pos],0.)
    p=condition(z['p'],shift,item['step'])
    change=dict(item,p=p,pred=posterior(z,p),step=item['step']*np.any(p!=z['p'],axis=-1))
    strict(z,change)
    return change


def suite(t,s):
    z,b,d=load(t,s)
    r=result(PARENT,t,s)
    h=replacements(t,s)
    out={tag:pick(r,tag)for tag in ('routine','agent','agent_matched_exact','auto','agent_mean','agent_headline')}
    for key in CASES:
        out[key]=replace(z,out['agent'],b['access'],h[key])
    for lag in LAGS:
        out['paired'+str(lag)]=replace(z,out['agent'],b['access'],d['domestic']*h['paired'+str(lag)][:,None])
    np.testing.assert_array_equal(out['zero']['p'],z['p'])
    return out


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=STAGES)
    a=p.parse_args()
    for s in a.stages:
        for t in TASKS:prepare(t,s)
        if s=='fit':continue
        cfg=dict(policy=sha(mark(PARENT,s)),replacement=[sha(note(t,s))for t in TASKS],seed=SEED)
        freeze(TRIAL,s,cfg,suite,restrict=False)
        if s=='cal':review_calibration(TRIAL)
