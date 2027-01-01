"""Read a hypothesis only after retrieval. Estimate its direction on settled examples from before the cutoff."""
from value_crossindex import (SEED,SEEDS,DAY,AREA,MIN,TASKS,STAGES,Path,OUT,read,utc,publish,save_npz,table,
      sha,digest,np,lru_cache,ArgumentParser,monotonic,history,limit,controls,state,training,posterior,
      sheets,data,WORDS,frequency,CONTRACT,defaultdict,Counter,SPEC,vote,stats,MOMENTS,shape,EPS,eligible,
      current,reach,previous,role,moved,brier,GUIDANCE,SPC,VX,PUBLIC,QUOTE,WEATHER,ROOT,BOOK,ASK,MEASURE,
      VARIANTS,TYPES,cases,token,cfg,decode,evaluate,lessons_,syntax,heading,responses,aliases,similarity,
      DEST,ROUTES,AUTO,manual,labels)
from value_spectra import (normal,center,load as report,BOUND,mark as original,settle,METHODS as EVIDENCE)
from value_waves import load as wave,mark as archive
from value_wavegain import answer as direct,READS
from value_backcast import delivery,strict,absent,freeze,review_calibration
from value_trials import pick,result,mark as snapshot
import value_crossindex,value_spectra,value_wavegain,value_warrant,value_formula

DIRECTORY=ROOT/'heard'
RIDGE=8.
FORM=('joint','sign','exception','reversed','unrestricted','automatic','uncentered')
MODES=(*FORM,*EVIDENCE,'daily','hourly','extremes','joint_issues')
SUBSETS=STAGES[1:]


def fields(d,ix):
    return dict(x={k:d['x'][ix,:,c]for c,k in enumerate(d['fields'])},inside=d['inside'][ix])


def probe(d,ix,raw):
    src=fields(d,ix)
    status,x=evaluate(src,raw)
    if x is None:return status,None
    assert len(x)==len(ix)and not np.isinf(x).any()
    return 'accepted',x


def auto(t,d,j,pair,ix):
    choices=lessons_()[t]['cases'][pair]['matched'][j]
    assert choices['key']==d['key']and choices['fields']==d['fields']
    if not choices['contrasts']:return 'unsupported',None
    r=choices['contrasts'][0]
    q=shape(d['x'][ix]).reshape(len(ix),-1)[:,r['column']]
    return 'accepted',np.sign(r['effect'])*q


def teach(h,z,a,b,values):
    p=h['p'];n=len(p)
    v,active=normal(values[:n],values[n:])
    residual=center(v,h['context'],controls(z),active)
    exposure=p[:,b]+p[:,a]
    belief=p[:,b]/exposure.clip(EPS)
    include=(h['y']==a)|(h['y']==b)
    y=(h['y']==b).astype(float)
    def slope(x):
        grad=x[:n].T@((y-belief)*include)
        den=(x[:n]**2).T@(belief*(1.-belief)*include)
        return grad/(den+RIDGE)
    weight=slope(residual)
    # Compare the agent's proposed sign, the empirically unrestricted fit and a direction reversal.
    unrestricted=weight*residual[n:]
    positive=weight.clip(min=0.)*residual[n:]
    negative=weight.clip(max=0.)*residual[n:]
    direct=slope(v).clip(min=0.)*v[n:]
    support=active[n:]
    def merge(x,idx):
        w=support[:,idx]
        return (x[:,idx]*w).sum(-1)/np.maximum(1,w.sum(-1))
    out=np.stack([merge(positive,[0,1]),positive[:,0],positive[:,1],merge(negative,[0,1]),
       merge(unrestricted,[0,1]),unrestricted[:,2],merge(direct,[0,1])])
    out=np.clip(out,-BOUND,BOUND)
    assert np.all(np.isfinite(out))
    return out,dict(earlier=active[:n].sum(0),slope=weight,live=support)


def assess(t,s,h,z,d,j,pairs):
    ix=np.r_[h['ix'],z['ix']];n=len(h['ix']);groups=d['key'][0]
    rows=[];values=np.zeros((len(FORM),len(z['ix'])))
    for a,b in cases(t):
        key=token(a,b);use=pairs==key
        text=responses('measure')[t][key+':'+groups]
        probes=[probe(d,ix,text[k])for k in TYPES]+[auto(t,d,j,key,ix)]
        x=np.column_stack([u if u is not None else np.full(len(ix),np.nan)for _,u in probes])
        update,stats_=teach(h,z,a,b,x)
        values[:,use]=update[:,use]
        for k,kind in enumerate((*TYPES,'automatic')):
            status=probes[k][0]
            rows.append(dict(task=t,stage=s,doc=j,family=groups,pair=key,kind=kind,proposal=text.get(kind,''),
                parser=status,earlier=int(stats_['earlier'][k]),active=int(stats_['live'][use,k].sum()),
                total=int(use.sum()),issued=int(np.sum(use&(d['time'][z['ix']]>0))),
                slope=float(stats_['slope'][k])))
    return rows,values


def pair_delta(a,b,k,values):
    return .5*values[...,None]*(np.eye(k)[b]-np.eye(k)[a])


def calculate(t,s):
    h,z=history(t,s);a,b=current(z);k=z['p'].shape[-1]
    tokens=np.array([token(*p)for p in zip(a,b,strict=True)])
    out=dict(ids=z['ids'],ix=z['ix'],pair=tokens)
    rows=[];mat=[]
    for j,d in enumerate(sheets(t)):
        r,arr=assess(t,s,h,z,d,j,tokens)
        assert not np.any(arr[:,d['time'][z['ix']]==0])
        rows+=r;mat.append(arr)
    out['score']=np.stack(mat,axis=2)
    return out,rows,dict(n=len(a),size=len(h['ix']),latest=int(h['end'].max()),first=int(z['times'].min()),
                    history=digest(h['ids'].tolist()))


def mark(s):return DIRECTORY/s/'complete.json'


def config(s):
    return dict(code=sha(Path(__file__)),prior=sha(BOOK),index=sha(DEST),reader=sha(MEASURE),
       reports=sha(original(s)),waves=sha(archive(s)),roles=list(MODES),l2=RIDGE,cap=BOUND,
       seeds=list(SEEDS),seed=SEED,stage=s,helpers=[sha(Path(m.__file__))for m in
            (value_crossindex,value_spectra,value_wavegain,value_warrant,value_formula)])


def build(s):
    f=mark(s);tic=monotonic();spec=config(s)
    if f.is_file():
        for t in TASKS:load(t,s)
        return
    assert not (OUT/'frozen.json').is_file()
    notes=[];files={}
    for t in TASKS:
        p=f.parent/(t+'.npz');q=p.with_suffix('.json')
        if not q.is_file():
            start=monotonic()
            v,rows,item=calculate(t,s)
            if p.exists():
                with np.load(p,allow_pickle=False)as src:
                    for k,u in v.items():np.testing.assert_array_equal(src[k],u)
            else:save_npz(p,**v)
            publish(q,dict(cfg=spec,info=item,rows=rows,data=sha(p),seconds=monotonic()-start,utc=utc()))
        d=read(q);assert d['cfg']==spec and d['data']==sha(p)
        files[t]=sha(q);notes+=d['rows']
    publish(f,dict(cfg=spec,files=files,detail=table(f.with_suffix('.csv'),notes),
       seconds=monotonic()-tic,utc=utc()))
    print(utc(),s,len(notes),round(monotonic()-tic,1))


@lru_cache(21)
def load(t,s):
    f=mark(s);p=f.parent/(t+'.npz');q=p.with_suffix('.json')
    r=read(f);d=read(q)
    assert r['cfg']==d['cfg']==config(s)and r['files'][t]==sha(q)and d['data']==sha(p)
    assert d['info']['latest']<d['info']['first']==limit(t,s)
    z,info=report(t,s);w,m=wave(t,s)
    with np.load(p,allow_pickle=False)as src:v=dict(src)
    for k in ('ix','ids'):
        np.testing.assert_array_equal(z[k],w[k]);np.testing.assert_array_equal(z[k],v[k])
    a,b=current(z)
    np.testing.assert_array_equal(v['pair'],[token(*p)for p in zip(a,b,strict=True)])
    assert [d['key']for d in m]==[d['key']for d in info]
    proposed=pair_delta(a[:,None],b[:,None],z['p'].shape[-1],v['score'])
    signals=np.stack([d['delta'][:,:,0]for d in info],axis=2)
    versions=[np.stack([direct(d,style,mode,1.).mean(0)for d in m],axis=1)
              for style,mode in [('report','all'),('rms','all'),('rms','rare')]]
    # Joint is an equal combination of a full-article likelihood and a learned directed proposal.
    values=np.concatenate([proposed,signals,np.stack(versions),.5*(proposed[:1]+signals[:1])],axis=0)
    assert values.shape[0]==len(MODES)
    observed=np.stack([d['observed']for d in info],axis=1)
    assert not np.any(values[:,~observed]) and np.max(np.ptp(values,axis=-1))<=BOUND+EPS
    return z,dict(score=values,observed=observed,pair=v['pair'],groups=[d['key'][0]for d in info])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',nargs='+',choices=STAGES)
    for s in p.parse_args().stage:build(s)
