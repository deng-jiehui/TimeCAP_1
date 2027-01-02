"""Time-matched two-source retrieval panel. Offline availability rules are independent of the queries."""
from value_witnesssync import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,H,MINUTE,write_file,
    SPEC,WEATHER,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,aligned,stop,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,
    note,model,query,statements,order,combinations,permutations,pair,infer,trial_readings,evaluate_actions,ask_price,
    weights,value,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,BOTH,reserve_force,TOP,probe,seen,
    history,features,path,feed,numeric,sync,expit)
from value_casebook import CONTRACT,frequency
import value_witnessmodel,value_witnesssync,value_witnessask,value_actionloss,value_casereturn
import value_casebooks,value_casequestions,value_incrementask,value_casebook,value_countertest,value_trials

ROOT=OUT/'paired_sources'
VAULT=CACHE/'paired_sources'
MONITORS=ROOT/'monitor'
WINDOWS=(EARLY,TRAIN,CLOSE,'review')
PAIRS=2
MIN_ENTITY=PAIRS


def shared(available,eligible,hours):
    """Use the common minutes of available sources. Drop sparsest first if reader support is violated."""
    who=np.flatnonzero(eligible)
    assert not (available&~hours).any()
    result_=np.zeros(len(eligible),bool)
    while len(who)>=MIN_ENTITY:
        axis=sync(available[who,None,:],hours,np.ones((len(who),1),bool))[0]
        if axis.any():
            result_[who]=True
            return result_,axis
        who=np.delete(who,available[who].sum(1).argmin())
    return result_,np.zeros_like(hours)


def common(c,z):
    n,m=z['when'].shape
    assert PANEL[c]==EXCHANGE
    d=feed()
    active=np.zeros((n,m),bool);axis=np.zeros_like(d['hours'])
    for ix in range(n):
        active[ix],axis[ix]=shared(d['available'][ix],z['when'][ix]>0,d['hours'][ix])
    charge=active*axis.sum(1)[:,None]
    latest=np.where(axis,d['stamp']+value_witnesssync.LAG,0).max(1)
    assert np.all(latest<z['time'])
    changed=active&np.any(axis[:,None,:]!=d['available'],axis=2)
    # Data availability, time tags and panel membership are checked before any new probabilities.
    values={k:model(c)[k].copy()for k in AXES}
    with np.load(path(c,0),allow_pickle=False)as f:
        starts=sorted(int(v.split('_')[-1])for v in f.files if v.startswith(TRAINED+'_'))
        for s,b in zip(starts,starts[1:]+[n]):
            i,e=np.nonzero(changed[s:b]);i=i+s
            if not len(i):continue
            a,q=history(z,z['time'][s]).T
            x=numeric(d,z,i,e,axis[i])
            assert np.isfinite(x).any(1).all()
            assert np.all(z['due'][a,q]<z['time'][i].min())
            _,vec,_=features(z['x'][a,q],x,m,q,e,a)
            for name in (TRAINED,MISPAIRED):
                r=expit(vec@f[name+'_'+str(s)])
                values[name][i,e]=np.where(np.isfinite(values[name][i,e]),r,np.nan)
    return values,active,charge,changed,axis


def panel(c):
    z=catalog(c);t=monotonic();old=model(c)
    if PANEL[c]==EXCHANGE:values,active,charge,changed,axis=common(c,z)
    else:
        active=z['when']>0;changed=np.zeros_like(active);charge=z['bill']
        axis=np.empty((len(active),0),bool)
        values={k:old[k]for k in AXES}
    # A search can see the list of published identifiers. It cannot read scores until requested.
    for k in AXES:values[k]=np.where(active[:,:,None],values[k],np.nan)
    support=np.isfinite(values[TRAINED])
    assert all(np.array_equal(np.isfinite(values[k]),support)for k in AXES)
    assert np.array_equal(charge>0,active)
    same=charge.max(1)
    assert np.all((charge==0)|(charge==same[:,None]))
    phase=np.full(len(active),'',dtype='U12')
    metadata=[]
    for key in WINDOWS:
        times=np.unique(np.concatenate([data(item)['times'][data(item)['stage']==key]for item in TASKS
               if calendar(item)==c]))
        use=np.isin(z['time'],times);phase[use]=key
        metadata.append(dict(service=c,section=key,days=int(use.sum()),visible=int(active[use].sum()),
              changed=int(changed[use].sum()),resolutions=int(support[use].sum()),
              periods=int(charge[use].sum()),sufficient=int((active[use].sum(1)>=PAIRS).sum())))
    return dict(**values,active=active,charge=charge,updates=changed,slots=np.packbits(axis,axis=1),
           size=int(axis.shape[1]),when=np.where(active,z['when'],0),through=old['through']),metadata


def marker(c):return MONITORS/(c+'.json')
def asset(c):return VAULT/(c+'.npz')


def spec(c):
    return dict(code=sha(Path(__file__)),service=c,frozen=sha(note(c,0)),seed=SEED,seeds=list(SEEDS),
         size=PAIRS,minimum=MIN_ENTITY,base=sha(SETUP),parents=[sha(Path(m.__file__))for m in
                 (value_witnessmodel,value_witnesssync,value_casebooks)])


def generate(c):
    cfg=spec(c);f=marker(c);t=monotonic()
    if not f.exists():
        a,rows=panel(c)
        write_file(asset(c),a)
        publish(f,dict(config=cfg,rows=rows,file=sha(asset(c)),utc=utc(),seconds=monotonic()-t))
    d=read(f);assert d['config']==cfg and d['file']==sha(asset(c))
    print(utc(),c,round(d['seconds'],2),[(r['section'],r['sufficient'])for r in d['rows']],flush=True)


@lru_cache(3)
def monitor(c):
    h=read(marker(c))
    assert h['config']==spec(c) and h['file']==sha(asset(c))
    with np.load(asset(c),allow_pickle=False)as z:return dict(z)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--service',choices=tuple(PANEL),nargs='+',default=list(PANEL))
    a=p.parse_args()
    for c in a.service:generate(c)
