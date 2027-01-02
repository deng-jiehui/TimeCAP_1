"""Audit released forecasts against independently observed events and mature training residuals."""
from value_witnessmodel import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,price,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,
    ROOT,VAULT,BEFORE,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,EVENT_MIN,CLOSE_BY,DECLARED,aligned,note,model)
import value_witnessmodel,value_casebooks,value_casehistory,value_pairedask

OUTPUT=ROOT/'audit.json'


def auxiliary(z,p,c,h):
    ans=[]
    for j,key in enumerate(z['consequences']):
        keep=np.isfinite(p[TRAINED][:,:,j])&(z['due']>0)
        actual,who=np.nonzero(keep)
        assert (z['when'][actual,who]<z['time'][actual]).all()
        assert (p['through'][actual]<z['time'][actual]).all()
        assert (z['due'][actual,who]>z['time'][actual]).all()
        u=z['y'][actual,who,j]
        assert np.isin(u,(0,1)).all()
        w=1./np.bincount(actual)[actual]
        for key_ in AXES:
            prob=p[key_][actual,who,j]
            assert np.isfinite(prob).all()
            ans.append(dict(calendar=c,lag=h,event=j,statement=key,rows=len(u),
                days=len(np.unique(actual)),method=key_,
                rate=float(np.average(u,weights=w))if len(u)else None,
                brier=float(np.average((u-prob)**2,weights=w))if len(u)else None))
    return ans


def pool(block):
    mask=np.isfinite(block);counts=mask.sum(1)
    return np.where(counts,np.nansum(block,axis=1)/np.maximum(counts,1),np.nan)


def correlation(v,w):
    if len(v)<2 or np.ptp(v)==0 or np.ptp(w)==0:return None
    return float(np.corrcoef(v,w)[0,1])


def benchmark(t,h):
    z=combine(t);cal=calendar(t);s=catalog(cal,h);p=model(cal,h)
    c=z['p'].shape[-1]
    residual=np.eye(c)[z['y']]-z['p'].mean(0)
    out=[]
    for clock in (CLOSE_BY,DECLARED):
        a=aligned(t,z['ix'],h,clock)
        i=np.flatnonzero(a>=0);q=a[i]
        assert np.array_equal(s['time'][q],z['times'][i])
        assert (p['through'][q]<z['times'][i]).all()
        for kind in AXES:
            arr=pool(p[kind][q][:,scope(t)])
            for phase in (0,1):
                active=z['phase'][i]==phase
                for j in range(arr.shape[1]):
                    keep=active&np.isfinite(arr[:,j])
                    for y in range(c):
                        out.append(dict(task=t,lag=h,rule=clock,method=kind,phase=phase,event=j,target=y,
                                 sample=int((z['phase']==phase).sum()),available=int(keep.sum()),
                                 residual=correlation(arr[keep,j],residual[i[keep],y])))
    return out


def run():
    tic=monotonic()
    cfg=dict(program=sha(Path(__file__)),archives={c+str(h):sha(note(c,h))for c in PANEL for h in DELAY},
           setup=sha(SETUP),seed=SEED,seeds=list(SEEDS),selection=False)
    if not OUTPUT.exists():
        stats=[a for h in DELAY for c in PANEL for a in auxiliary(catalog(c,h),model(c,h),c,h)]
        diagnostic=[x for h in DELAY for t in TASKS if t in eligible()for x in benchmark(t,h)]
        publish(OUTPUT,dict(config=cfg,auxiliary=table(ROOT/'settled.csv',stats),
                diagnostic=table(ROOT/'residual.csv',diagnostic),utc=utc(),seconds=monotonic()-tic))
    a=read(OUTPUT);assert a['config']==cfg
    print(utc(),a['seconds'])


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
