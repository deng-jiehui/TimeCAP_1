"""Contrast two searches on a common event survey, then test reports against past residual facts."""
from value_reachask import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BULLETIN,LIVE,SERIES,PANEL,scope,calendar,
    TRAINED,MISPAIRED,AVERAGE,AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,
    estimates,inputs,regions,SPEC,combine,prior,TRAIN,EARLY,CLOSE,batches,subset_,possible,
    pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,
    freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,
    storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,
    prepare,question,fixed,LEVELS,FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,
    control,normal,shift,fit_step,initial,ROUTES,OBSERVED,query,canon,order,SUMMARY,run,credit,witnesses)
import value_crosscredit,value_casequestions,value_gaugeask
from value_crossproposal import display
from value_topiccredit import split_times
from value_issuelexicon import stable
from value_soloarchive import weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,unique_int
from value_crossoptions import bids
import value_crossforecast,value_crossproposal,value_issuelexicon,value_soloarchive
from value_reach import SCOPE,CACHE,PLANS,prepare_history,memory,avg,features,association,score
from value_crossproposal import intro,TOPICS as OLD,interpreted
from value_funnelask import descriptions,group
from value_crossproposal import code,cleanse
from value_crossconfirm import STATS,SCHEME,EXTRA
import value_reach,value_funnelask,value_crossconfirm
from value_reachask import TOPICS,TAG,topics,statements,vectors
from value_topicprobe import gradients
from value_actionloss import infer
import value_reachask,value_topicprobe,value_actionloss

PROFILE=SCOPE/'survey.json'
UNITS='single'
MIXED='combined'
EPS=1.e-10


def out(v):
    norms=np.sum(np.abs(v))
    if norms<=EPS:return np.zeros_like(v,float)
    return np.asarray(v,float)/norms


def similarities(t,query_,vec):
    q=vec[signature(query(query_,1))].astype(float)
    d=np.stack([vec[signature(x)]for x in statements(t)])
    u=d@q
    assert np.isfinite(u).all()
    return u


def terms(t,first,second,allowed):
    if not first or not second or not allowed.any():return np.zeros(len(allowed))
    vec=vectors()
    raw=similarities(t,first,vec)-similarities(t,second,vec)
    # A word that is more similar to every label is not discriminative.
    return out(np.where(allowed,raw-raw[allowed].mean(),0.))


def numerical(c,allowed,rank):
    strong=stable(c)*np.sign(c[0])
    midpoint=c.mean(0)
    best=np.where(allowed,np.where(strong!=0.,strong,midpoint),0.)
    valid=np.flatnonzero(best)
    if len(valid)<2:return np.zeros(len(allowed))
    perm=valid[np.lexsort((valid,-np.abs(midpoint[valid]),-np.abs(strong[valid])))]
    order=[j for j in (1,2,len(perm))]
    chosen=perm[:order[rank%len(order)]]
    w=np.zeros(len(allowed));w[chosen]=best[chosen]
    return out(w)


def projection(v,weight):
    w=np.asarray(weight)
    assert w.ndim==1 and v.shape[-1]==len(w)
    if not w.any():return np.full(v.shape[:-1],np.nan)
    ix=w!=0.
    # Require every requested measurement. Never re-scale on the basis of missing receipts.
    return v[...,ix]@w[ix]


def prices(h,w):
    v=projection(h['early'],w)[:,None]
    x=projection(h['issued'],w)
    a,b=h['cols']
    assert h['end'][a].max()<h['time'][b].min()
    # Use only outcomes publicly settled before the second interval to regress on the prior.
    fit=a&(h['when']<h['time'][b].min())
    before,after=h['prob'][fit],h['prob'][b]
    assert fit.sum()>0 and b.sum()>0
    def adjust(raw):
        matrix=np.concatenate([raw[fit],raw[b]])
        return control(before,after,np.nan_to_num(matrix),np.isfinite(matrix))[fit.sum():]
    delta=adjust(v);signal=adjust(x)
    old_pair=np.isfinite(v[fit])&np.isfinite(x[fit])
    good=np.isfinite(v[b])&np.isfinite(x[b])
    active=(old_pair.sum(0)>=K)&(good.sum(0)>=K)
    # Paired reduction in squared error versus the background conditional mean.
    gain=np.where(good,delta**2-(signal-delta)**2,0.)
    return active,good.sum(0),gain.sum(0)/len(gain)


def names(t,w):
    labels=archive(t)['events']
    return ' / '.join(('%+.3f '%w[j])+labels[j]for j in np.argsort(-np.abs(w))if w[j])


def proposals(t,rows):
    h=memory(t);available=np.any(h['n']>=K,axis=0)
    values={(r['a'],r['b'],r['aim'],r['arm']):r for r in rows if r['t']==t}
    for i,r in plan(t).items():
        a,b,aim=r['a'],r['b'],r['aim']
        for label in (*LEVELS,STATS):
            if label==STATS:
                w=numerical(h['corr'][:,:,a,b],available,aim)
                for_=names(t,np.maximum(w,0.));against=names(t,np.minimum(w,0.))
                why='statistical'
            else:
                yes=values[a,b,aim,label];no=values[b,a,aim,label]
                for_,against=yes['topic'],no['topic']
                w=terms(t,for_,against,available)
                why='ok'if w.any()else 'empty'if not for_ or not against else 'tied'
            u,n,g=prices(h,w)
            assert not u.any()or w.any()
            yield dict(t=t,slot=int(i),arm=label,**r,for_=for_,against=against,topic=names(t,w),
                weight=w.tolist(),status=why,valid=u.tolist(),dates=n.tolist(),gain=g.tolist())


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),topic=sha(TOPICS),
       vector=sha(META/(TAG+'.json')),archive=sha(PLANS),minimum=K,epsilon=EPS,
       code_hashes=[sha(Path(m.__file__))for m in (value_reach,value_reachask,value_actionloss,value_issuelexicon)])


@lru_cache(1)
def catalog():
    tic=monotonic();cfg=spec()
    if not PROFILE.exists():
        assert not (OUT/'frozen.json').exists()
        raw=topics();result=[r for t in TASKS if t in eligible()for r in proposals(t,raw)]
        publish(PROFILE,dict(cfg=cfg,rows=result,key=digest(result),utc=utc(),seconds=monotonic()-tic,
            table=table(PROFILE.with_suffix('.csv'),result)))
    a=read(PROFILE)
    assert cfg==a['cfg']and a['table']==sha(PROFILE.with_suffix('.csv'))and a['key']==digest(a['rows'])
    return a['rows']


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),Counter((r['arm'],r['status'],any(r['valid']))for r in catalog()))
