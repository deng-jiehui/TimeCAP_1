"""Learn directional translation and calibration of a population question on successive settled windows."""
from value_reachmenu import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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
from value_reachcontrast import PROFILE,EPS,projection,out,numerical,prices,catalog
from value_crosssearch import DEPTH
import value_reachcontrast
from value_reachwrite import GEN,CATALOG,KEY,ready
from value_issuemenu import (AUTO,TARGET,FULL,EVERY,FIXED,SAME_CUE,POSITIVE,WRONG,FIRST,CONTROL,LEVEL_A)
from value_issueread import DIRECTION,LEARNED,TYPES
from value_issuecost import (DAY_AUTO,FIX,SIMPLE,FREE,FORCE,FORCE_ALL,LEARNED_DAY,CAP,CAP_AUTO,
        PLAIN_READ,NO_PAY,exact)
import value_reachwrite,value_issuemenu,value_issueread,value_issuecost
from value_reachmenu import (STOCK,MENU,SLOTS,ADAPTED,TRIAL,QUERY,WILD,TOPIC_ONLY,FIRST_FOUND,
    GENERAL,ALL_PROVIDERS,PERMUTE,UNIT_SET,menus)
from value_issueread import vector
import value_reachmenu

PATH=STOCK/'evidence'
ASSETS=CACHE/'earned'
PREPARED=PATH/'complete.json'


def time_table(t,z,forms):
    d=archive(t);pos=aligned(t,z['ix'])
    i=pos[:,None]
    j=np.array([r['source']for r in forms])
    assert (pos>=0).all()
    np.testing.assert_equal(d['time'][pos],z['times'])
    found=d['first'][i,j];clock=d['when'][i,j]
    assert np.all(clock<z['times'][:,None])and (d['through'][pos]<z['times']).all()
    return dict(source=j,at=pos,seen=found,known=found.astype(int),
         bill=np.where(found,d['bill'][i,j],0),latest=np.where(found,np.maximum(clock,d['through'][i]),0))


def read_reports(t,z,forms,allow=None,version=TRAINED):
    assert version in (TRAINED,MISPAIRED)
    info=time_table(t,z,forms);mask=info['seen']
    if allow is not None:mask=mask&allow
    d=archive(t);i=info['at'];source=info['source']
    rows,ops=np.where(mask)
    # A single receipt may predict many probabilities. Access it once, only if ordered.
    tickets,rev=np.unique(np.column_stack([i[rows],source[ops]]),axis=0,return_inverse=True)
    q,j=tickets.T
    u=d[version][q,j].astype(float)-d[AVERAGE][q,j].astype(float)
    values,n=avg(u,1)
    w=np.array([item['weight']for item in forms])
    signal=np.full(mask.shape,np.nan);support=np.zeros(mask.shape,int)
    terms=w[ops]!=0.
    valid=np.all(~terms|(n[rev]>0),axis=1)
    score_=(w[ops]*np.nan_to_num(values[rev])).sum(1)
    signal[rows[valid],ops[valid]]=score_[valid]
    support[rows,ops]=(terms*n[rev]).sum(1)
    assert not np.any(np.isfinite(signal)&~mask)
    return info|dict(signal=signal,support=support,purchases=len(q))


def event(v,w):
    assert v.ndim==2 and w.ndim==2
    absent=(~np.isfinite(v)).astype(float)@(w!=0.).astype(float).T
    return np.where(absent==0,np.nan_to_num(v)@w.T,np.nan)


def bridge(p,y,q,event_,history,new,unit):
    n=len(y);valid=np.isfinite(event_)
    u=control(p,q[:0],np.nan_to_num(event_),valid)
    scale=np.sqrt(np.sum(u*u,axis=0)/np.maximum(1,valid.sum(0)))
    observed=np.concatenate([history,new]);good=np.isfinite(observed)
    x=control(p,q,np.nan_to_num(observed),good)
    pair=valid&good[:n]
    issued=np.where(pair,x[:n],0.)
    energy=(issued**2).sum(0)
    # Estimate how much predicted external movement is useful outside the existing prior.
    share=(issued*u).sum(0)/np.maximum(EPS,energy)
    reliable=(pair.sum(0)>=K)&(energy>EPS)&(scale>EPS)
    adoption=np.where(reliable,np.clip(share,0.,1.),0.)
    sd=np.maximum(scale,EPS)
    _,_,link=gradients(u/sd,p,y,unit,valid)
    strength=link*adoption/sd
    active=good[n:]&(strength>0)
    step=np.clip(x[n:]*strength,-MAXIMUM,MAXIMUM)
    shift_=step[:,:,None]*unit[None]
    assert not np.any(shift_[~active])and np.isfinite(shift_).all()
    return shift_,active


def solve(t,a,b,forms,h,x,kind):
    p=a['p'].mean(0);q=b['p'].mean(0);at=int(b['times'].min())
    assert a['end'].max()<at
    if kind==LEARNED:
        shift_,active=infer(p,a['y'],h,q,x)
    else:
        assert kind==DIRECTION
        settled,due=witnesses(t,a['ix'],at)
        assert due.max()<at
        v,_=avg(settled,1)
        w=np.array([r['weight']for r in forms])
        shift_,active=bridge(p,a['y'],q,event(v,w),h,x,vector(forms,p.shape[1]))
    assert not np.any(~np.isfinite(x)&active)
    return shift_,active


def ordered(t,z,forms,x,kind):
    logs=[]
    for before,j in batches(z):
        if z['phase'][j[0]]==0:continue
        a,b=subset_(z,before),subset_(z,j)
        at=int(a['end'].max());assert max(at,menus()[t]['end'])<b['times'].min()
        shift_,hit=solve(t,a,b,forms,x[before],x[j],kind)
        logs.append(pay(b,shift_)|dict(shift=shift_,hit=hit,through=np.full(len(j),at),ids=b['ids'],index=j))
    h={k:np.concatenate([v[k]for v in logs])for k in logs[0]}
    y=subset_(z,h['index'])
    np.testing.assert_equal(y['ids'],prior(t,TRAIN)['ids'])
    assert (h['through']<y['times']).all()and y['end'].max()<prior(t,CLOSE)['times'].min()
    d=accepted(y,h)
    return dict(gain=d['gain'],delta=d['delta'],active=d['active'],found=h['hit'],changed=d['changed'],
          scale=amounts(h),cal=h['p'],end=y['end'],through=h['through'])


def supplement(t):
    z=combine(t);forms=menus()[t]['form']
    x=read_reports(t,z,forms)['signal']
    d=dict(ix=z['ix'],signal=x)
    for k in TYPES:
        log=ordered(t,z,forms,x,k)
        d.update({k+'_'+name:v for name,v in log.items()})
    return d


def spec():
    return dict(code=sha(Path(__file__)),program=sha(MENU),model=list(TYPES),seed=SEED,seeds=list(SEEDS),
        max_shift=MAXIMUM,minimum=ENOUGH,ridge=value_topicprobe.RIDGE,observed=sha(PLANS),size=K,
        dependencies=[sha(Path(m.__file__))for m in (value_reachmenu,value_reach,value_crossforecast,
                      value_issueread,value_actionloss,value_topicprobe)])


def datafile(t):return ASSETS/(t+'.npz')


@lru_cache(1)
def build():
    tic=monotonic();cfg=spec()
    if not PREPARED.exists():
        assert not (OUT/'frozen.json').exists()
        ASSETS.mkdir(mode=0o700,parents=True,exist_ok=True)
        results=[];files={}
        for t,g in menus().items():
            info=PATH/(t+'.json');p=datafile(t)
            if not info.exists():
                data_=supplement(t);values=data_['signal']
                logs=[]
                for kind in TYPES:
                    h={k[len(kind)+1:]:v for k,v in data_.items()if k.startswith(kind+'_')}
                    positive=(h['gain'].sum(0)>PREMIUM)&(h['active'].sum(0)>=ENOUGH)&(h['delta'].sum(0)>=-TOL)
                    for name,opts in g['options'].items():
                        logs.append(dict(task=t,reader=kind,arm=name,unique=len(opts),
                            seen=int(np.isfinite(values[:,opts]).any(1).sum()),qualified=int(positive[opts].sum())))
                write_file(p,data_)
                publish(info,dict(cfg=cfg,file=sha(p),rows=logs))
            d=read(info);assert d['cfg']==cfg and d['file']==sha(p)
            files[t]=sha(info);results.extend(d['rows'])
            print(utc(),t,[(r['arm'],r['qualified'])for r in d['rows']if r['reader']==DIRECTION
                 and r['arm']in (BOTH,FULL,AUTO,WILD)],round(monotonic()-tic,2),flush=True)
        publish(PREPARED,dict(cfg=cfg,files=files,table=table(PREPARED.with_suffix('.csv'),results),
                seconds=monotonic()-tic,utc=utc()))
    a=read(PREPARED)
    assert a['cfg']==cfg and a['table']==sha(PREPARED.with_suffix('.csv'))
    return a


@lru_cache(6)
def training_data(t):
    f=PATH/(t+'.json')
    assert sha(f)==build()['files'][t]and read(f)['file']==sha(datafile(t))
    with np.load(datafile(t),allow_pickle=False)as d:g=dict(d)
    np.testing.assert_equal(g['ix'],combine(t)['ix'])
    return g


def ledger(t,kind=DIRECTION):
    pre=kind+'_'
    return {k[len(pre):]:v for k,v in training_data(t).items()if k.startswith(pre)}


if __name__=='__main__':
    ArgumentParser().parse_args();print(utc(),build()['seconds'])
