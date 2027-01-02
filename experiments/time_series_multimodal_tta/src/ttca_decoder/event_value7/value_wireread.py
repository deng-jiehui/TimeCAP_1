"""Account for what is already known before buying and using an additional report."""
from value_crosscredit import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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

from value_pricewire import BASE,ARCHIVE,START as LISTED,NEW,listings,indices,build
from value_assimilate import MIN,RIDGE as PENALTY,EPS
from value_actionloss import infer,REGULARIZATION
from value_crossproposal import intro
from value_crossconfirm import STATS,SCHEME,EXTRA
import value_pricewire,value_assimilate,value_actionloss,value_topiccredit

from value_wirelearn import (LEDGER,learn,memory,first_left,screen,name,groups,auto)
import value_wirelearn,value_crossproposal

from value_wireask import (TOPICS,FOLLOW,STEP,topics,vectors,find,texts)
import value_wireask

from value_wiremenu import (TRIAL,MENU,AUTO,TARGET,QUERY,WIDE,SINGLE,FIRST_ONLY,EARLIER,PEER,CPI,
             REPLACE,EACH,LEARNED,menus)
import value_wiremenu,value_topicvalue

HIST=BASE/'training'
PREPARED=HIST/'closed.json'
FILES=ARCHIVE/'training'


def extra(scores,valid,j,k,n):
    # Fit a separate conditional mean on the past only. A constant or repeated answer has zero information.
    observed=valid[:,j]&valid[:,k]
    support=observed[:n].sum(0)
    i,a=(scores[:,col]*observed for col in (j,k))
    def center(x):
        return (x-x[:n].sum(0)/np.maximum(1,support))*observed
    u,v=map(center,(i,a))
    beta=(u[:n]*v[:n]).sum(0)/np.maximum(EPS,(u[:n]**2).sum(0))
    surprise=v-u*beta
    good=(support>=K)&((surprise[:n]**2).sum(0)>EPS)
    live=observed&good
    return np.where(live,surprise.clip(-2.,2.),0.),live


def effect(train,y,x):
    return fit_step(train,x,y)


def bound(x):
    a=np.max(abs(x),axis=-1,keepdims=True)
    return x/np.maximum(1.,a/MAXIMUM)


def adjust(history,current,y,p,q,forms):
    assert len(history)==len(y)==len(p) and len(current)==len(q)
    n=len(p);k=p.shape[1];x,ok=normal(history,current)
    score=control(p,q,x,ok)
    first,second=forms.T;multi=second>=0
    coef=effect(p,y,score[:n])
    singles=bound(shift(score[n:],coef))
    delta=singles[:,first];hit=ok[n:,first]
    if multi.any():
        # Gram-Schmidt innovation after the first measurement. It is on the original scale of
        # rank-normalized residuals. An unavailable second request is adjudicated separately.
        raw,live=extra(score,ok,first[multi],second[multi],n)
        add=effect(p,y,raw[:n])
        update=shift(raw[n:],add)
        hit[:,multi]=live[n:]
        delta[:,multi]=np.where(live[n:,:,None],bound(delta[:,multi]+update),0.)
    assert delta.shape==(len(q),len(forms),k)and not np.any(delta[~hit])
    assert np.max(abs(delta),initial=0.)<=MAXIMUM+TOL
    return delta,hit


def scores(t,z):
    items=menus()[t];forms=np.asarray(items['forms'],int)
    order=indices(t,z)
    values=listings(t)['x'][order]
    # Pricing labels are in the later fit period. Old proposal similarities never see them.
    panel_=[]
    for before,j in batches(z):
        if z['phase'][j[0]]!=1:continue
        a,b=subset_(z,before),subset_(z,j)
        at=int(a['end'].max())
        assert max(at,items['through'])<b['times'].min()
        x,hit=adjust(values[before],values[j],a['y'],a['p'].mean(0),b['p'].mean(0),forms)
        panel_.append(pay(b,x)|dict(shift=x,hit=hit,through=np.full(len(j),at),ids=b['ids'],index=j))
    h={k:np.concatenate([r[k]for r in panel_])for k in panel_[0]}
    y=subset_(z,h['index'])
    np.testing.assert_equal(y['ids'],prior(t,TRAIN)['ids'])
    assert (h['through']<y['times']).all()and y['end'].max()<prior(t,CLOSE)['times'].min()
    d=accepted(y,h)
    return dict(gain=d['gain'],delta=d['delta'],active=d['active'],changed=d['changed'],
           fitted=amounts(h),cal=h['p'],sign=h['sign'],hit=h['hit'],observed=h['active'],
           through=h['through'],ids=h['ids'],end=y['end'],times=y['times'],index=h['index'])


def path(t):return FILES/(t+'.npz')


def spec():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),programme=sha(MENU),price_min=ENOUGH,
        regularization=PENALTY,support=K,maximum=MAXIMUM,tol=TOL,minimum=MIN,
        dependencies=[sha(Path(m.__file__))for m in (value_assimilate,value_actionloss,value_topicvalue,
            value_wirelearn,value_wiremenu,value_pricewire)])


@lru_cache(1)
def replay():
    tic=monotonic();cfg=spec()
    if not PREPARED.exists():
        assert not (OUT/'frozen.json').exists()
        results=[];files={}
        for t,v in menus().items():
            f=HIST/(t+'.json');p=path(t)
            if not f.exists():
                d=scores(t,combine(t))
                positive=(d['gain'].sum(0)>PREMIUM)&(d['active'].sum(0)>=ENOUGH)&(d['delta'].sum(0)>=-TOL)
                write_file(p,d)
                rows=[]
                for arm,cols in v['options'].items():
                    ids=np.asarray(cols,int)
                    j=[x for x in ids if v['forms'][x][1]>=0]
                    rows.append(dict(task=t,arm=arm,considered=len(ids),qualified=int(positive[ids].sum()),
                       followups=len(j),qualified_pairs=int(positive[j].sum()),
                       changed=int(d['changed'][:,ids].any(1).sum())))
                publish(f,dict(cfg=cfg,file=sha(p),rows=rows))
            a=read(f)
            assert a['cfg']==cfg and a['file']==sha(p)
            files[t]=sha(f);results.extend(a['rows'])
            print(utc(),t,[(r['arm'],r['qualified'],r['qualified_pairs'])for r in a['rows']
                    if r['arm']in (BOTH,AUTO,WIDE,CPI)],round(monotonic()-tic,2),flush=True)
        publish(PREPARED,dict(cfg=cfg,files=files,table=table(PREPARED.with_suffix('.csv'),results),
               seconds=monotonic()-tic,utc=utc()))
    u=read(PREPARED)
    assert cfg==u['cfg']and u['table']==sha(PREPARED.with_suffix('.csv'))
    return u


@lru_cache(6)
def ledger(t):
    f=HIST/(t+'.json');p=path(t)
    assert sha(f)==replay()['files'][t]and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as d:return dict(d)


if __name__=='__main__':
    ArgumentParser().parse_args();print(utc(),replay()['seconds'])
