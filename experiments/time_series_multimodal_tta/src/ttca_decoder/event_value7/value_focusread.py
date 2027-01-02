"""Fit only unseen questions and attach them after the original immutable ledger."""
from value_refocus import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,combine,prior,eligible,TRAIN,EARLY,CLOSE,PRIMARY,PRIOR,
    REDACT,ALWAYS,starting,strict,mark,freeze,review_calibration,evaluate,reserve,result,pick,
    SCOPE,CACHE,PLANS,PROFILE,CATALOG,TOPIC,TEXT,KEY,META,SCHEME,EXTRA,TAG,memory,archive,ready,
    vectors,prices,out,plan,DEPTH,LEVELS,BOTH,NEITHER,NO_TOPIC,NO_WORD,
    SHUFFLED,FLIPPED,CONTROL,LEVEL_A,WRONG,FIRST,ADAPTED,FIXED,SAME_CUE,QUERY,AUTO,
    TARGET,FULL,EVERY,WILD,TOPIC_ONLY,FIRST_FOUND,GENERAL,ALL_PROVIDERS,PERMUTE,UNIT_SET,
    DIRECTION,LEARNED,TYPES,DAY_AUTO,FIX,SIMPLE,FREE,FORCE,FORCE_ALL,LEARNED_DAY,CAP,CAP_AUTO,
    PLAIN_READ,NO_PAY,exact,MISSED,PREVIOUS,bids,possible,unique_int,reserve_force,time_table,read_reports,
    solve,method,serve,MAXIMUM,TOL,ENOUGH,PREMIUM,K,EPS)
from value_reachcontrast import similarities
from value_reachmenu import identity,ranked,maximal
import value_reachtrial as base,value_reachmenu as programs,value_reachcost as pricing
import value_reachread as model,value_reachcontrast as survey,value_reachwrite as writing
from value_refocus import (TRIAL,STOCK,MENU,menus,FIXED_RECEIPTS,FIX_REQUEST,FIX_NEGATE,FIX_FREE,FIX_CLASS,
          DIRECTED,SLOTS,ALSO)
from value_recurread import join
import value_refocus as choices

PATH=STOCK/'payoffs'
ASSETS=CACHE/TRIAL
PREPARED=PATH/'complete.json'


def supplement(t):
    z=combine(t);m=menus()[t]
    forms=m['form'][m['offset']:]
    past=model.training_data(t)
    assert m['end']==programs.menus()[t]['end']
    np.testing.assert_equal(past['ix'],z['ix'])
    if not forms:return past
    x=read_reports(t,z,forms)['signal']
    d=dict(ix=z['ix'],signal=np.column_stack([past['signal'],x]))
    for k in TYPES:
        added=model.ordered(t,z,forms,x,k)
        log=join(model.ledger(t,k),added)
        d.update({k+'_'+name:v for name,v in log.items()})
    return d


def spec():
    return dict(code=sha(Path(__file__)),program=sha(MENU),model=list(TYPES),seed=SEED,seeds=list(SEEDS),
        max_shift=MAXIMUM,minimum=ENOUGH,observed=sha(PLANS),size=K,ledger=sha(model.PREPARED),
        dependencies=[sha(Path(m.__file__))for m in (programs,model,choices,survey,__import__('value_recurread'))])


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
