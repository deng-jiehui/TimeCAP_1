"""Offer not to search and keep the original prediction. Prepay only from strictly earlier realized returns."""
from value_clueactions import (np,Path,sha,SEED,SEEDS,TASKS,read,publish,table,digest,utc,ArgumentParser,
     monotonic,Counter,lru_cache,prior,eligible,part,offset,TURN,VALID,CHECK,FIELD,PUBLIC,DECLINE,DEFAULT,
     DIRECT,BELIEF,INVERSE,ACTIONS,pay,forecast,write_file,history,joint,apply,TOPIC,QUOTE,BOTH,TEXT,
     STUDY,ACTUAL,CONCEAL,PLACEBO,INDEPENDENT,MAIN,OTHER,ARMS,OUTCOME,tag,ARMS_TEXT,SWAPS,TOL,MAXIMUM,
     PHASES,DESK,DATA,SINGLE,DUAL,NUMERIC,RAW,ONLY,MUTE,ALTERNATES,CUSTOM,action,recorded,finish,listed,
     mainkey,SKIP)
from value_dayanswer import join,fee,moved
from value_daytrade import fraction
from value_purchases import value,weights
from value_replyorder import price,evaluate_actions
import value_clueactions,value_purchases,value_daytrade,value_replyorder,value_dayanswer

AUTO=tuple(action(k,mode)for mode in (SINGLE,DUAL)for k in DEFAULT)
BASE=(ACTUAL,*AUTO)
LIMIT=len(DEFAULT)
FIXED='starting_forecast'
MATCH='equal_slots'
MATCH_RAW='equal_slots_unscaled'
DIRECTLY='all_submissions'
FORCE='cancel_first_stop'
ADAPT='both_learned'
AUTO_POLICY='automatic_policy'
AUTO_FORCE='automatic_always'
KEEP='all_keep'
FROZEN='accept_on_order'
PROBE='price'
SIGNAL='scale'
BUY='buy'
POSITION='auto_on_slots'
BEST='auto_best'
CONTROLLED='can_offer'
POLICY='participate'
PRICE_FILE=DESK/'orders'
STATIC='same_slots_'
NO_GATE='same_slots_without_direction'
FORCE_KEY='no_early_filter'
RAW_SET=tuple(STATIC+k for k in DEFAULT)


def concatenate(previous):
    # Same model and same policy set on the earlier B and C1 clocks. Matched exposure for duplicate updates.
    records=[]
    for data in previous:
        ii=[data['names'].tolist().index(q)for q in BASE]
        a={k:data[k][:,ii]for k in ('brier','net','active','sign','numerator','denominator','shift')}
        records.append(a|dict(p=data['p'],end=data['end']))
    h=join(*records)
    # Every identical vector of increments on the same clock gets one vote, regardless of its author.
    key=np.array([[v.astype('<f8').tobytes().hex()for v in row]for row in h['shift']])
    return h|dict(key=key)


def payment(pre,prob,time,earlier):
    assert pre['end'].max()<np.min(time)
    # Fit the common post-delivery response before charging for a proposed order.
    scale=fraction([fee(pre)|dict(key=pre['key'])],1)[0]
    assert len(earlier['y'])==len(pre['p'])
    np.testing.assert_allclose(earlier['p'].mean(0),pre['p'],atol=1.e-12,rtol=0.)
    kept=evaluate_actions(earlier,pre|dict(hit=pre['active']),np.tile(scale,(len(BASE),1)))
    prop=price(kept,prob,pre['p'])
    _,plain=value(kept['gain'],kept['delta'],kept['active'],weights(prob,pre['p']))
    if not scale.any():assert not prop.any()and not plain.any()
    assert np.all(np.isfinite(prop+plain))and np.all((scale>=0)&(scale<=1))
    return prop,plain,scale


def quotes(t,k):
    assert k in (VALID,CHECK)
    z=prior(t,k)
    previous=PHASES[:PHASES.index(k)]
    prev=[recorded(t,j)for j in previous]
    earlier=[prior(t,j)for j in previous]
    for a,b in zip(prev,earlier,strict=True):
        for key in ('ids','times','end'):np.testing.assert_equal(a[key],b[key])
    joint={key:np.concatenate([b[key]for b in earlier],axis=int(key!='y'))
            for key in ('p','pred','slope','off','y')}
    p=z['p'].mean(0)
    return payment(concatenate(prev),p,z['times'],joint)


def choose(price_,backup):
    assert price_.shape==backup.shape and price_.ndim==2
    # Fixed menu order always resolves exact ties. The forced decision uses the earlier estimated gain in the absence of a positive bid.
    interest=price_.max(1)>0.
    return np.where(interest,price_.argmax(1),backup.argmax(1)),interest


def reserve(ask,buy,can,prices,spare,alpha):
    n=len(ask)
    assert ask.dtype==buy.dtype==bool and prices.shape==spare.shape==(n,len(BASE))
    assert not (buy&~ask).any()and not (ask&~can).any()
    q=prices[:,1:];v=spare[:,1:]
    free,admit=choose(q,v)
    text,_=choose(q[:,:LIMIT],v[:,:LIMIT])
    two,_=choose(q[:,LIMIT:],v[:,LIMIT:])
    accepted=ask&(prices[:,0]>0)
    matched=np.where(buy,two+LIMIT,text)
    assert np.array_equal(matched>=LIMIT,buy)and not accepted[~ask].any()
    return dict(price=prices,backup=spare,scale=alpha,ask=ask,buy=buy,can_offer=can,participate=accepted,
            auto_on_slots=matched,auto_best=free,auto_pays=can&admit)


def plan(t,k):
    z=prior(t,k)
    # Scheduling sees the proposed type and clock, never its delivery, effect, or label.
    from value_cluetrial import decode
    statuses=np.asarray([decode()[t][str(uid)][ACTUAL]['status']if t in eligible()else SKIP for uid in z['ids']])
    ask=np.isin(statuses,(FIELD,PUBLIC))
    buy=statuses==FIELD
    can=np.full(len(ask),t in eligible())
    return reserve(ask,buy,can,*quotes(t,k))|dict(ids=z['ids'],times=z['times'])


def spec(k):
    assert k in (VALID,CHECK)
    return dict(program=sha(Path(__file__)),stage=k,materials=sha(OUTCOME),
       previous=[sha(finish(j))for j in PHASES[:PHASES.index(k)]],seed=SEED,seeds=list(SEEDS),
       menus=list(BASE),fitting='shared amount from earlier active increments only',
       methods=[sha(Path(m.__file__))for m in (value_clueactions,value_purchases,value_daytrade,
                                             value_replyorder,value_dayanswer)])


def paths(t,k):return PRICE_FILE/k/(t+'.json'),DATA/'orders'/k/(t+'.npz')


def registered(k):return PRICE_FILE/(k+'.json')


def lock(k):
    cfg=spec(k);g=registered(k);tic=monotonic()
    if not g.exists():
        files={};counts=[]
        for t in TASKS:
            f,p=paths(t,k)
            if not f.exists():
                v=plan(t,k)
                w=v[POLICY]
                r=dict(task=t,n=len(w),proposed=int(v['ask'].sum()),meter_proposed=int(v['buy'].sum()),
                      accepted=int(w.sum()),meter_accepted=int((w&v['buy']).sum()),
                      auto=int(v['auto_pays'].sum()),auto_meter=int((v['auto_pays']&(v[BEST]>=LIMIT)).sum()),
                      against=float(v['scale'][0]),support=float(v['scale'][1]))
                write_file(p,v)
                publish(f,dict(cfg=cfg,row=r,sha=sha(p)))
            b=read(f);assert b['cfg']==cfg and b['sha']==sha(p)
            counts.append(b['row']);files[t]=sha(f)
            print(utc(),t,round(monotonic()-tic,1),flush=True)
        publish(g,dict(cfg=cfg,files=files,table=table(g.with_suffix('.csv'),counts),
           utc=utc(),seconds=monotonic()-tic))
    v=read(g);assert v['cfg']==cfg and v['table']==sha(g.with_suffix('.csv'))


@lru_cache(14)
def orders(t,k):
    f,p=paths(t,k)
    b=read(f)
    assert sha(f)==read(registered(k))['files'][t]and sha(p)==b['sha']and b['cfg']==spec(k)
    with np.load(p,allow_pickle=False)as h:return dict(h)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('period',choices=(VALID,CHECK))
    lock(p.parse_args().period)
