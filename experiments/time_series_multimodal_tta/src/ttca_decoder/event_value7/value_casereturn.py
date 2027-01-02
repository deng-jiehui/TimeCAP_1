"""Score what a query found in earlier history. Track the proxy and the actual forecasting target separately."""
from value_casehistory import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address,
    combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,possible,pay,amounts,price,accepted,MAXIMUM,
    RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,LATE,starting,strict,mark,freeze,metadata,
    review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,storage,vi,META,
    signature,permutations,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,ROUND,RANGE,MOTIVE,plan,jobs_path,
    done_path,clean,intro,compose,prepare,report,OUTPUT,INDEX,AUTO,ECHO,embed,resolve,links,UNIT,K,
    SMART,MEASURED,CURRENT,LATEST,WRONG,KEYS,identify,key,machine,metadata_,specification,handle,response,
    flatten,store)
import value_caseweather
import value_casebooks,value_casequestions,value_incrementask,value_singletest
from value_actionloss import infer,UNIT
import value_caseindex,scipy.stats
from value_replyorder import evaluate_actions
from value_purchases import weights,value
import value_casehistory,value_actionloss,value_replyorder

PROFILES=ROUND/'outcome.json'
JOIN=ROUND/'inventory_0.json'
EARLIER=ROUND/'prefix'
RATE='improvement'
COMMON='shared'


def pack(t,menu,ix,h=0):
    c=calendar(t);d=catalog(c,h)
    idx=address(t,ix,h)
    legal=idx>=0;pos=np.maximum(0,idx)
    times=data(t)['times'][ix];rows=[response(c,h,j) for j in menu]
    def get(name):
        return np.column_stack([x[name][pos]for x in rows])
    j=np.asarray([a[0]for a in menu])
    latest=np.where(legal[:,None],d['when'][pos[:,None],j[None]],0)
    cost=np.where(legal[:,None],d['bill'][pos[:,None],j[None]],0)
    forecasts=latest>0
    hist=np.where(forecasts,get('history'),0)
    assert ((latest==0)|(latest<times[:,None])).all()
    assert ((hist==0)|(hist<times[:,None])).all()
    count=np.where(forecasts,get('count'),0)
    features={k:np.where(count==K,get(k),np.nan)for k in KEYS}
    return dict(**features,requested=forecasts,exposure=count,clock=latest,through=hist,charge=cost)


def trial_readings(z,table_,stage):
    p=z['p'].mean(0);sets=[]
    assert table_.shape[0]==len(z['ids'])
    for past,future in batches(z):
        if z['phase'][future[0]]!=stage:continue
        end=int(z['end'][past].max())
        assert end<z['times'][future].min() and (z['phase'][future]==stage).all()
        update,known=infer(p[past],z['y'][past],table_[past],p[future],table_[future])
        d=subset_(z,future)
        cost=pay(d,update)
        sets.append(cost|dict(hit=known,shift=update,index=future,ids=d['ids'],through=np.full(len(future),end)))
    result={k:np.concatenate([v[k]for v in sets])for k in sets[0]}
    assert np.all(result['through']<z['times'][result['index']])
    return result


def external(t,menu,before):
    # Auxiliary verification uses no TimeCAP outcomes. Independent report clocks are checked again.
    c=calendar(t);d=catalog(c)
    rows=[]
    for j in menu:
        e,v,fields=j
        known=response(c,0,j)
        use=(d['due'][:,e]>0)&(d['due'][:,e]<before)&(known['count']==K)
        # Collapse the same publication and same realization repeated at multiple forecast dates.
        ix=np.flatnonzero(use)
        ix=ix[np.sort(np.unique(d['ids'][ix,e],return_index=True)[1])]
        current=d['y'][ix,e,v]
        for key_ in (MEASURED,LATEST,WRONG):
            assert np.isfinite(known[key_][ix]).all()
        worth=lambda value_:((known[value_][ix]-current)**2-(known[MEASURED][ix]-current)**2)*.5
        counts=Counter()
        for q in known['terms'][ix]:counts.update(map(int,q))
        top=[int(k)for k in fields]or[k for k,n in counts.most_common(RANGE)]
        rows.append(dict(eligible=len(ix),events=int(current.sum()),auxiliary=float(worth(LATEST).sum()),
             auxiliary_false=float(worth(WRONG).sum()),settled_at=int(d['due'][ix,e].max(initial=0)),
             examples=' | '.join(d['observables'][i]for i in top)))
    return rows


def candidates(t,rows):
    pool=list(machine(t))
    for r in rows:
        if r['t']!=t:continue
        for item in r['found'].values():pool.append(key(item))
    return list(dict.fromkeys(pool))


def earlier(t,menu):
    z=combine(t)
    before=int(prior(t,TRAIN)['times'].min())
    assert z['end'][z['phase']==0].max()<before
    values=pack(t,menu,z['ix'])
    # Keep later responses separate. Each update only sees past outcomes and the response at that time.
    a={}
    for k in KEYS:
        h=trial_readings(z,values[k],0)
        u=subset_(z,h['index'])
        assert np.all(u['phase']==0)
        x=evaluate_actions(u,h,np.ones((len(menu),2)))
        a[k]=dict(gain=x['gain'],net=x['delta'],changed=x['changed'],active=x['active'])
    v=a[MEASURED];events=external(t,menu,before)
    assert len(events)==len(menu)
    totals=[]
    for j,c in enumerate(menu):
        gains=v['gain'][:,j];diff=v['net'][:,j]
        parts=dict(assigned=len(h['index']),returned=int(values['requested'][h['index'],j].sum()),
             comparisons=int((values['exposure'][h['index'],j]==K).sum()),used=int(v['active'][:,j].sum()),
             corrected=float(np.maximum(diff,0.).sum()),damaged=float(-np.minimum(diff,0.).sum()),
             changes=int(v['changed'][:,j].sum()),net=float(diff.sum()),improvement=float(gains.sum()),
             first=float(gains[:len(gains)//2].sum()),second=float(gains[len(gains)//2:].sum()),
             **{k:float((gains-a[k]['gain'][:,j]).sum())for k in KEYS if k!=MEASURED})
        totals.append(dict(task=t,code=j,entity=c[0],measure=c[1],terms=list(c[2]),
            **events[j],**parts,**metadata_(calendar(t),c)))
    return totals,int(u['end'].max()),before


def spec():
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),inputs=sha(JOIN),size=K,link=sha(OUTPUT),
         components=[sha(Path(v.__file__))for v in (value_casehistory,value_actionloss,value_replyorder,
              value_singletest,value_casebooks)])


@lru_cache(1)
def archive():
    tic=monotonic();cfg=spec()
    if not PROFILES.exists():
        assert not (OUT/'frozen.json').exists()
        files={};records=[];inputs={}
        for t in TASKS:
            if t not in eligible():continue
            f=EARLIER/(t+'.json')
            if not f.exists():
                menu=candidates(t,links())
                rows,through,before=earlier(t,menu)
                publish(f,dict(cfg=cfg,rows=rows,menu=digest(menu),through=through,before=before))
            info=read(f)
            assert info['cfg']==cfg and info['through']<info['before'] and all(v['settled_at']<info['before']for v in info['rows'])
            records+=info['rows'];files[t]=sha(f);inputs[t]=info['menu']
            g=info['rows']
            print(utc(),t,len(g),sum(v['improvement']>0 and v['net']>=0 and v['auxiliary']>0 for v in g),
                 round(monotonic()-tic,1),flush=True)
        publish(PROFILES,dict(cfg=cfg,files=files,menus=inputs,table=table(PROFILES.with_suffix('.csv'),records),
             utc=utc(),seconds=monotonic()-tic))
    u=read(PROFILES)
    assert u['cfg']==cfg and u['table']==sha(PROFILES.with_suffix('.csv'))
    return u


@lru_cache(7)
def records(t):
    f=EARLIER/(t+'.json')
    assert sha(f)==archive()['files'][t]
    return {identify(v['entity'],v['measure'],v['terms']):v for v in read(f)['rows']}


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),archive()['seconds'])
