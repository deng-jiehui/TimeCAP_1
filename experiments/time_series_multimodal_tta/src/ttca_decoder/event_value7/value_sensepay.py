"""Replay directional warnings. Estimate retention and avoid paying for impossible corrections."""
from value_eventsense import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,SECTION,INPUT,NEW,archive,Counter,memory,base,original,resolved,
    text,SUPPORT,LOW,SYSTEM as PAST,DIRECTIONS,curriculum,CLOSE,TRAIN,eligible,prior,combine,indices,
    subset_,batches,pay,accepted,bids,possible,reserve,reserve_force,amounts,TOL,MAXIMUM,ENOUGH,PREMIUM,
    RIDGE,SUPPORT_MIN,incidence,program,evidence,purchase,values,full)
import value_eventsense as source
from value_wirelearn import (NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,PRIMARY,PRIOR,ALWAYS,REDACT,
      mark,freeze,result,pick,review_calibration,evaluate,BOTH,SCHEME,EXTRA,STATS,TOPIC,TEXT,PAID,HIDDEN,MOVED)

import value_topicprobe,value_topicvalue,value_incrementbook,value_replyorder

LEDGER=SECTION/'statistics'
PREPARED=LEDGER/'paid.json'
HERE=INPUT/'practice'


def opportunities(z,rules):
    # An allowance is not an instruction to flip. The reader may only use the observed surprise.
    k=z['p'].shape[-1]
    d,f,s=program(rules,k)
    q=value_incrementbook.moved(z['p'][:,:,None],MAXIMUM*d[None,None])
    winning=(z['off'][:,:,None]+z['slope'][:,:,None]*q).argmax(-1)
    was=z['pred'][:,:,None]
    a=d.argmin(1);b=d.argmax(1)
    return ((was==a)&(winning==b)).any(0)


def training(t):
    z=combine(t);m=curriculum()[t]
    data=full(t,z,m['fields']);parts=[]
    for before,j in batches(z):
        if z['phase'][j[0]]!=1:continue
        a,b=subset_(z,before),subset_(z,j)
        at=int(a['end'].max())
        assert max(at,m['through'])<b['times'].min()
        e=evidence(a['p'].mean(0),a['y'],data[before],b['p'].mean(0),data[j],m['fields'],m['actions'])
        parts.append(pay(b,e['shift'])|e|dict(through=np.full(len(j),at),ids=b['ids'],index=j))
    h={k:np.concatenate([r[k]for r in parts])for k in parts[0]}
    y=subset_(z,h['index'])
    np.testing.assert_equal(y['ids'],prior(t,TRAIN)['ids'])
    assert (h['through']<y['times']).all()and y['end'].max()<prior(t,CLOSE)['times'].min()
    d=accepted(y,h);fixed=amounts(h)
    direct=value_replyorder.evaluate_actions(y,h,np.ones_like(fixed))
    assert np.all(~h['active']|h['condition'])
    return dict(**d,raw_gain=direct['gain'],raw_net=direct['delta'],signal=h['active'],
        condition=h['condition'],fitted=fixed,cal=h['p'],sign=h['sign'],through=h['through'],
        ids=h['ids'],end=y['end'],times=y['times'],index=h['index'],can=opportunities(y,m['actions']))


def path(t):return HERE/(t+'.npz')


def cfg():
    return dict(script=sha(Path(__file__)),inputs=sha(PAST),seed=SEED,seeds=list(SEEDS),support=SUPPORT_MIN,
          min_updates=ENOUGH,fee=PREMIUM,scale=RIDGE,ceiling=MAXIMUM,
          parents=[sha(Path(m.__file__))for m in (source,value_topicprobe,value_topicvalue,
                           value_incrementbook,value_replyorder)])


@lru_cache(1)
def replay():
    tic=monotonic();settings=cfg()
    if not PREPARED.exists():
        assert not (OUT/'frozen.json').exists()
        files={};rows=[]
        for t,v in curriculum().items():
            f=LEDGER/(t+'.json');p=path(t)
            if not f.exists():
                d=training(t)
                write_file(p,d)
                qualified=(d['gain'].sum(0)>PREMIUM)&(d['delta'].sum(0)>=-TOL)&(d['active'].sum(0)>=ENOUGH)
                examples=[]
                for i,k in enumerate(v['actions']):
                    field=v['fields'][k['measure']]
                    examples.append(dict(task=t,action=i,**k,category=field['category'],name=field['metric'],
                         eligible=int(d['can'][:,i].sum()),applied=int(d['active'][:,i].sum()),
                         changes=int(d['changed'][:,i].sum()),gain=float(d['gain'][:,i].sum()),
                         net=float(d['delta'][:,i].sum()),qualified=bool(qualified[i])))
                publish(f,dict(cfg=settings,file=sha(p),rows=examples))
            a=read(f)
            assert a['cfg']==settings and a['file']==sha(p)
            rows+=a['rows'];files[t]=sha(f)
            print(utc(),t,len(a['rows']),sum(r['qualified']for r in a['rows']),round(monotonic()-tic,2),flush=True)
        publish(PREPARED,dict(cfg=settings,files=files,receipt=table(PREPARED.with_suffix('.csv'),rows),
                 seconds=monotonic()-tic,utc=utc()))
    h=read(PREPARED)
    assert h['cfg']==settings and h['receipt']==sha(PREPARED.with_suffix('.csv'))
    return h


@lru_cache(6)
def ledger(t):
    f=LEDGER/(t+'.json');p=path(t)
    assert sha(f)==replay()['files'][t]and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as a:return dict(a)


if __name__=='__main__':
    ArgumentParser().parse_args();print(utc(),replay()['seconds'])
