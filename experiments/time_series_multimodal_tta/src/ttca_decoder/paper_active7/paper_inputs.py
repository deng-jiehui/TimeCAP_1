"""Causal source library. All forecast-time access is mediated by a first/second read."""
from types import SimpleNamespace as NS
import argparse
import numpy as np
import pandas as pd
from paper_common import (Path, DEFAULT, H, MT, TASKS, history, raw, seed_all, stamp, sha, read, write,
                          bundle, monotonic, digest, SIZES)
from paper_train import RAW, JOBS
import feeds
from protocol import paths


def base(t, short=False):
    ds=MT if t==RAW else t
    with history(ds, short) as z:
        m=len(z['tr'])
        c=len(z['ids']) if short else z['test'][0]
        a={k:z[k] for k in ('x','ids','dates','train_y')}
        k=z['logits'].shape[-1]
        if not short:
            assert len(a['ids'])-c==SIZES[ds]
            np.testing.assert_array_equal(np.r_[z['tr'],z['val'],z['test']],np.arange(len(z['ids'])))
    native=(t==RAW)
    if native:
        assert not short
        w=raw(ds)
        m,c=len(w['tr']),w['test'][0]
        # Only the source row order INSIDE each history differs in this diagnostic.
        # The simulating agent always processes query dates chronologically.
        ix=np.concatenate([a0[np.argsort(w['dates'][a0])] for a0 in (w['tr'],w['val'],w['test'])])
        assert (ix[:m] < m).all() and (ix[c:] >= c).all()
        np.testing.assert_array_equal(w['dates'][ix[c:]],a['dates'][-SIZES[ds]:])
        a={j:w[j][ix] for j in ('ids','dates','x')}
        a.update(train_y=w['train_y'][ix[:m]])
        actual=w['x'][1:m+1,-1,3][ix[:m]].astype(float)
    x=a['x'].astype(float)
    y=a['train_y'].astype(int)
    dates=a['dates']
    assert len(set(a['ids']))==len(dates) and (dates[c+1:]>dates[c:-1]).all()
    if not native:
        assert (dates[1:]>dates[:-1]).all()
    if ds==MT:
        if not native:
            gap=np.diff(dates[:m+1].astype('datetime64[D]')).astype(int)
            assert np.isin(gap,[7,56,105]).all()
            for i,j in enumerate(gap//7):
                np.testing.assert_array_equal(x[i,j:],x[i+1,:-j])
            actual=x[np.arange(1,m+1),-(gap//7),3]
        np.testing.assert_array_equal(actual>7.84,y)
        # The next AVAILABLE row can be eight or fifteen weeks away. Retrieve the
        # target's own week rather than the last observation of that later window.
        scale=np.sqrt((np.diff(x[:,:,3],axis=1)**2).mean(1))
        assert (scale>0).all()
        target=(actual-x[:m,-1,3])/scale[:m]
        cuts=(7.84-x[:,-1,3:4])/scale[:,None]
        diff=np.diff(x,axis=1)
        h=np.hstack((x[:,-1],x.mean(1),x.std(1),x[:,-4:].mean(1),diff[:,-1],
                     diff[:,-4:].mean(1),diff.std(1),np.log(scale[:,None])))
    else:
        target,cuts,h=feeds.contract(ds,x,y)
    assert np.isfinite(h).all() and np.isfinite(cuts).all()
    np.testing.assert_array_equal((target[:,None]>cuts[:m]).sum(1),y)
    return NS(task=ds,ds=ds,group=ds.split('_')[0],m=m,c=int(c),n=len(dates),ids=a['ids'],native=native,
              k=k,dates=dates,x=x,y=y,target=target,h=h,cuts=cuts)


def air(d):
    from ev_stage import clock_signal, filter_clock, CACHE
    from origin7_inputs import weather
    from bound_data import source
    import daily
    days=pd.to_datetime(d.dates)
    assert (np.diff(days.values)==np.timedelta64(1,'D')).all()
    stations=daily.AIR[d.task]
    fields,log={},{}
    for name,model,hour in [('global','GFS',18),('local','NAM',12),('previous','GFS',12)]:
        fields[name]=np.stack([daily.guidance(CACHE,s,model,days,hour,log) for s in stations],1)
    fields['surface']=np.stack([daily.observation(CACHE,s,days,log) for s in stations],1)
    text=[s for s in stations if s in stations[:2] or s=='KEWR']
    fields['aviation']=np.stack([daily.bulletin(CACHE,s,days,log) for s in text],1)
    v=weather(H,d,source(d.ds))
    literal=v.amount.where(v.amount>=0,v.point)
    zones=np.stack([a.cpu().numpy() for a in (literal,v.wet,v.snow,v.lo,v.hi,v.present,v.age)],2)
    valid=zones[:,:,5]>0
    assert (zones[:,:,6][valid]>=.25).all()
    fields['zones']=zones
    log['zone']=dict(min_lead_minutes=15,issued=int(valid.any(1).sum()),
                     sha256=sha(H/'reports'/(d.ds+'.json')))
    err=clock_signal(d,days,log)
    odds,lag=filter_clock(err)
    log['clock']=dict(half_life=7,delay_hours=26,train_lag=int(lag[:d.m].sum()),query_lag=int(lag[d.c:].sum()),
                      no_future=all(np.array_equal(filter_clock(err[:i])[1],lag[:i])
                                    for i in [1,d.m,d.c,d.n-1]))
    z={'field_'+name:data for name,data in fields.items()}
    z.update(clock_error=err,clock_odds=odds,clock_lag=lag)
    return z,log


def build(d):
    import torch
    import streams, tape
    from ev_stage import CACHE
    from paper_evidence import align,sources
    from bound_data import source
    torch.set_num_threads(1)
    d.device=torch.device('cpu')
    if d.group=='weather':
        return air(d)
    folder=source(d.ds)
    d.raw=align(d,folder)
    if d.group=='finance':
        data=[]
        for _,frame in sources(folder,d.ds):
            f=frame.set_index('date').loc[d.raw.cut.astype('datetime64[D]').astype(str)]
            data.append(100*np.log(f.close.to_numpy(float)/f.open.to_numpy(float)))
        d.intraday=torch.as_tensor(np.stack(data,1))
        d.delayed=d.ds.endswith('nikkei')
        z,log=streams.market(CACHE,d)
        z.update(tape.track(CACHE,d,log))
        # Deliberately retain only the identical, common menu for both targets.
        return {k:z[k] for k in ('fresh','cross','reported','detail','context')},log
    assert (d.raw.issued[:,0]<d.dates).all()
    return streams.surveillance(d)


def present(d,z,log):
    menu,age=dict(weather=feeds.weather,finance=feeds.markets,healthcare=feeds.clinics)[d.group](z,log)
    assert len(age)==d.n
    assert all(len(a)==d.n and not np.isinf(a).any() for a in menu.values())
    return menu,age


def prefix_check(d,menu,age):
    if d.native:
        return 0
    f=paths(d.task)['external']
    audit=read(f.with_suffix('.json'))
    assert audit['sha256']==sha(f)
    with np.load(f) as a:
        old=NS(group=d.group,n=len(a['ids']))
        old_menu,old_age=present(old,a,audit['notes'])
        m1,m2=map(lambda a:a.astype(str),[a['dates'],d.dates])
        _,i,j=np.intersect1d(m1,m2,return_indices=True)
        assert len(i)>60 and m1[i].tolist()==m2[j].tolist()
        np.testing.assert_array_equal(old_age[i],age[j])
        assert list(menu)==list(old_menu)
        for k in menu:
            np.testing.assert_allclose(old_menu[k][i],menu[k][j],atol=1e-8,rtol=1e-6)
    return len(i)


def generate(a):
    seed_all()
    assert read(a.out/'preflight.json')['test_labels_read'] is False
    if not a.early:
        assert (a.out/'design.json').is_file()
    root=a.out/('development' if a.early else 'sources')
    root.mkdir(exist_ok=True)
    for t in a.tasks:
        if a.early and t==RAW:
            continue
        dest=root/(t+'.npz')
        note=dest.with_suffix('.json')
        if note.exists():
            assert read(note)['sha256']==sha(dest)
            continue
        tick=monotonic()
        d=base(t,a.early)
        z,log=build(d)
        menu,age=present(d,z,log)
        prev=prefix_check(d,menu,age)
        a0={f'tool{i}':v for i,v in enumerate(menu.values())}
        if not a.early and t!=RAW:
            with np.load(a.out/'development'/(t+'.npz')) as v:
                for key,val in dict(ids=d.ids,dates=d.dates,age=age,**a0).items():
                    np.testing.assert_array_equal(v[key],val[:len(v[key])])
        signature=bundle(dest,ids=d.ids,dates=d.dates,names=np.array(list(menu)),age=age,**a0)
        write(note,dict(task=t,sha256=signature,previous_same=prev,sources=log,
              m=d.m,c=d.c,n=d.n,shapes={k:list(v.shape) for k,v in menu.items()},code=sha(Path(__file__)),
              seconds=monotonic()-tick,time=stamp(),endpoint_labels=False,training_target=digest(d.target)))
        print(t,d.m,d.c,d.n,prev,'prior matches',round(monotonic()-tick,2),'s',flush=True)
    if set(a.tasks)==set(JOBS):
        with np.load(root/'finance_sp500.npz') as u, np.load(root/'finance_nikkei.npz') as v:
            for k in u.files:
                if k!='ids':
                    np.testing.assert_array_equal(u[k],v[k])
        if not a.early:
            with np.load(root/(MT+'.npz')) as u, np.load(root/(RAW+'.npz')) as v:
                for k in u.files:
                    if k not in ('names','ids'):
                        np.testing.assert_array_equal(u[k][-75:],v[k][-75:])
        write(root/'index.json',dict(time=stamp(),files={p.name:sha(p) for p in sorted(root.glob('*.json'))},
              shared_finance=True, all_labels='training only'))


def load(t,out=DEFAULT,early=False):
    d=base(t,early)
    f=out/('development' if early else 'sources')/(t+'.npz')
    rec=read(f.with_suffix('.json'))
    assert rec['sha256']==sha(f) and rec['training_target']==digest(d.target)
    with np.load(f) as a:
        np.testing.assert_array_equal(d.ids,a['ids'])
        np.testing.assert_array_equal(d.dates,a['dates'])
        d.names=a['names'].tolist()
        d.tools=[a['tool'+str(i)].astype(float) for i in range(len(d.names))]
        d.age=a['age']
    with history(d.ds,early) as z:
        if not d.native:
            d.texts=z['texts']
            f=H/'vectors'/(d.ds+'_history.npz')
            info=read(f.with_suffix('.json'))
            assert info['model']=='Qwen3-Embedding-0.6B' and info['seed']==2026
            assert info['output']==sha(f) and info['input']==sha(H/'encoder'/(d.ds+'.npz'))
            with np.load(f) as h:
                np.testing.assert_array_equal(h['ids'][:d.n],d.ids)
                d.words=h['vector'][:d.n].astype(float)
            assert d.words.shape==(d.n,1024)
    return d


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--tasks',nargs='+',choices=JOBS,default=list(JOBS))
    p.add_argument('--early',action='store_true')
    generate(p.parse_args())
