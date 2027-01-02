"""Trace earlier training exposure to bundled or unverified web bodies in the legacy ranking table."""
from value_liveissue import (TASKS,SEED,SEEDS,Path,np,read,sha,publish,table,digest,TRAIN,CLOSE,
      utc,monotonic,Counter,defaultdict,combine,ledger,DESK,press,path,acquired,TRAINED)
from value_livepair import (exposure,mark,load_,EVEN,ISSUE,INVOICE,snapshot)
from value_pageaudit import group,items,BILL,LOG,SUBJECT,SIGN
import value_pageaudit,value_liveissue,value_livepair

FINAL=LOG/'rank_history.json'
PAIRS=('autonomous','statistical')
CASES=('bundle','mixed','unverified','verified')


def settings():
    return dict(code=sha(Path(__file__)),seed=SEED,ledger=sha(TRAINED),first=sha(path(TRAIN)),
        use=sha(path(CLOSE)),records=sha(SIGN),version=sha(BILL),
        proposals=[sha(acquired(v))for v in (TRAIN,CLOSE)],settled=sha(mark(CLOSE)),
        assignments=[sha(snapshot(k,CLOSE))for k in (ISSUE,INVOICE)],
        depend=[sha(Path(m.__file__))for m in (value_pageaudit,value_liveissue,value_livepair)])


def catalog(d):
    kinds=[x if x!=SUBJECT else None for x in d['channel']]
    idx={str(d['raw'][j]):j for j in np.flatnonzero(d['channel']==SUBJECT)}
    for v in items():
        j=idx[v['uid']]
        assert v['stamp']==d['time'][j]and v['signature']==d['hashes'][j]
        kinds[j]=group(v)
    assert None not in kinds
    return np.array(kinds+['no_delivery'])


def inspect(t,categories):
    keys,_,_,m,_=combine(t,TRAIN)
    now=combine(t,CLOSE)[0]
    assert len(keys)==len(now)
    for k,o in zip(keys,now,strict=True):
        for v in ('index','words','side','channel'):assert k[v]==o[v]
    h=ledger(t);d,methods,fees=exposure(t,CLOSE);e=h['example'];use=h['episodes']
    by={n:methods[n+'_'+EVEN]['request'][0]for n in PAIRS}
    per={n:fees[n+'_'+EVEN]for n in PAIRS}
    rows=[];impact=defaultdict(set);samples=defaultdict(set)
    for j,k in enumerate(keys):
        if k['channel']!=DESK:continue
        ids=m['id'][:,j].astype(int)
        assert np.array_equal(ids>=0,m['hit'][:,j])and np.all(ids>=-1)
        assert np.array_equal(h['hits'][:,j],m['hit'][e,j])
        assert np.max(ids,initial=-1)<len(categories)-1
        typ=categories[ids]
        checked=np.isin(typ,['bundle','mixed'])
        distrust=checked|(typ=='unverified')
        body=k['side']=='body'
        note=dict(task=t,idx=j,side=k['side'],n=len(use),matched=int((ids[use]>=0).sum()))
        for case in CASES:note[case]=int(np.sum(typ[use]==case))
        note['unreliable']=int(np.sum(distrust[use]&body))
        note['joined']=int(np.sum(checked[use]&body))
        note['in_value']=int(np.sum(checked[e]&body))
        note['in_effect']=int(np.sum(checked[e]&h['active'][:,j]&body))
        for n in PAIRS:
            hits=(by[n]==j)&(per[n]>0)
            note[n]=int(hits.sum())
            for k0 in ('joined','in_value','in_effect','unreliable'):
                if note[k0]:impact[n+'_'+k0].update(np.flatnonzero(hits).tolist())
        if body:
            samples['joined'].update(use[checked[use]].tolist())
            samples['unreliable'].update(use[distrust[use]].tolist())
        rows.append(note)
    total=dict(task=t,columns=len(rows),n=len(use),n_paid=len(e))
    total.update({k:sum(x[k]for x in rows)for k in ['joined','unreliable','in_value','in_effect']})
    for k in ('joined','unreliable'):
        total['distinct_'+k]=len(samples[k])
    for n in PAIRS:
        total[n]=int(sum(x[n]for x in rows))
        for k in ('joined','in_value','in_effect','unreliable'):total[n+'_'+k]=len(impact[n+'_'+k])
    return rows,total


def run():
    tic=monotonic();cfg=settings()
    if not FINAL.exists():
        labels=catalog(press());rows=[];stats=[]
        for task in TASKS:
            a,b=inspect(task,labels);rows+=a;stats.append(b)
            print(task,b['joined'],b['unreliable'],round(monotonic()-tic,1),flush=True)
        out={k:table(LOG/(k+'.csv'),x)for k,x in (('per_term',rows),('by_task',stats))}
        publish(FINAL,dict(cfg=cfg,stats=stats,files=out,seconds=monotonic()-tic,utc=utc()))
    v=read(FINAL);assert v['cfg']==cfg
    for k,x in v['files'].items():assert x==sha(LOG/(k+'.csv'))


if __name__=='__main__':run()
