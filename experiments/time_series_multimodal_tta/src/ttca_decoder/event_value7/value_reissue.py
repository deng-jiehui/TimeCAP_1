"""Resolve intent and adoption separately. Store both rolling stress tests alongside a locked trial."""
from value_data import (OUT,TASKS,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,old,limits)
from value_entrant import informative
from value_assimilate import history,state,posterior
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_backcast import absent
from value_repoll import benchmark
from value_actionloss import CLOSE
from value_purchasestudy import TRIAL as STUDY
from value_invoice import TRIAL as PAIR,FACTOR
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin
from value_pairs import reference as interval,save_summary
from value_panel import batch
from value_memoryscale import METHODS,normalize,load as check_panel
import value_trials,value_pairs,value_memoryscale,gain
from numba import njit
from hashlib import sha256
from value_carryover import WHERE,WINDOW,POLICIES,TIME,BASE,FULL,ISSUED,forecast
import value_carryover

TRIAL='reissue'
ROOT=WHERE/'stress'
COMPARISONS={'agent':'strict_agent','pooled':'strict_auto_full','auto':'strict_auto_service',
             'literal':'strict_raw','written':'strict_rewritten','date':'strict_time'}
MATCHED=('direct_actor','direct_statistical')
MAIN=('always','fixed','majority')
ORIGINAL=(PRIOR,PRIMARY)


def source(t,s):
    a=result(STUDY,t,s);b=result(PAIR,t,s)
    methods={k:pick(a,alias)for k,alias in COMPARISONS.items()}
    methods.update({k:pick(b,k)for k in MATCHED})
    return methods


def scenarios(t,s):
    base=origin(t,s,PRIMARY)
    yield PRIOR,dict(p=origin(t,s,PRIOR)['p']),('always',)
    yield PRIMARY,dict(p=base['p']),('always',)
    for key,val in source(t,s).items():
        strict(base,val)
        yield key,val,POLICIES if key==INCUMBENT else MAIN


def run_key(t,s,label,q,item,policy):
    # Rejections retain the exact strong baseline. Queries and observations stay charged.
    if t not in informative():
        assert np.array_equal(q['p'],item['p'])
        preds=np.stack([q['pred']]*len(METHODS))
        return absent(q),dict(issued=preds,before=preds,after=preds,fraction=np.zeros_like(q['pred'],float))
    row=forecast(t,s,q['p'],item['p'],policy)
    p=row.pop('p');a=row['issued'][BASE]
    if label in ORIGINAL:
        v=absent(q|dict(p=p,pred=a))
    else:
        v=item|dict(p=p,pred=a,step=abs(p-q['p']).max(-1))
        strict(q,v)
    if label in (*ORIGINAL,INCUMBENT) and policy=='always'and s==CLOSE:
        ref=check_panel(t);idx=list(ref['arms']).index(label)
        for j,key in enumerate(METHODS):np.testing.assert_array_equal(row['issued'][j],ref[key][idx])
    return v,row


def note(name,s):return ROOT/name/s/'complete.json'


def store_one(t,s,panel,trial,cfg):
    path=note(trial,s).parent/(t+'.npz')
    file=path.with_suffix('.json')
    if path.exists():
        with np.load(path,allow_pickle=False)as x:
            assert set(x)==set(panel)
            for k in panel:np.testing.assert_array_equal(x[k],panel[k])
    else:save_npz(path,**panel)
    meta=dict(config=digest(cfg),hash=sha(path))
    if file.exists():assert read(file)==meta
    else:publish(file,meta)


def settle(name,s,cfg,tic):
    sources={}
    for t in TASKS:
        f=note(name,s).parent/(t+'.json');p=f.with_suffix('.npz')
        assert read(f)==dict(config=digest(cfg),hash=sha(p))
        sources[t]=sha(f)
    m=note(name,s)
    item=dict(spec=cfg,histories=sources,fixed=sha(snapshot(name,s)))
    if m.exists():assert read(m)['inputs']==item
    else:publish(m,dict(inputs=item,seconds=monotonic()-tic,utc=utc()))


def load(name,t,s):
    f=note(name,s);rec=read(f)['inputs']
    x=result(name,t,s)
    assert rec['fixed']==sha(snapshot(name,s))
    meta=f.parent/(t+'.json');path=meta.with_suffix('.npz')
    assert rec['histories'][t]==sha(meta)and read(meta)['hash']==sha(path)
    with np.load(path,allow_pickle=False)as a:d=dict(a)
    for k in ('ids','arms'):np.testing.assert_array_equal(x[k],d[k])
    np.testing.assert_array_equal(x['pred'],d['issued'][:,BASE])
    return x|d


def describe(name):
    tic=monotonic()
    f=note(name,CLOSE);m=f.parent/'descriptive.json'
    if m.exists():
        assert read(m)['source']==sha(f)
        return
    by=defaultdict(list);rows=[];aggregates=[]
    for t in TASKS:
        d=load(name,t,CLOSE)
        y=training(t)[d['ix']]
        for ix,label in enumerate(d['arms']):
            for b,decoder in enumerate(METHODS):
                a=d['issued'][ix,b];p=d['p'][ix]
                r=metrics(d,y,a,p)
                z=dict(arm=label,decoder=decoder,task=t,n=len(y),**r)
                for k in ('asked','observed','step'):
                    z[k]=float((d[k][ix]>0).sum()/len(SEEDS))
                z['drift']=float((a!=d['pred'][ix]).sum()/len(SEEDS))
                rows.append(z)
                by[label,decoder].append(z)
    for label in d['arms']:
        out=dict(arm=label)
        for b,decoder in enumerate(METHODS):
            entries=by[label,decoder]
            assert len(entries)==len(TASKS)
            out[decoder]=float(np.mean([q['macro_f1']for q in entries]))
        for k in ('auroc','brier'):out[k]=float(np.mean([q[k]for q in entries]))
        for k in ('asked','observed','step'):out[k]=float(sum(q[k]for q in entries))
        print(label,*(round(out[k]*100,4)for k in (*METHODS,'auroc','brier')),round(out['step'],1),flush=True)
        aggregates.append(out)
    publish(m,dict(source=sha(f),table=table(f.parent/'summary.csv',rows),
                macro=table(f.parent/'total.csv',aggregates),seconds=monotonic()-tic,utc=utc()))


def experiment(name,s,cfg,choices=scenarios):
    tic=monotonic()
    def suite(t,phase):
        rows={};extras={}
        z=origin(t,phase,PRIMARY)
        for label,item,modes in choices(t,phase):
            for mode in modes:
                key=label if mode=='always'else label+'_'+mode
                assert key not in rows
                rows[key],extras[key]=run_key(t,phase,label,z,item,mode)
        all_={k:np.stack([v[k]for v in extras.values()])for k in next(iter(extras.values()))}
        store_one(t,phase,dict(all_,arms=list(rows),ids=z['ids']),name,cfg)
        print(t,len(rows),round(monotonic()-tic,1),flush=True)
        return rows
    freeze(name,s,cfg,suite,False)
    settle(name,s,cfg,tic)
    if s==CLOSE:
        review_calibration(name)
        describe(name)


def spec(s):
    return dict(code=sha(Path(__file__)),mechanism=sha(Path(value_carryover.__file__)),stage=s,
          automatic=sha(snapshot(STUDY,s)),paired=sha(snapshot(PAIR,s)),source=sha(SETUP),
          gain=sha(Path(gain.__file__)),base=sha(Path(value_trials.__file__)),
          policies=list(POLICIES),seed=SEED,seeds=list(SEEDS))


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=[CLOSE,TIME])
    s=parser.parse_args().stage
    experiment(TRIAL,s,spec(s))
