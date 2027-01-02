"""One forward ledger per exact external question. Keep full and failed deliveries in every denominator."""
from value_crossreader import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,PANEL,scope,calendar,TRAINED,MISPAIRED,AVERAGE,
    AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,estimates,inputs,regions,SPEC,combine,prior,
    TRAIN,EARLY,CLOSE,batches,subset_,possible,pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,
    REDACT,ALWAYS,starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,
    FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,control,normal,shift,fit_step,
    SUMMARY,run,credit,witnesses)
from value_soloarchive import (weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,
    evaluate_actions,infer,unique_int)
import value_crosscredit,value_crossforecast,value_actionloss,value_assimilate,value_casereturn
import value_topicvalue,value_replyorder,value_purchases
from value_crossreader import (BRIDGE,DIRECT,FALSE,REVERSE,FALLBACK,PLANS,TICKET,STORE,TERMS,SIZE,
     indices,claims,slide,foundation,update,test_pair,matrix,forecast,spec as rules)
import value_crossreader

PRESERVE=(BRIDGE,DIRECT)
COMMON=('cal','end','ids','through','checked')
LEVELS=('scale',)
OPTIONAL=(*TERMS,'ready','weights','returned','valid')


def flag(kind):return TICKET/kind/'complete.json'
def ticket(kind,t):return TICKET/kind/(t+'.json')
def bill(kind,t):return STORE/kind/(t+'.npz')


@lru_cache(2)
def spec(kind):
    assert kind in PRESERVE
    return dict(code=sha(Path(__file__)),control=kind,parameters=rules(),seed=SEED,seeds=list(SEEDS),
         estimators=list(PRESERVE),shared=list(COMMON),secondary=list(OPTIONAL))


def forward(t,kind):
    tic=monotonic();sheet=indices(t);cases=[];f=ticket(kind,t);st=spec(kind)
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        for start in range(0,len(sheet),SIZE):
            a=sheet[start:start+SIZE]
            cases.append(matrix(t,a,kind))
        for item in cases:
            for col in COMMON:np.testing.assert_equal(item[col],cases[0][col])
        h={k:cases[0][k]for k in COMMON}
        np.testing.assert_equal(h['ids'],prior(t,TRAIN)['ids'])
        assert h['end'].max()<prior(t,CLOSE)['times'].min()
        h.update({k:np.concatenate([v[k]for v in cases],axis=1)for k in OPTIONAL})
        h['scale']=np.concatenate([v['scale']for v in cases])
        h['book']=sheet
        assert h['gain'].shape==(len(h['ids']),len(sheet))
        assert not np.any(h['active']&~h['ready'])and np.all(h['valid']|~h['ready'])
        assert not np.any(h['valid']&~h['returned'])
        score=h['gain'].sum(0);net=h['delta'].sum(0)
        available=(h['active'].sum(0)>=ENOUGH)&(score>PREMIUM)&(net>=-1.e-9)
        stats=dict(task=t,kind=kind,dates=len(h['ids']),trials=len(sheet),
                  report=int(h['returned'].sum()),usable=int(h['valid'].sum()),
                  responded=int(h['ready'].sum()),retained=int((h['ready']&~h['active']).sum()),
                  moved=int(h['active'].sum()),changes=int(h['changed'].sum()),
                  nonnegative=int(available.sum()),seconds=monotonic()-tic)
        write_file(bill(kind,t),h)
        publish(f,dict(spec=st,task=t,data=sha(bill(kind,t)),stats=stats,utc=utc()))
    d=read(f)
    assert d['spec']==st and d['task']==t and d['data']==sha(bill(kind,t))
    print(utc(),t,kind,d['stats']['trials'],d['stats']['nonnegative'],round(d['stats']['seconds'],2),flush=True)
    return d


@lru_cache(2)
def complete(kind):
    started=monotonic();f=flag(kind);cfg=spec(kind)
    if not f.exists():
        rows=[];files={}
        for t in TASKS:
            if t in eligible():
                d=forward(t,kind)
                rows.append(d['stats'])
                files[t]=sha(ticket(kind,t))
        publish(f,dict(cfg=cfg,files=files,table=table(f.with_suffix('.csv'),rows),
                        utc=utc(),seconds=monotonic()-started))
    a=read(f);assert a['cfg']==cfg and a['table']==sha(f.with_suffix('.csv'))
    return a


@lru_cache(4)
def ledger(t,kind=BRIDGE):
    f=ticket(kind,t)
    assert flag(kind).exists()and sha(f)==complete(kind)['files'][t]
    assert read(f)['data']==sha(bill(kind,t))
    with np.load(bill(kind,t),allow_pickle=False)as a:z=dict(a)
    np.testing.assert_equal(z['book'],indices(t))
    return z


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--model',nargs='+',choices=PRESERVE,default=list(PRESERVE))
    for v in p.parse_args().model:print(utc(),v,complete(v)['seconds'])
