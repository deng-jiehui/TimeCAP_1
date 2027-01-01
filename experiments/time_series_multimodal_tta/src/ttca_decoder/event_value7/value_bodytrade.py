"""Date-matched deployment. Predictions, retrieval accounting and interventions are saved before scoring."""
from value_bodyorders import (HOME,SEED,SEEDS,TASKS,Path,sha,publish,read,monotonic,utc,np,CLOSE,
    PHASES,ROUTES,PRIOR,PRIMARY,CLOUD,base,plans,note as orders,ArgumentParser,Counter,TRAIN,table,
    PREFERRED,ALONE,ROBOT,TARGETS,CELLS,SECOND,final,informative)
from value_bodypolicy import records,decisions,direction,take,WAYS,AUTO,PRICED
from value_meaningterms import checked,manifest
from value_bodyresponse import apply,CONFIG
from value_bodyheader import note as headings,test as header
from value_trials import freeze,mark,pick,result,review_calibration,strict
from value_backcast import delivery,absent
import value_bodyorders,value_bodyheader,value_bodyresponse,value_bodypolicy,value_meaningterms

TRIAL='bodytrade'
LEDGER=HOME/'spent'
MAIN=(PREFERRED,ALONE,ROBOT,'paired','matched','forced','robot','opportunity')
PAIRS={PREFERRED:'paired',ALONE:'matched','forced':'robot',ROBOT:'volume'}
TITLE='header'
REFIT='trained_header'
CHECKS=(TITLE,REFIT)
CONTROL='use'


def received(q,offers,edits,approval,p):
    # All materials are precomputed offline. Only the single reserved passage enters the decision.
    assert offers.shape==edits.shape[:2] and np.all(q>=-1)
    got=take(offers>=0,q)
    x=take(edits,q)
    assert not x[~got].any()
    signed=direction(p,x[:,None])[:,0]
    allow=decisions(approval,signed)
    return got,x,np.where(allow[:,None],x,0.)


def summarize(t,arm,z,r,q,fragments,out):
    request=q>=0;hit=out['observed'][0]
    changed=(out['step']>0).any(0)
    different=(out['pred']!=z['pred']).any(0)
    assert not ((changed&~hit)|(hit&~request)|(different&~changed)).any()
    np.testing.assert_array_equal(hit,take(fragments>=0,q))
    source=Counter(r[j]['author']for j in q[request])
    seen=take(fragments,q)[hit]
    assert np.all(seen>=0)
    return dict(task=t,arm=arm,n=len(q),skipped=int((~request).sum()),requested=int(request.sum()),
                machine=sum(n for a,n in source.items()if a in AUTO),
                own=sum(n for a,n in source.items()if a in WAYS),
                hits=len(seen),distinct=len(np.unique(seen)),misses=int((request&~hit).sum()),
                retained=int((hit&~changed).sum()),moved=int(changed.sum()),flips=int(different.sum()))


def verify_pair(a,b,fragments):
    x=a['request'][0];y=b['request'][0]
    np.testing.assert_array_equal(x>=0,y>=0)
    np.testing.assert_array_equal(a['observed'],b['observed'])
    twin=take(fragments,x)==take(fragments,y)
    # No direct path from a query string or issuer to the classifier.
    for k in ('p','pred','step'):np.testing.assert_array_equal(a[k][:,twin],b[k][:,twin])


def data(t,s):
    roster,d=checked(SECOND,t,s)
    assert roster==final()[t]
    np.testing.assert_array_equal(d['ix'],base(t,s,PRIOR)['ix'])
    fr=d['result'];h=records(t)
    if not h:
        assert t not in informative() and not (fr>=0).any()
        empty=np.zeros((*fr.shape,base(t,s,PRIOR)['p'].shape[-1]))
        return roster,fr,empty,dict.fromkeys(CHECKS,empty),np.zeros(2,bool)
    assert max(h['mature'])<min(d['clock'])
    return roster,fr,apply(t,s,fr),header(t,s,fr),h['gate']


def forecast(t,s):
    roster,fr,full,controls,gate=data(t,s)
    suite={};ledger=[]
    for k in ROUTES:
        z=base(t,s,k)
        suite[k]=absent(z)
        strict(z,suite[k])
        p=z['p'].mean(0)
        arms=plans(t,s,k)
        for label,q in arms.items():
            name=k+'_'+label
            got,all_,edit=received(q,fr,full,gate,p)
            stages={name:edit}
            if label in MAIN:
                stages[name+'_'+CONTROL]=all_
                for tag in CHECKS:
                    seen,_,change=received(q,fr,controls[tag],gate,p)
                    np.testing.assert_array_equal(seen,got)
                    stages[name+'_'+tag]=change
            for nick,step in stages.items():
                assert nick not in suite
                out=delivery(z,q,q>=0,got,step)
                suite[nick]=out
                ledger.append(summarize(t,nick,z,roster,q,fr,out))
        for a,b in PAIRS.items():
            for tag in ('','_'+CONTROL,'_'+TITLE,'_'+REFIT):
                if tag and not (a in MAIN and b in MAIN):continue
                verify_pair(suite[k+'_'+a+tag],suite[k+'_'+b+tag],fr)
        for which in TARGETS:
            for group,items in CELLS.items():
                names=[k+'_'+which+'_'+group+'_'+name+'_common'for name in items]
                for other in names[1:]:verify_pair(suite[names[0]],suite[other],fr)
    f=LEDGER/s/(t+'.json')
    if f.exists():assert read(f)==ledger
    else:publish(f,ledger)
    return suite


def config(s):
    return dict(stage=s,seed=SEED,seeds=list(SEEDS),before=sha(orders(s)),reader=sha(CONFIG),
           proposals=sha(PRICED),passages=sha(manifest(SECOND,s)),metadata=[sha(headings(q))for q in (TRAIN,s)],
           script=sha(Path(__file__)),main=PRIMARY+'_'+PREFERRED,
           code=[sha(Path(m.__file__))for m in (value_bodyorders,value_bodyheader,value_bodyresponse,
                  value_bodypolicy,value_meaningterms)])


def run(s):
    tic=monotonic()
    freeze(TRIAL,s,config(s),forecast,False)
    f=LEDGER/s/'complete.json'
    artifact=sha(mark(TRIAL,s))
    if not f.exists():
        rows=[row for t in TASKS for row in read(f.parent/(t+'.json'))]
        publish(f,dict(trial=artifact,table=table(f.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))
    assert read(f)['trial']==artifact and read(f)['table']==sha(f.with_suffix('.csv'))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    run(p.parse_args().stage)
