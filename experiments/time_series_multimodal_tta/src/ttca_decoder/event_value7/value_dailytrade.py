"""Fresh-issue decisions and same-request archive deletions. No scores outside calibration."""
from value_dailyorders import (HOME,EARLY,TRAIN,CLOSE,SEED,SEEDS,TASKS,SETUP,DAY,monotonic,utc,Path,sha,
    digest,np,publish,save_npz,table,ArgumentParser,lru_cache,read,informative,state,Counter,defaultdict,
    DIM,PLANNED,TODAY,SCHEDULED,CAUSES,receipt,catalog,volume,final,AUTO,RAW,WAYS,ids,counts,admission,
    decisions,assign,catalogue,ALONE,PREFERRED,ROBOT,take,possible,bids,LEARN,FIX,ROUTES,PRIOR,PRIMARY,
    CLOUD,base,metadata,PHASES,OFFER,BOOK,POLICY,CONTENT,HEADER,READ,offers,paid,orders,reserve,CELLS,
    TARGETS,stored,evaluate_reader,MAXIMUM,FOCUS,EQUATE,OLD,plans)
from value_bodytrade import (absent,delivery,received,strict,summarize,verify_pair,freeze,mark,
    pick,result,review_calibration,CHECKS,CONTROL,TITLE,REFIT)
from value_bodyresponse import evaluate_keys
import value_bodytrade,value_dailyorders,value_dailyvoice,value_dailyoffers

TRIAL='dailytrade'
LEDGER=OFFER/'spent'
REMOVE='removed'
ORIGINAL='unscaled'


def response(t,s,name):
    d=volume(t,s);j=offers(t,s)[name]
    z=state(t,s);p=z['p'].mean(0)
    np.testing.assert_array_equal(d['ix'],z['ix'])
    if t not in informative():
        assert j.shape[1]==0
        null=np.zeros((*j.shape,p.shape[-1]))
        return j,dict.fromkeys(('',CONTROL,TITLE,REFIT,ORIGINAL),(null,np.zeros(2,bool)))
    obj=stored(t,CONTENT);blind=stored(t,HEADER)
    out={'':(evaluate_reader(obj,p,j,d[CONTENT]),obj['gate'])}
    if name!=TODAY:
        out.update({TITLE:(evaluate_reader(obj,p,j,d[HEADER]),obj['gate']),
                    REFIT:(evaluate_reader(blind,p,j,d[HEADER]),blind['gate']),
                    ORIGINAL:(evaluate_keys(obj,p,j,d[CONTENT]),np.ones(2,bool))})
    return j,out


def combine(t,k,z,s,label,q,model):
    d=volume(t,s);p=z['p'].mean(0)
    use=TODAY if label.endswith('_'+OLD)else SCHEDULED
    j,x=model[use]
    hit,unfiltered,change=received(q,j,*x[''],p)
    yield label,j,hit,change
    if label not in FOCUS:return
    yield label+'_'+CONTROL,j,hit,unfiltered
    for tag in (TITLE,REFIT,ORIGINAL):
        got,unrestricted,delta=received(q,j,*x[tag],p)
        np.testing.assert_array_equal(hit,got)
        yield label+'_'+tag,j,hit,(unrestricted if tag==ORIGINAL else delta)
    old,v=model[TODAY]
    got,_,delta=received(q,old,*v[''],p)
    assert not (got&~hit).any()
    same=take(j,q)==take(old,q)
    np.testing.assert_array_equal(delta[same],change[same])
    if (~same).any():assert d['planned'][take(j,q)[~same]].all()
    yield label+'_'+REMOVE,old,got,delta


def forecast(t,s):
    roster=final()[t];d=volume(t,s)
    models={name:response(t,s,name)for name in CAUSES}
    suite={};ledger=[]
    for k in ROUTES:
        z=base(t,s,k);suite[k]=absent(z);strict(z,suite[k])
        decisions_=plans(t,s,k)
        for label,q in decisions_.items():
            for nick,j,hits,edits in combine(t,k,z,s,label,q,models):
                tag=k+'_'+nick
                assert tag not in suite
                a=delivery(z,q,q>=0,hits,edits)
                suite[tag]=a
                summary=summarize(t,tag,z,roster,q,j,a)
                ix=take(j,q)[hits];extra=d['planned'][ix]
                assert len(ix)==summary['hits']
                ledger.append(summary|dict(announcements=int(extra.sum()),changes_on_announcements=int(
                    (extra&(a['step'][:,hits]>0).any(0)).sum()),documents=len(np.unique(d['owner'][ix]))))
        for left,right in EQUATE.items():
            suffixes=('',)if right not in FOCUS else ('',CONTROL,TITLE,REFIT,ORIGINAL,REMOVE,OLD)
            for tag in suffixes:
                group=TODAY if tag in (REMOVE,OLD)else SCHEDULED
                suffix='_'+tag if tag else ''
                verify_pair(suite[k+'_'+left+suffix],suite[k+'_'+right+suffix],models[group][0])
        for arm in TARGETS:
            for tag,parts in CELLS.items():
                prefix=k+'_'+arm+'_'+tag+'_'
                names=[prefix+r+'_common'for r in parts]
                for other in names[1:]:verify_pair(suite[names[0]],suite[other],models[SCHEDULED][0])
    dest=LEDGER/s/(t+'.json')
    if dest.is_file():assert read(dest)==ledger
    else:publish(dest,ledger)
    return suite


def config(s):
    return dict(stage=s,script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),prior=sha(orders(s)),
          cap=float(MAXIMUM),training=sha(POLICY),index=sha(paid(s)),supplies=sha(receipt(s)),
          source=[sha(Path(m.__file__))for m in (value_bodytrade,value_dailyorders,value_dailyvoice,value_dailyoffers)])


def run(s):
    tic=monotonic()
    freeze(TRIAL,s,config(s),forecast,False)
    f=LEDGER/s/'complete.json';artifact=sha(mark(TRIAL,s))
    if not f.exists():
        rows=[row for t in TASKS for row in read(f.parent/(t+'.json'))]
        publish(f,dict(trial=artifact,table=table(f.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))
    assert read(f)['trial']==artifact and read(f)['table']==sha(f.with_suffix('.csv'))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES);run(p.parse_args().stage)
