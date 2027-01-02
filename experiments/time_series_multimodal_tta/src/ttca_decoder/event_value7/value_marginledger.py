"""Reserve question-level experiences before observing the responses for the next period."""
from value_replymargin import (np,digest,sha,Path,publish,table,OUT,SEED,SEEDS,ArgumentParser,monotonic,
        read,utc,lru_cache,TASKS,TRAIN,CLOSE,PREP,LOG,Counter,PRIMARY,PRIOR,CLOUD,weights,EPSILON,ENOUGH,
        MAXIMUM,TOL,names,headings,possible,ALIGNED,prior,combine,enabled,ingredient,amounts,evaluate_actions,
        subset_,choose,price,options,offer,ABOUT,STATS,SPACE,STUDY,study,ALL,CENTRED,NAIVE,AVERAGE,
        STATIC,DO_NOTHING,elapsed,details,measure)
from value_replymatch import write_file,READY,WORDS,RETRY,read_query,resolve,revealed
from value_replyorder import TICKET,reservations
import value_replymargin,value_replyorder

LOCK=SPACE/'plan'/'complete.json'
FIELDS=('benefit','net','brier','decision_days','changes','average_flips')


def schema():
    return dict(script=sha(Path(__file__)),history=sha(STUDY),questions=sha(LOG),index=sha(ABOUT),
         rule=sha(TICKET),seeds=list(SEEDS),seed=SEED,columns=list(FIELDS),
         components=[sha(Path(m.__file__))for m in (value_replymargin,value_replyorder)])


def gains(t):
    z=prior(t,CLOSE);older,h=elapsed(t)
    a=amounts(ingredient(t,0))
    assert np.all(older['end']<min(z['times']))
    d=evaluate_actions(older,h,a)
    scores=np.zeros((len(z['ids']),len(a),len(FIELDS)))
    for j in np.flatnonzero(possible(z)):scores[j]=details(z,j,h,a,older['y'])
    active=price(d,z['p'].mean(0),h['p'])
    np.testing.assert_array_equal(a,np.asarray(reservations()[t]['strength']))
    return dict(effects=scores,previous=active,alpha=a,ids=z['ids'],prices=choose(scores[:,:,0]),
               opportunity=possible(z),date=z['times'])


def history(t):
    d=study();f=SPACE/(t+'.json')
    assert sha(f)==d['files'][t]
    return [v for v in read(f)['rows']if v['arm']==CENTRED]


def audited(t,d):
    h=headings(t);past=history(t)
    visits=[v for v in past if v['item']>=0]
    prev=read_query(CLOSE)[t]
    rows=[]
    for i in np.flatnonzero(d['opportunity']):
        k=str(i)
        m=prev[k];j,r=resolve(t,m[RETRY],m[RETRY+WORDS])
        u=d['effects'][i,:,0]
        old=int(d['prices'][i])
        count=int(np.count_nonzero(u>0))
        assert (old<0)==(not count)
        valid=bool(j>=0 and u[j]>0.)
        rows.append(dict(task=t,index=int(i),id=str(d['ids'][i]),time=int(d['date'][i]),
           support=count,requested=j,reason=r,profitable=int(valid),best=old,name=h[old]if old>=0 else '',
           score=float(u[old])if old>=0 else 0.,recorded=len(visits),
           gain=sum(v['gain']for v in visits),corrected=sum(v['net']for v in visits)))
    return rows


def run():
    if LOCK.exists():check();return
    tic=monotonic();cfg=schema()
    rows=[];files={}
    for t in TASKS:
        if not enabled(t):continue
        f=LOCK.parent/(t+'.json');g=f.with_suffix('.npz')
        if not f.exists():
            x=gains(t)
            write_file(g,x)
            publish(f,dict(spec=cfg,hash=sha(g),entries=audited(t,x)))
        v=read(f)
        assert v['spec']==cfg and v['hash']==sha(g)
        files[t]=sha(f);rows+=v['entries']
        print(utc(),t,len(v['entries']),sum(u['support']>0 for u in v['entries']),
           sum(u['profitable']for u in v['entries']),Counter(u['name']for u in v['entries']).most_common(3),flush=True)
    publish(LOCK,dict(spec=cfg,files=files,rows=table(LOCK.with_suffix('.csv'),rows),
            utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def check():
    a=read(LOCK)
    assert a['spec']==schema()and a['rows']==sha(LOCK.with_suffix('.csv'))
    return a


@lru_cache(7)
def load(t):
    d=check()
    f=LOCK.parent/(t+'.json');p=f.with_suffix('.npz')
    if t not in d['files']:return {}
    assert sha(f)==d['files'][t]and sha(p)==read(f)['hash']
    with np.load(p,allow_pickle=False)as r:return dict(r)


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
