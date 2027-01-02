"""Isolate the model decision from predicted utility, fallback to automatic, and rewording."""
from value_replyorder import (np,digest,sha,Path,publish,table,SEED,SEEDS,ArgumentParser,monotonic,
        read,utc,lru_cache,TASKS,CLOSE,PREP,PRIMARY,PRIOR,CLOUD,ARMS as PREVIOUS,PEER,EARLY,FEWER,EARLY_SAME,
        FORCE,ALWAYS,STOP_FREE,TRUST,ASSIGNMENTS,COMMON,TWO,FACTUAL,HIDDEN,BACKWARD,WORDS,RETRY,
        orders as original,TICKET,prior,STATS,LOG,initial_plan,supplement,NO,enabled,choose,read_query)
from value_marginfeedback import revised,dest,FINAL,LOCK,SPACE,load,STUDY
from value_replytrain import revised as old_revised
from value_replytopic import headings,READY
import value_replyorder,value_marginfeedback,value_marginledger

TRIAL='marginorder'
DIR=SPACE/'reserve'
NOTE=DIR/'complete.json'
RAW='before_feedback'
HISTORIC='published_peer'
BLIND='blind_price_same_dates'
GIVE='fill_with_auto'
TAKE='force_decision'
ARMS=(*PREVIOUS,RAW,HISTORIC,BLIND,GIVE,TAKE)


def fee(t):
    z=prior(t,CLOSE)
    if not enabled(t):
        a=np.empty((len(z['ids']),0))
        return a,a,np.empty((0,2))
    m=load(t)
    np.testing.assert_array_equal(m['ids'],z['ids'])
    return m['effects'][:,:,0],m['previous'],m['alpha']


def schedule(t,d,base,old):
    price,earlier,scale=fee(t)
    q,raw,slots,refused,rows=initial_plan(t,d,base,price)
    extra,common=supplement(q,raw,slots,refused,price,earlier)
    q.update(extra)
    first=initial_plan(t,old,base,price)[0]
    prev,a=original(t)
    np.testing.assert_array_equal(scale,a)
    q[RAW]=first[TRUST]
    q[HISTORIC]=prev[PEER]
    q[BLIND]=np.where(q[TRUST]>=0,prev[PEER],NO)
    q[GIVE]=np.where(q[TRUST]>=0,q[TRUST],q[PEER])
    # Separate spending at every opportunity from spending at every positive price.
    q[TAKE]=np.where(q[TRUST]>=0,q[TRUST],np.where(q[PEER]>=0,q[PEER],prev[PEER]))
    assert set(q)==set(ARMS)
    np.testing.assert_array_equal(q[GIVE]>=0,q[PEER]>=0)
    np.testing.assert_array_equal(q[TAKE]>=0,slots)
    np.testing.assert_array_equal(q[BLIND]>=0,q[TRUST]>=0)
    assert all(np.all((u>=NO)&(u<price.shape[1]))for u in q.values())
    for r in rows:
        i=r['i']
        r['any_support']=int(np.any(price[i]>0.))
        r['fields']=int((price[i]>0).sum())
        r['would_buy']=int(q[PEER][i])
        r['requested']=int(r['request']>=0)
    return q,scale,rows


def schema():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),forecast=PRIMARY,arms=list(ARMS),
        history=sha(LOG),effects=sha(LOCK),decisions=sha(dest(FINAL)),previous=sha(TICKET),paid=sha(STUDY),
        files=[sha(Path(m.__file__))for m in (value_replyorder,value_marginfeedback,value_marginledger)])


def plan():
    tic=monotonic()
    if NOTE.exists():readback();return
    src=schema()
    d=revised();base=read_query(CLOSE);p=old_revised()
    out={};rows=[]
    for t in TASKS:
        z=prior(t,CLOSE)
        q,a,audit=schedule(t,d[t],base[t],p[t])
        out[t]=dict(ids=digest(z['ids'].tolist()),context=digest(z['p'].tolist()),
                 strength=a.tolist(),orders={k:q[k].tolist()for k in ARMS})
        rows+=audit
        print(utc(),t,{k:int((q[k]>=0).sum())for k in (*TWO,HIDDEN+WORDS,BACKWARD+WORDS,FORCE,RAW,PEER)},flush=True)
    publish(NOTE,dict(config=src,entries=out,hash=digest(out),actions=table(NOTE.with_suffix('.csv'),rows),
          seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def readback():
    d=read(NOTE)
    assert d['config']==schema()and d['hash']==digest(d['entries'])
    assert d['actions']==sha(NOTE.with_suffix('.csv'))
    return d['entries']


def orders(t):
    z=prior(t,CLOSE);d=readback()[t]
    assert d['ids']==digest(z['ids'].tolist())and d['context']==digest(z['p'].tolist())
    return {k:np.array(v,int)for k,v in d['orders'].items()},np.array(d['strength'],float).reshape(-1,2)


if __name__=='__main__':
    ArgumentParser().parse_args()
    plan()
