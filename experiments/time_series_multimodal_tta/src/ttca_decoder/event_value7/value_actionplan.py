"""Reserve per-seed decisions before reading any current answer. Counterfactual schedules are fully paired."""
from value_actionfit import (DESK,MARKET,STAGES,SEED,SEEDS,TASKS,sha,Path,read,publish,digest,TRAIN,CLOSE,
         utc,np,ArgumentParser,Counter,monotonic,lru_cache,prior,check,catalog,cases,ANON,FULL,MODES,
         REVISION,SYSTEM,LIMIT,SPLIT,GAIN,FIX,PERMUTE,POLICIES,readback,group,RAW,LABELS,note,scores)
from value_actioncredit import table
from value_marginorder import orders as oldorders,NOTE as BASE,TRUST,PEER,HISTORIC,PRIOR,PRIMARY,CLOUD
from value_actionmarket import DRAFT
import value_actionfit,value_actionmarket,value_marginorder

TRIAL='actiontrained'
ROOT=DESK/'schedule'
ORDER=ROOT/'complete.json'
SELECTION='trained'
ANONYMOUS='masked_question'
NUMBERS='numeric_ridge'
TRANSFER='empirical'
PREV='earlier'
REFUSE='require_search'
ONE='only_agree'
EXCLUDE='without_generation'
PREFER='prefer_generated'
NOREWARD='prior_proposal'
LEFT='first_slot'
RIGHT='second_slot'
BUY='pay_unconditionally'
MATCH='same_day_'
EXACT=(RAW,PERMUTE,ANONYMOUS,NUMBERS,TRANSFER,PREV,PREFER)
BASELINES=(SELECTION,FIX,PERMUTE,RAW,ANONYMOUS,NUMBERS,TRANSFER,PREV,PREFER,ONE,LEFT,RIGHT)
ARMS=(*BASELINES,EXCLUDE,REFUSE,NOREWARD,BUY,*(MATCH+k for k in EXACT))
NO=-1


def model_inputs():
    learned=scores(FULL)
    redacted=scores(ANON)
    return {SELECTION:learned[GAIN],FIX:learned[FIX],RAW:learned[RAW],PERMUTE:learned[PERMUTE],
           ANONYMOUS:redacted[GAIN]}


def choices(items,x,linear):
    n=len(items);seeds=len(SEEDS)
    price=np.array([r['benefit']for r in items])
    past=np.array([r['checked']for r in items])
    written=np.array([r['verified']==r['j']for r in items])
    fresh=np.array([r['mode']==DRAFT for r in items])
    active=np.array([r['verified']for r in items])
    assert np.unique(active).size==1 and written.sum()<=1
    field=np.array([r['j']for r in items])
    gain=x[SELECTION]
    assert gain.shape==(seeds,n,2)
    def tile(v):return np.broadcast_to(v,(seeds,n)).copy()
    v={k:h.mean(-1)for k,h in x.items()}
    v[NUMBERS]=tile(linear)
    v[TRANSFER]=tile(price)
    v[PREV]=tile(past)
    v[ONE]=gain.min(-1)
    v[LEFT]=gain[:,:,0]
    v[RIGHT]=gain[:,:,1]
    # Prefix proposal instead of replacing a failed query by an unrelated field.
    v[PREFER]=tile(written.astype(float))
    assert set(v)==set(BASELINES)
    choices={};mandatory={}
    for k,d in v.items():
        assert np.isfinite(d).all()
        if k==TRANSFER and not np.any(price>0.):force=past.argmax()
        elif k==PREFER and not written.any():force=price.argmax()if price.max()>0. else past.argmax()
        else:force=None
        arg=d.argmax(-1)if force is None else np.full(seeds,force)
        mandatory[k]=field[arg]
        choices[k]=np.where(d.max(-1)>0.,mandatory[k],NO)
    selected=choices[SELECTION]
    choices[EXCLUDE]=np.full(seeds,NO,int)
    if (~fresh).any():
        free=np.where(fresh[None],-np.inf,v[SELECTION])
        choices[EXCLUDE]=np.where(free.max(-1)>0.,field[free.argmax(-1)],NO)
    choices[REFUSE]=mandatory[SELECTION]
    choices[BUY]=np.where(selected>=0,selected,mandatory[TRANSFER])
    for k in EXACT:choices[MATCH+k]=np.where(selected>=0,mandatory[k],NO)
    return choices,v


def book(t,idx,x,linear,requests):
    z=prior(t,CLOSE)
    q={k:np.full(z['pred'].shape,NO,int)for k in ARMS}
    checks=[];calls=[]
    for row in idx:
        items=[requests[j]for j in row]
        if items[0]['t']!=t:continue
        k=items[0];i=k['i']
        assert k['id']==z['ids'][i]and k['time']==z['times'][i]
        assert all(r['through']<k['time']for r in items)
        pick,values=choices(items,{k:v[:,row]for k,v in x.items()},linear[row])
        for arm,v in pick.items():q[arm][:,i]=v
        for j,seed in enumerate(SEEDS):
            a=pick[SELECTION][j]
            calls.append(dict(task=t,seed=seed,i=i,id=k['id'],choices=len(items),selected=int(a),paid=int(a>=0),
                gain=float(values[SELECTION][j].max()),hint=k['verified'],first=int(pick[LEFT][j]),
                second=int(pick[RIGHT][j]),peer=int(pick[MATCH+TRANSFER][j]),
                differs=int(a>=0 and a!=pick[MATCH+TRANSFER][j]),novel=int(pick[EXCLUDE][j]!=a)))
            checks.extend(dict(t=t,i=i,id=k['id'],seed=seed,field=v['j'],request=v['request'],mode=v['mode'],
                    **{m:float(u[j,index])for m,u in values.items()})for index,v in enumerate(items))
    old,a=oldorders(t)
    for k,existing in [(TRANSFER,PEER),(PREV,HISTORIC)]:
        np.testing.assert_array_equal(q[k],np.broadcast_to(old[existing],z['pred'].shape))
    q[NOREWARD]=np.broadcast_to(old[TRUST],z['pred'].shape).copy()
    for k in EXACT:np.testing.assert_array_equal(q[MATCH+k]>=0,q[SELECTION]>=0)
    np.testing.assert_array_equal(q[REFUSE]>=0,q[BUY]>=0)
    return dict(ids=digest(z['ids'].tolist()),before=digest(z['p'].tolist()),alpha=a.tolist(),
             q={k:v.tolist()for k,v in q.items()}),calls,checks


def schema():
    return dict(source=sha(Path(__file__)),models=[sha(note(m))for m in MODES],split=sha(SPLIT),
       seed=SEED,seeds=list(SEEDS),arms=list(ARMS),previous=sha(BASE),primary=SELECTION,
       inputs=sha(MARKET),paired=list(EXACT),code=[sha(Path(m.__file__))for m in
           (value_actionfit,value_actionmarket,value_marginorder)])


def run():
    tic=monotonic()
    if ORDER.exists():reserved();return
    cfg=schema();x=model_inputs()
    cal=catalog(CLOSE);linear=np.array(readback()['linear']);idx=group(cal)
    pieces={};calls=[];checks=[]
    for t in TASKS:
        d,q,tests=book(t,idx,x,linear,cal)
        pieces[t]=d;calls+=q;checks+=tests
        print(utc(),t,{k:(np.array(v)>=0).sum(-1).tolist()for k,v in d['q'].items()if k in
              (SELECTION,RAW,ANONYMOUS,PERMUTE,TRANSFER,FIX,NUMBERS)},flush=True)
    assert len(calls)==len(idx)*len(SEEDS)and len(checks)==len(cal)*len(SEEDS)
    publish(ORDER,dict(spec=cfg,entries=pieces,hash=digest(pieces),actions=table(ORDER.with_suffix('.csv'),calls),
        scores=table(ROOT/'scores.csv',checks),utc=utc(),seconds=monotonic()-tic))


@lru_cache(1)
def reserved():
    d=read(ORDER)
    assert d['spec']==schema()and digest(d['entries'])==d['hash']
    assert d['scores']==sha(ROOT/'scores.csv')and d['actions']==sha(ORDER.with_suffix('.csv'))
    return d['entries']


def orders(t):
    z=prior(t,CLOSE);d=reserved()[t]
    assert d['ids']==digest(z['ids'].tolist())and d['before']==digest(z['p'].tolist())
    return {k:np.array(v,int)for k,v in d['q'].items()},np.array(d['alpha'],float).reshape(-1,2)


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
