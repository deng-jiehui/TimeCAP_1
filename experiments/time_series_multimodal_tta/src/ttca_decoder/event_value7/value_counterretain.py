"""Study the original rejection rule and one minimal alternative, including re-estimated search prices."""
from value_counterboard import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,re,HOUR,MINUTE,write_file,GROUP,CONTRACT,MARKET,POINT,WX,
    PAPER,CLOCKS,ZONE,KEEP,fields,folder,eligible,prior,combine,TRAIN,CLOSE,EARLY,ORDER,PUBLIC,SPEC,digest,
    TRUE,ABSENT,SHIFT,PLAIN,ALL,OPEN,MIN,HOME,PREVIOUS,POLICIES,STANDARD,items,EXTEND,
    batches,subset_,pay,evaluate_actions,amounts,price,MAXIMUM,RIDGE,TOL,ENOUGH,accepted,
    BIN,SHEET,LEDGER,AUTO,MACHINE,BEFORE,ANY,TERM,QUERY,PAIR,MANUAL,SIDES,SUBJECTS,DIRECT,INTERESTS,
    sheet,history,update)
from value_setorder import (PRIMARY,PRIOR,CLOUD,BENCH,AUTOREPORT,COMP,ALWAYS,REDACT,DELAY,
    starting,state,possible,prediction,strict,absent,mark,freeze,metadata,review_calibration,evaluate,reserve)
from value_pressreader import correct,posterior
from value_incrementcontrol import read_value
import value_counterboard,value_setorder,value_pressreader,value_incrementcontrol,value_trials

TRIAL='counterfields'
DEST=BIN/'decision'
TOP='leading'
PAIRWISE='within'
LEAD='_leading'
FORCED='mandatory'
FLAT='untrained'
MATCH='same_day'
CONTROL='same_opportunity'
UNEVEN='limited'
NOACTION='reverted'
REPLAY='replayed'
CHECK=(TOP,PAIRWISE)
BUYS=(*INTERESTS,*SIDES,FORCED,FLAT,MATCH,CONTROL)
SUPPORT=(*BUYS,ALWAYS,REDACT,DELAY,UNEVEN,NOACTION,REPLAY)
GUIDE=(*SUPPORT,*(k+LEAD for k in SUPPORT))
EQUAL='common'
REF='common_auto'


def questions():
    return [','.join([TRUE,PRIOR,PRIMARY,AUTO,MACHINE,MATCH,PAIR,TRUE+LEAD,ABSENT,PLAIN,SHIFT,PREVIOUS,
                  QUERY,TERM,STANDARD]),TERM+','+QUERY,EQUAL+','+REF,TRUE+DIRECT+','+PLAIN+DIRECT]


def details():
    return [','.join([TRUE,BEFORE,FORCED,FLAT,ALWAYS,REDACT,DELAY,UNEVEN,NOACTION,REPLAY,CONTROL,ANY,
             MANUAL,TRUE+DIRECT]),TRUE+LEAD+','+PAIR+LEAD+','+PRIMARY+','+AUTO+LEAD,
             MACHINE+','+MACHINE+LEAD,REPLAY+','+TRUE+LEAD]


def direction(p,x,alternative):
    assert alternative in CHECK and len(p)==len(x)and p.shape[-1]==x.shape[-1]
    if x.ndim==3:p=p[:,None,:]
    i=p.argmax(-1)
    if alternative==PAIRWISE:
        # Keep the more likely of the two queried outcomes as the reference, including in three-way tasks.
        # Zero x is returned unchanged, not an opportunity to select a new outcome.
        j=np.where(x!=0.,p,-np.inf).argmax(-1)
    else:j=np.broadcast_to(i,x.shape[:-1])
    out=np.take_along_axis(x,j[...,None],axis=-1)[...,0]
    return np.sign(out)


def trained(t,rule):
    z=combine(t);h=history(t)
    a=subset_(z,h['index'])
    x=h['shift'];top=direction(h['p'],x,TOP)
    np.testing.assert_array_equal(top,h['sign'])
    np.testing.assert_array_equal(a['ids'],h['ids'])
    pair=direction(h['p'],x,rule)
    assert not np.any((pair!=top)&(top!=0))
    if x.shape[-1]==2:np.testing.assert_array_equal(pair,top)
    return a,h|dict(sign=pair)


def opportunity(t,target,rule):
    a,h=trained(t,rule)
    assert np.max(a['end'])<target['times'].min()
    w=amounts(h)
    real=accepted(a,h)
    raw=evaluate_actions(a,h,np.ones_like(w))
    z=target['p'].mean(0)
    return price(real,z,h['p']),price(raw,z,h['p']),w,real


def orders(book,allowed,score,direct):
    by=book['options'];refs=book['references']
    action={k:reserve(score,by[k],allowed)for k in INTERESTS}
    original=action[TRUE]
    paid=original>=0
    for k in SIDES:
        action[k]=np.asarray([refs[k][str(i)]if i>=0 else -1 for i in original],int)
    action[FORCED]=reserve(score,by[TRUE],np.ones_like(allowed),True)
    action[FLAT]=reserve(direct,by[TRUE],allowed)
    action[MATCH]=reserve(score,by[AUTO],paid,True)
    action[CONTROL]=reserve(score,by[MACHINE],paid,True)
    for k in (*SIDES[:-1],MATCH,CONTROL):
        np.testing.assert_array_equal(action[k]>=0,paid)
    assert set(action)==set(BUYS)
    return action


def policy(t,s,rule):
    z=prior(t,s);n=len(z['ids']);allowed=possible(z)
    rows=[]
    if t not in eligible():
        score=raw=np.empty((n,0));a=np.empty((0,2))
        plan={k:np.full(n,-1,int)for k in BUYS}
    else:
        book=sheet()[t]
        score,raw,a,h=opportunity(t,z,rule)
        plan=orders(book,allowed,score,raw)
        for j,r in enumerate(book['ids']):
            g=h['delta'][:,j]
            rows.append(dict(t=t,rule=rule,code=j,kind=r['kind'],gain=float(h['gain'][:,j].sum()),
                net=float(g.sum()),use=int(h['active'][:,j].sum()),lower=float(a[j,0]),upper=float(a[j,1]),
                eligible=int((allowed&(score[:,j]>0)).sum()),requests=int((plan[TRUE]==j).sum())))
    return plan|dict(ids=z['ids'],a=a,score=score,raw=raw,allowed=allowed),rows


def manifest(s):return DEST/s/'orders.json'


def config(s):
    return dict(script=sha(Path(__file__)),stage=s,trial=TRIAL,seed=SEED,seeds=list(SEEDS),
      preflight=metadata(s),train=sha(LEDGER),sheet=sha(SHEET),source=sha(mark(COMP,s)),
      effects=questions(),controls=details(),parents=[sha(Path(m.__file__))for m in
         (value_counterboard,value_setorder,value_pressreader,value_incrementcontrol,value_trials)])


@lru_cache(2)
def reserve_all(s):
    assert s in (CLOSE,'review')
    f=manifest(s);cfg=config(s)
    if not f.exists():
        tic=monotonic()
        files={};rows=[]
        for t in TASKS:
            for mode in CHECK:
                p=f.parent/(t+'_'+mode+'.json')
                a=p.with_suffix('.npz')
                if not p.exists():
                    d,log=policy(t,s,mode)
                    write_file(a,d)
                    publish(p,dict(cfg=cfg,hash=sha(a),log=log))
                v=read(p)
                assert v['cfg']==cfg and v['hash']==sha(a)
                files[p.name]=sha(p);rows.extend(v['log'])
            print(utc(),t,s,round(monotonic()-tic,2),flush=True)
        publish(f,dict(cfg=cfg,files=files,report=table(f.with_suffix('.csv'),rows),
                utc=utc(),seconds=monotonic()-tic))
    u=read(f)
    assert u['cfg']==cfg and u['report']==sha(f.with_suffix('.csv'))
    return u


@lru_cache(28)
def ordered(t,s,mode):
    f=manifest(s).parent/(t+'_'+mode+'.json');p=f.with_suffix('.npz')
    assert sha(f)==reserve_all(s)['files'][f.name]and sha(p)==read(f)['hash']
    with np.load(p,allow_pickle=False)as q:x=dict(q)
    np.testing.assert_array_equal(x['ids'],prior(t,s)['ids'])
    return x


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review'))
    print(utc(),reserve_all(p.parse_args().stage)['seconds'])
