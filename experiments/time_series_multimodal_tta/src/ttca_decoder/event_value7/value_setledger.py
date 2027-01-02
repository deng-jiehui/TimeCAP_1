"""One earlier history per unique aggregate. Later actions earn rewards under a gate fixed on that history."""
from value_sethistory import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,DAY,Counter,defaultdict,REPO,data,digest,save_npz,OUT,POINT,WX,GROUP,CONTRACT,
    PAPER,TYPES,COLUMNS,LOCK,get,write_file,TRAIN,CLOSE,EARLY,prior,combine,eligible,subset_,SPEC,
    ROOT,PLAN,BASELINE,label,collect,infer,pay,ENOUGH,amounts,MAXIMUM,RIDGE,UNIT,TOL,possible,
    evaluate_actions,choose,price,vote,value,INITIAL,RAW,FIX,AUTO,POINTS,EFFECTS,key,lookup,
    identifier,services,mechanical,archive,trajectory,records,specification,note,write,scope,load,
    earlier,check,normalize)
from value_setrevise import TRUE,ABSENT,SHIFT,ARMS,INDEX,rows
from value_setdirect import FIRST,DIRECT,WRITTEN,VERSIONS,material,paired,DONE
import value_setrevise,value_sethistory

SUPPLEMENT=ROOT/'additional'
HISTORY=ROOT/'later'
FINAL=HISTORY/'prices.json'
LEARNED=(*EFFECTS,'hit')
ALIGNED=('p','through','index','ids')


def extra(t):
    accounted=set(earlier(t)[0])
    return sorted(set(r['code']for r in rows()if r['t']==t)-accounted-{''})


def join(base,appended):
    m,x=base
    n,y=appended
    if not n:return m,x
    assert m and y and set(m).isdisjoint(n)
    assert sorted(x)==sorted(y)==sorted((*LEARNED,*POINTS,*ALIGNED))
    for k in ALIGNED:np.testing.assert_array_equal(x[k],y[k])
    z={k:np.concatenate([x[k],y[k]],axis=1)for k in (*LEARNED,*POINTS)}
    z.update({k:x[k]for k in ALIGNED})
    return m+n,z


def config():
    return dict(ledger=sha(Path(__file__)),training=specification(),seed=SEED,signals=sha(INDEX),
       history=sha(note(INITIAL)),code=[sha(Path(m.__file__))for m in(value_setrevise,value_sethistory)])


def supplement():
    cfg=config()
    tic=monotonic()
    status=note(SUPPLEMENT)
    if not status.exists():
        files={};stats=[]
        for t in TASKS:
            ids=extra(t)
            if not ids:continue
            files[t],entries=write(SUPPLEMENT,t,ids,cfg,0)
            stats+=entries
            print(utc(),t,len(ids),'new',round(monotonic()-tic,2),flush=True)
        report=table(status.with_suffix('.csv'),stats)if stats else ''
        publish(status,dict(config=cfg,files=files,table=report,seconds=monotonic()-tic,utc=utc()))
    d=read(status)
    assert d['config']==cfg
    if d['table']:assert sha(status.with_suffix('.csv'))==d['table']
    return d


@lru_cache(7)
def merged(t):
    d=join(earlier(t),load(SUPPLEMENT,t,supplement()))
    assert all(r['code']in d[0]for r in rows()if r['t']==t and r['code'])
    return d


def align(t,h,phase):
    z=subset_(combine(t),h['index'])
    assert np.all(z['phase']==phase)and np.all(h['through']<z['times'])
    np.testing.assert_array_equal(z['ids'],h['ids'])
    np.testing.assert_array_equal(z['p'].mean(0),h['p'])
    return z


def progress(t,ids,h0,h1,a):
    z0=align(t,h0,0);z1=align(t,h1,1)
    assert z0['end'].max()<z1['times'].min()and z1['end'].max()<prior(t,CLOSE)['times'].min()
    np.testing.assert_array_equal(z1['ids'],prior(t,TRAIN)['ids'])
    d=evaluate_actions(z1,h1,a)
    assert np.all(h1['hit']<=np.isfinite(h0['value'][z1['ix']]))
    for j,c in enumerate(ids):
        valid=np.isfinite(h0['value'][z1['ix'],j]);g=d['delta'][:,j]
        yield dict(t=t,kind=lookup(c).kind,q=c,n=len(g),received=int(valid.sum()),
          read=int(h1['hit'][:,j].sum()),positive=float(a[j,1]),negative=float(a[j,0]),
          accepted=int(d['active'][:,j].sum()),changed=int(d['changed'][:,j].sum()),
          gain=float(d['gain'][:,j].sum()),correct=float(np.maximum(g,0.).sum()),
          harmed=float(-np.minimum(g,0.).sum()),net=float(g.sum()))


def history(t,meta):
    ids,h0=merged(t)
    f=HISTORY/(t+'.json');a=f.with_suffix('.npz')
    if not f.exists():
        tic=monotonic()
        scale=amounts(h0);h1=trajectory(t,h0['value'],1)
        write_file(a,h1|dict(coefficients=scale))
        rows_=list(progress(t,ids,h0,h1,scale))
        publish(f,dict(config=meta,file=sha(a),names=ids,summary=rows_,seconds=monotonic()-tic,utc=utc()))
    m=read(f)
    assert m['config']==meta and m['file']==sha(a)and m['names']==ids
    return sha(f),m['summary']


def later():
    tic=monotonic()
    supplement()
    cfg=config()|dict(additions=sha(note(SUPPLEMENT)))
    if not FINAL.exists():
        rows_=[];files={}
        for t in TASKS:
            if t not in eligible():continue
            files[t],stats=history(t,cfg)
            rows_.extend(stats)
            print(utc(),t,len(stats),round(monotonic()-tic,2),flush=True)
        publish(FINAL,dict(config=cfg,table=table(FINAL.with_suffix('.csv'),rows_),
          files=files,utc=utc(),seconds=monotonic()-tic))
    d=read(FINAL)
    assert d['config']==cfg and d['table']==sha(FINAL.with_suffix('.csv'))
    return d


@lru_cache(7)
def account(t):
    ids,h0=merged(t)
    check_,h1=load(HISTORY,t,later())
    assert ids==check_ and ids
    np.testing.assert_array_equal(amounts(h0),h1['coefficients'])
    return ids,h0,h1


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=('prefix','forward'))
    a=p.parse_args()
    if a.step=='prefix':supplement()
    else:later()
