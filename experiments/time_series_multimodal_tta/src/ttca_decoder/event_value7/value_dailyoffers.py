"""Single-document search from the same newly available issues, before or after schedule expansion."""
from value_eventclock import (HOME,EARLY,TRAIN,CLOSE,STARTS,SEED,SEEDS,TASKS,SETUP,DAY,
    monotonic,utc,Path,sha,digest,np,data,publish,save_npz,table,ArgumentParser,lru_cache,read,
    normalize,informative,storage,state,Counter,defaultdict,DIM,PLANNED,TODAY,SCHEDULED,CAUSES,
    marker,receipt,catalog,volume)
from value_keywordclean import SECOND,LEDGER,final
from value_meaningterms import library,probes,receipt as queries,READY,AUTO,RAW,MECHANICAL,STANDARD,MARGINAL
from value_bodypolicy import WAYS,counts,admission,decisions,assign,catalogue
from value_bodyresponse import ids
from value_bodyorders import reserve,ALONE,PREFERRED,ROBOT,CELLS,TARGETS
from value_linecredit import take,possible,bids,LEARN,FIX
from value_linebatch import ROUTES,PRIOR,PRIMARY,CLOUD,base,metadata,PHASES
import value_eventclock,value_keywordclean,value_meaningterms

OFFER=HOME/'reading'
BOOK=OFFER/'orders'
POLICY=OFFER/'credit.json'
CONTENT='X'
HEADER='header'
READ=(CONTENT,HEADER)


@lru_cache(1)
def bank():return library(SECOND,final())


def select(score,ts,doc):
    assert len(ts)>0 and score.shape[0]==len(ts)==len(doc)
    # No dependence on earlier dates, on the order of the vocabulary, or on quantity.
    order=np.lexsort((doc,-ts))
    return order[np.argmax(score[order],axis=0)]


def rank(d,action,allow):
    cols=np.flatnonzero(np.isfinite(action).all(-1))
    assert np.isfinite(action[cols]).all()
    n=len(d['ix']);out=np.full((n,len(action)),-1,np.int32)
    if not len(cols):return out
    prompts=action[cols];similar=d[CONTENT]@prompts.T
    for i,(a,b)in enumerate(zip(d['first'],d['first'][1:])):
        avail=np.arange(a,b)
        if not allow:avail=avail[~d['planned'][avail]]
        if not len(avail):continue
        assert (d['when'][avail]<d['cut'][i]).all()
        winner=select(similar[avail],d['when'][avail],d['owner'][avail])
        out[i,cols]=avail[winner]
    return out


def terms(t):
    rows=final()[t];v=probes(t,rows,bank())
    x=np.full((len(rows),DIM),np.nan,np.float32)
    for j,r in enumerate(rows):
        if r['status']==READY:x[j]=v[r['tag'],r['author']]
    return x


def check(t,s,d,u):
    z=state(t,s);rows=final()[t]
    np.testing.assert_array_equal(d['ix'],z['ix'])
    np.testing.assert_array_equal(d['cut'],z['times'])
    enabled=np.asarray([r['status']==READY for r in rows],bool)
    for name in CAUSES:
        x=u[name]
        assert x.shape==(len(z['ix']),len(rows))
        for i,(a,b)in enumerate(zip(d['first'],d['first'][1:])):
            loc=x[i];ok=loc>=0
            available=b-a if name==SCHEDULED else int((~d['planned'][a:b]).sum())
            np.testing.assert_array_equal(ok,enabled&(available>0))
            assert (a<=loc[ok]).all() and (loc[ok]<b).all()
            if name==TODAY:assert not d['planned'][loc[ok]].any()
    diff=u[TODAY]!=u[SCHEDULED]
    replacement=u[SCHEDULED][diff]
    assert (replacement>=0).all() and d['planned'][replacement].all()


def orders(s):return BOOK/s/'complete.json'


def note(s):return OFFER/s/'complete.json'


def settings(s):
    return dict(script=sha(Path(__file__)),stage=s,seed=SEED,seeds=list(SEEDS),terms=sha(LEDGER),
           vectors=sha(queries(SECOND)),supplies=sha(receipt(s)),orders=sha(orders(s))if s in PHASES else '',
           sources=[sha(Path(m.__file__))for m in (value_eventclock,value_meaningterms,value_keywordclean)])


def fill(s):
    tic=monotonic();f=note(s);cfg=settings(s)
    if f.exists():assert read(f)['spec']==cfg;return
    files={};report=[]
    for t in TASKS:
        m=f.parent/(t+'.json');r=m.with_suffix('.npz');d=volume(t,s)
        if not m.exists():
            x=terms(t)
            a=rank(d,x,False);b=rank(d,x,True)if d['planned'].any()else a.copy()
            u={TODAY:a,SCHEDULED:b}
            check(t,s,d,u)
            if r.is_file():
                with np.load(r,allow_pickle=False)as v:
                    for k,q in u.items():np.testing.assert_array_equal(q,v[k])
            else:save_npz(r,**u)
            publish(m,dict(spec=cfg,digest=sha(r)))
        g=read(m);assert g['spec']==cfg and g['digest']==sha(r)
        files[t]=sha(m)
        with np.load(r,allow_pickle=False)as archive:u=dict(archive)
        check(t,s,d,u)
        for j,row in enumerate(final()[t]):
            a,b=u[TODAY][:,j],u[SCHEDULED][:,j]
            report.append(row|dict(n=len(a),hits=int((a>=0).sum()),expanded=int((b>=0).sum()),
                     notes=int((a!=b).sum()),replaced=int(((a!=b)&(a>=0)).sum())))
        print(utc(),t,s,len(d['owner']),int((u[TODAY]!=u[SCHEDULED]).sum()),round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,files=files,summary=table(f.with_suffix('.csv'),report),utc=utc(),seconds=monotonic()-tic))


@lru_cache(21)
def offers(t,s):
    f=note(s);m=f.parent/(t+'.json');r=m.with_suffix('.npz')
    record=read(f);assert record['spec']==settings(s)and record['files'][t]==sha(m)
    assert read(m)['digest']==sha(r)
    with np.load(r,allow_pickle=False)as v:return dict(v)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(TRAIN,*PHASES));fill(p.parse_args().stage)
