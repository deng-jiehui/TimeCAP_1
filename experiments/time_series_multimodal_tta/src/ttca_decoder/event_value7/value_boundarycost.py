"""A prospective decision-change test using settled evidence to permit a request.
For a multiclass task a question about a pair cannot be used to switch to a third class.
"""
from value_boundaryreceipt import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,Counter,defaultdict,write_file,eligible,prior,combine,TRAIN,CLOSE,SPEC,digest,
    AREA,EFFORT,HIDE,HIDDEN,COLD,MIXED,FLIP,VOID,OLD,BARE,FREE,AGENDA,PAIRWISE,BOARD,PRICES,LEDGER,
    PILOT,STABLE,WIDE,CHOICE,OBJECT,REVERSE,WORD,NEAR,PASSED,RANK,profile,training,PRIMARY,PRIOR,
    COMP,ALWAYS,REDACT,DELAY,starting,possible,strict,mark,freeze,metadata,review_calibration,evaluate,
    reserve,probe,seen,result,pick,BASE,DIR,REQUIRED,BEST,CONSERVE,FIXED,manifest,prebook,paid,
    candidate_groups,BOOK,TICKET,load,lock,inside)
from value_singletest import supply
import value_singletest,value_boundaryreceipt

TRIAL='boundaryreceipt'
PAST='original'
LOOSE='one_block'
UNSAFE='no_pair'
PREVIOUS='manual'
PAIRED='same_cost'
REDUCED='one_block_automatic'
SELF=(EFFORT,HIDE,HIDDEN,COLD,PILOT,STABLE,WIDE,VOID,FREE)
ARMS=(*SELF,LOOSE,REDUCED,PAIRED,WORD,NEAR,BEST,CONSERVE,UNSAFE,PREVIOUS,REDACT)


def questions():
    return [','.join([EFFORT,PRIOR,PRIMARY,PAST,WIDE,PILOT,BEST,CONSERVE,PAIRED,HIDE,HIDDEN,COLD,
         WORD,NEAR,LOOSE,UNSAFE,PREVIOUS,REDACT]),','.join([LOOSE,PRIMARY,REDUCED]),WIDE+','+PRIMARY]

def schedule(t,s):
    z=prior(t,s);q=paid(t,s)
    if t not in eligible():return {k:q[EFFORT]for k in ARMS}
    flags=load(t);data=profile()[t];ids=data['ids'];options=data['options']
    assert np.max(flags['through'])<min(z['times'])
    allowed=q['allowed'];score=q['score']
    best=score*flags['stable'];loose=score*flags['earlier']
    plan={k:reserve(best,options[k],allowed)for k in SELF}
    x=plan[EFFORT];valid=x>=0
    plan.update({LOOSE:reserve(loose,options[EFFORT],allowed),REDUCED:reserve(loose,options[WIDE],allowed),
               UNSAFE:x,PREVIOUS:q[EFFORT],REDACT:x,PAIRED:reserve(best,options[WIDE],valid,True)})
    for k in (WORD,NEAR):
        plan[k]=np.array([data['matched'][k][str(j)]if j>=0 else -1 for j in x],int)
    groups=candidate_groups(ids,options[WIDE]);peer=np.full(len(x),-1,int);abstain=peer.copy()
    for i in np.flatnonzero(valid):
        r=ids[x[i]];ix=groups[r['kind'],r['a'],r['b']]
        j=ix[int(np.argmax(best[i,ix]))]
        if best[i,j]>0:abstain[i]=j
        else:j=ix[int(np.argmax(score[i,ix]))]
        peer[i]=j
    plan[BEST]=peer;plan[CONSERVE]=abstain
    assert set(plan)==set(ARMS)
    for k in (WORD,NEAR,BEST,PAIRED):np.testing.assert_array_equal(plan[k]>=0,valid)
    return plan


def main_cfg(s):
    return dict(seed=SEED,seeds=list(SEEDS),stage=s,source=sha(Path(__file__)),study=TRIAL,base=sha(mark(BASE,s)),
          plan=sha(manifest(s)),inputs=sha(TICKET),questions=questions(),
          libraries=[sha(Path(v.__file__))for v in (value_boundaryreceipt,value_singletest)])


def orders(s):
    lock();prebook(s);spec=main_cfg(s)
    f=BOOK/s/'reserved.json'
    if not f.exists():
        stamp=monotonic()
        files={}
        for t in TASKS:
            p=f.parent/(t+'.npz')
            if not p.exists():write_file(p,schedule(t,s))
            else:
                with np.load(p,allow_pickle=False)as z:
                    for k,x in schedule(t,s).items():np.testing.assert_equal(z[k],x)
            files[t]=sha(p)
        publish(f,dict(spec=spec,files=files,seconds=monotonic()-stamp,utc=utc()))
    r=read(f);assert r['spec']==spec
    return r


def filter_pairs(z,src,plan,ids):
    a,b=np.zeros((2,len(plan)),int)
    i=np.flatnonzero(plan>=0)
    if len(i):
        a[i]=[ids[v]['a']for v in plan[i]]
        b[i]=[ids[v]['b']for v in plan[i]]
    old=z['pred'];new=src['pred']
    conflict=((old!=new)&~inside(old,new,a,b)).any(0)
    assert not conflict[plan<0].any()
    out={k:v.copy()for k,v in src.items()}
    for k in ('pred','p'):out[k][:,conflict]=z[k][:,conflict]
    out['step'][:,conflict]=0.
    strict(z,out)
    return out,conflict


def suite(t,s):
    f=BOOK/s/(t+'.npz')
    assert orders(s)['files'][t]==sha(f)
    with np.load(f,allow_pickle=False)as r:plan=dict(r)
    z=prior(t,s);q=paid(t,s)
    base=result(BASE,t,s);forecasts=starting(t,s);forecasts[PAST]=pick(base,EFFORT)
    ids=profile()[t]['ids']if t in eligible()else []
    g=supply(t,s,0);records=[];cache={}
    for k in ARMS:
        x=plan[k];key=(x.tobytes(),k==REDACT)
        if key not in cache:
            u,summary,b=probe(z,x,g,q['a'],PAIRWISE,k)
            cache[key]=(u,summary,b)
        u,summary,b=cache[key]
        if k==PREVIOUS:
            for attr in ('p','pred','asked','observed'):np.testing.assert_equal(u[attr],forecasts[PAST][attr])
        out,drop=filter_pairs(z,u,x,ids)
        if k==UNSAFE:out=u;drop=np.zeros_like(drop)
        changed=(out['step']>0).any(0)
        if k==REDACT:np.testing.assert_equal(out['p'],z['p'])
        forecasts[k]=out
        records.append(dict(task=t,arm=k,assigned=len(x),reserved=int((x>=0).sum()),
            missing=int(b['failed'].sum()),reads=int(b['cost'].sum()),blocked=int(drop.sum()),
            applied=int(changed.sum()),switched=int((out['pred']!=z['pred']).any(0).sum())))
    h=BOOK/s/(t+'.json')
    if not h.exists():publish(h,dict(spec=main_cfg(s),rows=records))
    r=read(h);assert r['spec']==main_cfg(s) and r['rows']==records
    return forecasts


def run(s):
    if s=='contrast':
        evaluate(TRIAL,'main',questions())
        return
    tic=monotonic();orders(s)
    freeze(TRIAL,s,main_cfg(s),suite,False)
    f=BOOK/s/'cost.json'
    rows=[]
    for t in TASKS:
        d=read(f.parent/(t+'.json'));assert d['spec']==main_cfg(s)
        rows+=d['rows']
    if not f.exists():
        publish(f,dict(table=table(f.with_suffix('.csv'),rows),source=sha(mark(TRIAL,s)),
             seconds=monotonic()-tic,utc=utc()))
    assert read(f)['table']==sha(f.with_suffix('.csv'))and read(f)['source']==sha(mark(TRIAL,s))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review','contrast'))
    run(p.parse_args().stage)
