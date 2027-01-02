"""After the order book is closed, materialize only authorized dated rows and a one-hour delay check."""
from value_inquiry import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,key,paths,marker,access,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,steps,LOW,BANK,VALUES,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,path,locate,partition,timeline,content,
    numbers,design,learn,predict,configuration,memory)
from value_inquiry import (TOPIC,TEXT,LEVELS,SCHEME,STATS,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    SHUFFLED,FLIPPED,EXTRA,PAID,HIDDEN,MOVED,prepare,write,jobs_path,done_path,vi,query,
    signature,storage,META,REVISION,LIMIT,clean,base)
from value_inquiry import (WAVE,APPEND,WAVES,DRAFT,REQUESTS,MOTIVES,folder,subjects,roster,handles,
    setup,token,config,measure,entity,fetch,rank,institution,quantitative,seal,re)
import value_inquiry,value_listorder
from value_queryscope import (amounts,bids,PREMIUM,PRIMARY,PRIOR,ALWAYS,REDACT,mark,freeze,
       result,pick,review_calibration,evaluate)
from value_replyorder import evaluate_actions
from value_countertest import probe,seen,TOP
from value_trials import absent,strict
import value_boundaryorders,value_replyorder,value_crossoptions,value_incrementbook
import value_countertest,value_trials,value_localized,value_peerfeeds,value_purchases

from value_localpay import fit_path,USABLE,library,quotes
from value_revising import (ORDERS,NOTHING,METER,TARGET,CYCLES,STATS,OUTSIDE,ALL,COST,
        key_,name,first,records,topics,ranked,PREVIOUS,finish)
import value_localpay,value_revising,value_feedbackplan

from value_localmenu import (TRIAL,ORDER,DUE,SLIPS,PAST,AHEADER,DISPUTED,ONE,SECONDARY,AGREED,EFFECTS,
      OPEN,SAME,WITHIN,SAMEQ,TOTAL,AUTO_ONLY,NEAR,RAW,FORCE,MUST,EARLY_ONLY,LATE_ONLY,SUPPLY,POOL,
      ASSIGNED,HALF,SINGLE,GAP,DELAYED,SAME_SAMPLES,AUTO_SAMPLES,OUTCOMES,ARMS,
      contents,consensus,menu,context,choose,match,pricing,decide,note,execute,orders)
import value_localmenu
from value_localmenu import CURRENT,FIXED,NO_NAME,RECOVER

from value_localized import units
from value_incrementcontrol import read_value
from value_countertest import TRUE


def requested(d,n,m):
    offer=np.zeros((n,m),bool)
    for u in ASSIGNED:
        q=d[u];j=np.flatnonzero(q>=0)
        offer[j,q[j]]=True
    return offer


def purchased(a,days,terms,allow):
    # No unrelated subject or day enters the computation. The billed length is the scan limit,
    # irrespective of how many actually have the exact same issue time and effective period.
    n,m=allow.shape
    assert m==len(terms)and n==len(days)
    x=np.full((n,m,3),np.nan)
    valid=np.zeros((n,m),int);latest=valid.copy();bill=valid.copy()
    evidence=valid.copy();ref=valid.copy()
    for k,r in enumerate(terms):
        rows=np.flatnonzero(allow[:,k])
        if not len(rows):continue
        ix=days[rows];id_=r['unit']
        x[rows,k],valid[rows,k]=units(a,ix,r)
        hit=valid[rows,k]>0
        latest[rows,k]=a['when'][ix,id_]*hit
        evidence[rows,k]=a['evidence'][ix,id_]*hit
        ref[rows,k]=a['span'][ix,id_,r['metric']]*hit
        bill[rows,k]=len(r['members'])
    assert np.array_equal(allow,bill>0)
    assert np.array_equal(np.isfinite(x[:,:,1]),latest>0)
    assert np.array_equal(valid>0,evidence>0)and np.array_equal(ref>0,latest>0)
    return dict(value=x,seen=valid>0,known=valid,bill=bill,latest=latest,evidence=evidence,period=ref)


def common(g,mode):
    return dict(g,x=g['shift'][mode],ready=g['valid'][mode],a=g['a'][mode])


def pack(n,m,k):
    z=np.zeros((n,m),int)
    return dict(seen=z.astype(bool),known=z,bill=z.copy(),latest=z.copy(),evidence=z.copy(),
        period=z.copy(),shift={u:np.zeros((n,m,k))for u in USABLE},
        valid={u:np.zeros((n,m),bool)for u in USABLE},a={u:np.zeros((m,2))for u in USABLE},
        service=z.copy(),metric=z.copy(),unit=z.copy())


def collect(t,z,d,terms,lag=0):
    n,k=z['p'].shape[1:];m=len(terms)
    dw=pack(n,m,k)
    if not m:return dw
    allow=requested(d,n,m)
    if lag:
        allow.fill(False)
        for k in (BOTH,FIXED):
            q=d[k];j=np.flatnonzero(q>=0)
            allow[j,q[j]]=True
    train=combine(t)
    assert max(train['end'])<min(z['times'])
    history=locate(t,train);new=locate(t,z)
    for i,s in enumerate(dict.fromkeys(r['service']for r in terms),1):
        index=np.array([r['j']for r in terms if r['service']==s],int)
        assert all(terms[j]['id']==k for k,j in enumerate(index))
        grant=allow[:,index]
        q=np.flatnonzero(grant.any(0))
        if not len(q):continue
        picked=index[q]
        rules=[terms[j]for j in picked]
        raw=access(t,s,lag);old=raw if not lag else access(t,s)
        np.testing.assert_equal(raw['keys'],old['keys'])
        inp,_=numbers(old,history,rules)
        out=purchased(raw,new,rules,grant[:,q])
        delta,_,_,ok=predict(train,z,inp,out.pop('value'))
        for key_,a in out.items():dw[key_][:,picked]=a
        dw['service'][:,picked]=i*grant[:,q]
        for field in ('unit','metric'):
            dw[field][:,picked]=grant[:,q]*np.array([r[field]+1 for r in rules])
        for mode in USABLE:
            col=0 if mode==TWO else OPTIONS.index(mode)
            dw['shift'][mode][:,picked]=delta[mode]
            dw['valid'][mode][:,picked]=ok[:,:,col]
            dw['a'][mode][picked]=library(t,s)[mode]['fitted'][q]
            assert not np.any(delta[mode][~ok[:,:,col]])
            assert not np.any(ok[:,:,col]&~out['seen'])
    np.testing.assert_equal(dw['bill']>0,allow)
    assert (dw['latest']<z['times'][:,None]).all()
    return dw


def paired(q,v,g):
    # This is a diagnostic restriction AFTER purchasing. Drop both updates on an unequal delivery.
    both=(q>=0)&(v>=0)
    for k in ('service','bill','known'):
        both&=seen(q,g,k)==seen(v,g,k)
    return both&seen(q,g,'seen')&seen(v,g,'seen')


def run_one(t,z,d,g,k,late):
    prefix=CURRENT if k.startswith(CURRENT)else ''
    label=k[len(prefix):]
    main=d[prefix+BOTH]
    alt=d[prefix+WITHIN]if label in (SAME_SAMPLES,AUTO_SAMPLES)else main
    q=d[k]if k in ASSIGNED else alt if label==AUTO_SAMPLES else main
    u=UNIFORM if k==TOTAL else ONLY if k==AUTO_ONLY else OUTCOMES.get(label,TWO)
    h=common(late if label==DELAYED else g,u)
    option=label if label in (REDACT,ALWAYS)else ALWAYS if label==RAW else BOTH
    limit=paired(main,alt,g)if label in (SAME_SAMPLES,AUTO_SAMPLES)else None
    v,c,r=probe(z,q,h,h['a'],TOP,option,limit)
    for j in ('unit','metric','service','evidence','period'):r[j]=seen(q,h,j)
    axis=k if k in ASSIGNED else prefix+(WITHIN if label==AUTO_SAMPLES else BOTH)
    r['covered']=(d['offered'][:,ASSIGNED.index(axis)]>0)if 'offered'in d else d['admitted'if prefix else 'available']
    assert not np.any((q>=0)&~r['covered'])
    r['amended']=(v['pred']!=z['pred']).sum(0)
    c.update(task=t,arm=k,words=0,proposed=int(r['covered'].sum()),records=int(r['hits'].sum()),
        seen_not_used=int((r['seen']&~r['modified']).sum()),
        unique=len(np.unique(q[q>=0])),readings=int(r['hits'].sum())if option!=REDACT else 0,
        unchanged=int((v['step']==0).all(0).sum()))
    assert np.all(r['latest']<z['times'])
    assert not np.any((q<0)&r['modified'])
    if label==REDACT:
        for j in ('p','pred'):np.testing.assert_equal(v[j],z[j])
    return v,c,r


def check(d,r):
    for k in (SAME,WITHIN,NEAR,SAMEQ,HALF,SINGLE,GAP,ALWAYS,REDACT,SAME_SAMPLES,AUTO_SAMPLES):
        if k==NEAR and k not in r:continue
        np.testing.assert_equal(r[k]['untaken'],r[BOTH]['untaken'])
        if k!=SAME:
            for j in ('service','cost'):np.testing.assert_equal(r[k][j],r[BOTH][j])
    for k in (ALWAYS,REDACT,HALF,SINGLE,GAP):
        for j in ('q','hits','unit','evidence','period','metric','latest'):
            np.testing.assert_equal(r[k][j],r[BOTH][j])
    np.testing.assert_equal(r[SAMEQ]['metric'],r[BOTH]['metric'])
    if NEAR in r:np.testing.assert_equal(r[NEAR]['unit'],r[BOTH]['unit'])
    np.testing.assert_equal(r[SAME_SAMPLES]['seen'],r[AUTO_SAMPLES]['seen'])
    assert (r[BOTH]['q']==d[BOTH]).all()


def resolve_all(t,z,d,terms):
    g=collect(t,z,d,terms)
    late=collect(t,z,d,terms,HOUR)
    rows=[];traces={};scores={}
    for k in ARMS:
        v,c,h=run_one(t,z,d,g,k,late)
        scores[k]=v;rows.append(c);traces[k]=h
    check(d,traces)
    check({k[len(CURRENT):]:v for k,v in d.items()if k.startswith(CURRENT)},
          {k[len(CURRENT):]:v for k,v in traces.items()if k.startswith(CURRENT)})
    return scores,rows,traces
