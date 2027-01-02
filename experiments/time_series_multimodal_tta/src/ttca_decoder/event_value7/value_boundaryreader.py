"""Freeze the joint policy, component removals and matched-budget comparisons. All assigned dates count."""
from value_boundaryorders import (SEED,SEEDS,TASKS,SPEC,SETUP,OUT,np,sha,read,Path,publish,table,utc,DAY,
    monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,data,save_npz,informative,ROOT,state,
    MAXLEN,OBSERVER,REFERENCE,CLOCKS,PHASES,EARLY,TRAIN,CLOSE,FITSTAGES,PRIOR,PRIMARY,CLOUD,ROUTES,base,
    MAXIMUM,TOL,EPSILON,ENOUGH,UNIT,REGULARIZATION,cutoff,start,result,note,INDEPENDENT,COMBINED,UNIQUE,
    TITLE,training,stats,vote,moved,posterior,coefficient,passage,score,correct,bids,possible,FIX,PURCHASE,
    weights,value,signature,normalize,query,storage,vi,META,CONTRACT,frequency,fixed,AREA,INDEX,registry,
    marker,vectors,matrix,locations,assignments,book,history,slice_,disclosed,VERSIONS,write,
    SYSTEM,REVISION,LIMIT,request,clean,verify,READY,IDLE,embed,embeddings,receipt,FIRST,WORDS,STEPS,
    FRONT,DISPLAY,EXTRACT,REFORM,FACTUAL,HIDDEN,BACKWARD,decode,current,opportunity,history_costs,spread,
    samples,evidence,context,series,folder,file,examples,rephrase,initial,merge,text,label,lexicon,
    POINTS,VERTICAL,issued,bound,SECOND,OUTCOMES,FRESH,TERMS,REPLAY,SHARDS,dest,learn,handle,certificate2,decisions,
    TRIAL,ROOT2,DAILY,NAMES,MAIN,AUTO,MATCH,FALLBACK,RAW,FORCE,ORIGINAL,UNCAPPED,HARD,TOGETHER,ACCEPT,ANCHOR,
    TWO,CALENDARS,BASELINE,docket,orders)
from value_trials import absent,strict,mark,freeze,result as frozen,pick,review_calibration
from value_pressreader import deliver
import value_boundaryorders,value_boundarywalk,value_pressreader,value_trials

LATE='_delayed'
MASK='_metadata'
UNLOCK='_always_apply'
ASK=ACCEPT+MAIN
VERSIONS_TO_CHECK=(ASK,MATCH,AUTO)
SHIFT=CLOCKS[-1]
ARCHIVE=AREA/'reports'
CHECKS=(MATCH,AUTO,ASK+MASK,ASK+UNLOCK,FALLBACK,ORIGINAL,RAW,FORCE,HARD,
     ACCEPT+HIDDEN+WORDS,ACCEPT+BACKWARD+WORDS,ACCEPT+FIRST+WORDS,ACCEPT+FACTUAL)


def effects():
    def compare(*v):return ','.join(ANCHOR+x for x in v)
    return [BASELINE+','+PRIOR+','+PRIMARY+','+CLOUD+','+compare(*CHECKS),
           compare(ASK+LATE,MATCH+LATE,AUTO+LATE)+','+PRIMARY,
           compare(MATCH,AUTO),compare(AUTO,AUTO+MASK,AUTO+UNLOCK)+','+PRIMARY,
           compare(TOGETHER+MAIN,TOGETHER+FIRST+WORDS,TOGETHER+FACTUAL),
           compare(ACCEPT+FACTUAL,ACCEPT+FIRST),compare(ACCEPT+FIRST+WORDS,ACCEPT+FIRST)]


def get(t,s,names,ops,lag,view):
    q=np.stack([ops[k]for k in names],axis=1)
    d=result(t,s,lag)
    z=current(t,s)
    np.testing.assert_array_equal(z['ids'],d['ids'])
    np.testing.assert_array_equal(z['times'],d['clocks'])
    assert np.all(d['settled']<d['clocks'])
    doc,feature,step=assignments(t,s,lag,q,view)
    i,j=np.nonzero(doc>=0)
    a=doc[i,j]
    np.testing.assert_array_equal(d['pos'][a],i)
    assert np.all(d['when'][a]<d['clocks'][i])
    assert np.all((doc<0)|(q>=0))
    return {k:(doc[:,l],feature[:,l],step[:,l])for l,k in enumerate(names)}


def apply(z,query,table_,scale,forced=False,slots=None):
    doc,feature,x=table_
    ok=query>=0
    assert np.all(~ok|(query<len(scale)))
    alpha=np.zeros((len(query),2))
    alpha[ok]=1. if forced else scale[query[ok]]
    out=deliver(z,query,dict(hit=doc>=0),x,alpha)
    if slots is not None:
        assert np.all(~ok|slots)
        out['asked'][:]=slots[None]
    strict(z,out)
    return out


def receipt(t,z,key,out,source):
    q=out['request'][0];hit=out['observed'][0]
    move=(out['step']>0.).any(0);changed=(out['pred']!=z['pred']).any(0)
    assert np.all(~changed|move)and np.all(~move|hit)
    return dict(task=t,arm=key,n=len(q),slots=int(out['asked'][0].sum()),requested=int((q>=0).sum()),
        missing=int(((q>=0)&~hit).sum()),matched=int(hit.sum()),retained=int((hit&~move).sum()),
        adjusted=int(move.sum()),decisions=int(changed.sum()),distinct=len(set(q[q>=0])),
        nonzero=int((np.max(abs(source[2]),axis=-1)>TOL).sum()))


def compare(t,name,records,outputs):
    x,y=ASK+name,MATCH+name
    a,b=outputs[ANCHOR+x],outputs[ANCHOR+y]
    np.testing.assert_array_equal(a['asked'],b['asked'])
    equal=a['request'][0]==b['request'][0]
    for side in ('p','pred','observed','step'):np.testing.assert_array_equal(a[side][:,equal],b[side][:,equal])
    doc=records[x][0];alt=records[y][0]
    return dict(task=t,group=ASK+name,n=len(doc),asked=int(a['asked'][0].sum()),different=int((~equal).sum()),
       distinct_records=int((doc!=alt).sum()),both=int(((doc>=0)&(alt>=0)).sum()),
       probabilities=int((a['p']!=b['p']).any((0,2)).sum()),decisions=int((a['pred']!=b['pred']).any(0).sum()))


def forecast(t,s):
    ops,scale,shared=orders(t,s)
    names=list(ops)
    regular=get(t,s,names,ops,0,INDEPENDENT)
    lagged=get(t,s,VERSIONS_TO_CHECK,ops,SHIFT,INDEPENDENT)
    redacted=get(t,s,VERSIONS_TO_CHECK,ops,0,TITLE)
    z=current(t,s)
    outputs={r:absent(base(t,s,r))for r in ROUTES}
    records={};counts=[];evidence={}
    for k in names:
        variants={'':regular[k]}
        if k in VERSIONS_TO_CHECK:
            variants.update({LATE:lagged[k],MASK:redacted[k],UNLOCK:regular[k]})
            for x,y in zip(regular[k][:2],redacted[k][:2]):np.testing.assert_array_equal(x,y)
        for suf,fields in variants.items():
            key=k+suf
            assert key not in records
            out=apply(z,ops[k],fields,scale,suf==UNLOCK,shared if k.startswith(TOGETHER)else None)
            records[key]=fields;outputs[ANCHOR+key]=out
            counts.append(receipt(t,z,key,out,fields))
            if suf in ('',LATE):
                evidence[key+'__address']=fields[0]
                evidence[key+'__field']=fields[1]
    comparisons=[compare(t,name,records,outputs)for name in ('',LATE)]
    f=ARCHIVE/s/(t+'.json');dst=f.with_suffix('.npz')
    if dst.exists():
        with np.load(dst,allow_pickle=False)as a:
            assert set(evidence)==set(a.files)
            for key,v in evidence.items():np.testing.assert_array_equal(v,a[key])
    else:save_npz(dst,**evidence)
    report=dict(file=sha(dst),outcomes=counts,swaps=comparisons)
    if f.exists():assert read(f)==report
    else:publish(f,report)
    return outputs


def config(s):
    return dict(phase=s,seed=SEED,seeds=list(SEEDS),orders=sha(docket(s)),readings=[sha(note(s,k))for k in CLOCKS],
          treatment=BASELINE,comparisons=effects(),source=sha(Path(__file__)),inputs=[sha(Path(x.__file__))
           for x in (value_boundaryorders,value_boundarywalk,value_pressreader,value_trials)])


def run(s):
    tic=monotonic()
    freeze(TRIAL,s,config(s),forecast,False)
    f=ARCHIVE/s/'complete.json';identity=sha(mark(TRIAL,s))
    if not f.exists():
        rows=[];proof=[];files={}
        for t in TASKS:
            p=f.parent/(t+'.json');d=read(p)
            assert d['file']==sha(p.with_suffix('.npz'))
            files[t]=sha(p);rows+=d['outcomes'];proof+=d['swaps']
        publish(f,dict(source=identity,files=files,table=table(f.with_suffix('.csv'),rows),
            detail=table(f.parent/'swaps.csv',proof),seconds=monotonic()-tic,utc=utc()))
    rec=read(f)
    assert rec['source']==identity and rec['table']==sha(f.with_suffix('.csv'))
    assert rec['detail']==sha(f.parent/'swaps.csv')
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=PHASES)
    run(p.parse_args().phase)
