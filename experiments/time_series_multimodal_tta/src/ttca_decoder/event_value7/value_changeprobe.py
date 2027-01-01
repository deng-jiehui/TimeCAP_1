"""Measure the information gained by seeing an edit before asking an agent to select one."""
from value_changebank import (OUT,HOME,SEED,SEEDS,SETUP,DAY,TASKS,SPEC,np,sha,Path,read,publish,digest,
   ArgumentParser,table,utc,monotonic,lru_cache,Counter,defaultdict,save_npz,book,note,EARLY,TRAIN,CLOSE,
   PHASES,FITSTAGES,informative,words,state,SHINGLE,CONTEXT,LATEST)
from value_articlecontrast import (sequence,train,predict,EPSILON,ENOUGH,TOL,normalize,batches,UNIT,MAXIMUM,
     PENALTY,REGULARIZATION,frame,returns)
from value_evidencepower import (DAYS,report,TfidfVectorizer,MAX_WORDS,transfer)
import value_evidencepower,value_articlecontrast,value_changebank

ROOT=HOME/'signal'
WITNESS=ROOT/'complete.json'
TEXT=('before','after','added','removed')
NET='change'
COMBINE='both'
SIZES='sizes'
CLOCK='clock'
CHECKS=TEXT+(NET,COMBINE,SIZES,CLOCK)


def group(d,ix):
    out=[]
    for i in ix:
        rec=defaultdict(list)
        for q in d['rows'][d['ptr'][i]:d['ptr'][i+1]]:
            assert q['slot']==i and q['previous']<q['time']<q['cut']
            rec[q['source']].append(q)
        out.append(dict(rec))
    return out


def history(t,pre,late):
    return group(book(t,EARLY),pre)+group(book(t,TRAIN),late)


def flatten(v):
    vals=[]
    for q in v:
        vals.extend(q['items'])
    return {k:'\n'.join(p[k]for p in vals if p[k])for k in TEXT}


def amounts(v):
    rows=flatten(v)
    return [np.log1p(len(rows[k].split()))for k in TEXT]+[np.log1p(len(v))]


def clock(v):
    return [np.log1p(len(v)),float(min(q['cut']-q['time']for q in v))/DAY,
          float(min(q['cut']-q['previous']for q in v))/DAY]


def vocab(docs):
    # No fitting, token choice or document frequencies from later issues.
    tokenizer=TfidfVectorizer(min_df=3,max_features=MAX_WORDS,sublinear_tf=True,
              token_pattern=None,tokenizer=words,lowercase=False)
    try:return tokenizer.fit(docs)
    except ValueError as e:
        if 'vocabulary'in str(e)or 'no terms'in str(e):return None
        raise


def formatted(rows,key):
    blank=flatten([])
    return [flatten(v[key])if key in v else blank for v in rows]


def matrices(rows,key,pre):
    text=formatted(rows,key)
    fit=vocab([u['before']+' '+u['after']for u in text[:pre]if u['after']])
    if fit is None:return
    x={k:fit.transform([u[k]for u in text]).toarray()for k in TEXT}
    x[NET]=x['after']-x['before']
    x[COMBINE]=np.concatenate((x['added'],x['removed']),axis=1)
    # A zero difference or an empty edit must be an exact no-change.
    for view,raw in x.items():
        ok=np.linalg.norm(raw,axis=1)>TOL
        raw[~ok]=np.nan
        yield view,raw
    for view,method in [(SIZES,amounts),(CLOCK,clock)]:
        ok=np.asarray([key in v for v in rows])
        array=np.asarray([method(v[key])for v in rows if key in v])
        dest=np.full((len(rows),array.shape[1]),np.nan)
        dest[ok]=array
        yield view,dest


def model(p,y,x,before,now):
    f=train(p[before],y[before],x[before])
    return predict(f,p[now],x[now])


def diagnose(t):
    if t not in informative():return [],[]
    z,pre,late,ids,p,y,ends=sequence(t)
    rows=history(t,pre,late)
    assert len(rows)==len(p)
    names=sorted(set().union(*(x.keys()for x in rows[:len(pre)])))
    ledger=[];arrays=[]
    for key in names:
        count=sum(key in v for v in rows[:len(pre)])
        if count<ENOUGH:continue
        for view,x in matrices(rows,key,len(pre)):
            ok=np.isfinite(x).all(1)
            if int(ok[:len(pre)].sum())<ENOUGH:continue
            step=np.concatenate([model(p,y,x,old,now)for old,now in batches(z,pre,late,ends)])
            meta=dict(group=key,view=view,coverage=int(ok[:len(pre)].sum()),
                 scope='shared validity'if key in LATEST else 'repeated bulletin',index=len(arrays))
            records=list(report(t,z,pre,late,y,meta,ok,step))
            assert len(records)==3
            ledger+=records;arrays.append(step)
    return ledger,arrays


def conditions():
    return dict(seed=SEED,seeds=list(SEEDS),setup=sha(SETUP),width=MAX_WORDS,
       stages=[sha(note(k))for k in FITSTAGES],penalty=PENALTY,limit=MAXIMUM,block=UNIT,
       script=sha(Path(__file__)),code=[sha(Path(m.__file__))for m in
                           (value_changebank,value_evidencepower,value_articlecontrast)])


def run():
    start=monotonic();spec=conditions()
    if WITNESS.exists():assert read(WITNESS)['spec']==spec;return
    keys={};report_=[]
    for t in TASKS:
        f=ROOT/(t+'.json');dest=f.with_suffix('.npz')
        if not f.is_file():
            records,obs=diagnose(t)
            if dest.is_file():
                with np.load(dest,allow_pickle=False)as a:np.testing.assert_array_equal(a['delta'],np.asarray(obs))
            else:save_npz(dest,delta=np.asarray(obs))
            publish(f,dict(spec=spec,report=records,checksum=sha(dest)))
        x=read(f);assert x['spec']==spec and sha(dest)==x['checksum']
        keys[t]=sha(f);report_+=x['report']
        print(utc(),t,len(x['report'])//3,round(monotonic()-start,1),flush=True)
    publish(WITNESS,dict(spec=spec,files=keys,table=table(WITNESS.with_suffix('.csv'),report_),
          seconds=monotonic()-start,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.parse_args();run()
