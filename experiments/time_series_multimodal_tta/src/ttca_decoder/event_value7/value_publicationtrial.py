"""Audit both the charged documents and the chosen passages. Retain refusals and missing items."""
from value_pairedask import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,SPEC,write_file,
    combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,possible,pay,amounts,price,accepted,MAXIMUM,
    RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,freeze,metadata,
    review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,storage,vi,META,
    signature,permutations,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,prepare)
from value_pairedask import (fixed,normalize,query,labels,load,calendar,state,MAX_AGE,DIM,
    STORE,FIRST_DIR,STORE_PAIRS,SEARCH,TOPICS,AUTO,CLASS,TASK,BASIC,HELP,DEFAULTS,
    prompt,settings,draft,saved,automatic,strings,params,embed,probes)
from value_publicationindex import (RECORD,LOCAL,STAGES,facts,layout,visible,note,path,cfg,
   prepare_stage,index,mapping,document_rank,shelves,addresses,retrieve,values)
import value_pairedask,value_publicationindex,value_meaningbank
from value_passagecredit import (MEMO,DYNAMIC,TYPICAL,ABSOLUTE,BLIND,TASK_FIRST,CUE_FIRST,STATIC,
     TREAT,REFERENCE,FAMILY,LAMBDA,design,requests,weight,fit,scale,features,steps,evidence,grade,UNIT)
import value_passagecredit
from value_passagerevise import (EDIT,TAG,BOOK,BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,
    FAKE_WORD,FACTOR,LEVELS,history,revise,edits,all_items)
import value_passagerevise
from value_publicationplan import (CHART,PLAN,HISTORY,LEARNED,DATA,DIRECT,FULL,MENU,PEER,TITLE,
    BASIC_TOPIC,EARLIER,EARLY_TERM,NO_FITTING,LOCKED,CONSTANT,HISTORIC,HISTORIC_TOPIC,SAME_DAY,
    PAIRS,alternatives,historic,fresh,configure,catalog,program)
import value_publicationplan
from value_publicationlearn import (RESULT,VIEWS,TREATMENTS,asset,notice,vector,issued,joined,
    join_values,training,learn,earned,outcome,value,weights)
import value_publicationlearn
from value_publicationorders import (TRIAL,ORDERS,NO_PROOF,MANDATORY,UNIVERSAL,PASSAGE,SOURCE_ONLY,AVAILABLE,RAW_CHOICE,
    TYPICAL_CHOICE,NO_HOLD_PAY,FREEDOM,PRESELECT,OPTIONS,SHARED,PIN,SAME_QUERY,LABELS,
    shortlist,order,buy,meta,register,commands)
from value_countertest import probe,seen,TOP
import value_publicationorders,value_countertest,value_trials

RUN=STORE/'predictions'
COMPARED=(BOTH,PRIOR,PRIMARY,LEARNED,SAME_DAY,TITLE,CUE_FIRST,
      PIN+TITLE,PIN+CUE_FIRST,PIN+SAME_DAY,NO_PROOF,FIRST,RAW_CHOICE,TYPICAL_CHOICE,REDACT,MANDATORY)


def primary():
    # Assignment-matched direct changes. Four cells use identical price requirements.
    return [','.join(COMPARED),','.join([NO_PROOF,NO_TOPIC,NO_WORD,NEITHER]),
        NO_WORD+','+NEITHER,NO_TOPIC+','+NEITHER]


def secondary():
    return [','.join([BOTH,DATA,DIRECT,FULL,PEER,BASIC_TOPIC,EARLIER,EARLY_TERM,
       NO_FITTING,LOCKED,CONSTANT,HISTORIC,HISTORIC_TOPIC,AVAILABLE,NO_HOLD_PAY,FREEDOM,
       PRESELECT,ABSOLUTE,TYPICAL,ALWAYS,PIN+PEER,PIN+HISTORIC]),
       ','.join([NO_PROOF,FAKE_TOPIC,FAKE_WORD]),LEARNED+','+PRIMARY,
       ','.join([MANDATORY,PRIMARY,UNIVERSAL,PASSAGE,SOURCE_ONLY])]


def config(s):
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=s,
          training=sha(RESULT),plan=sha(PLAN),orders=sha(meta(s)),library=sha(note(s)),
          primary=primary(),secondary=secondary(),labels=list(LABELS),
          sources=[sha(Path(m.__file__))for m in
                (value_publicationorders,value_countertest,value_publicationlearn,value_trials)])


def supply(t,s,z):
    n=len(z['ids']);k=z['p'].shape[-1]
    if t not in eligible():
        e=np.empty((n,0),int)
        g=dict(x=np.empty((n,0,k)),seen=e.astype(bool),ready=e.astype(bool),bill=e,known=e,
           latest=e,doc=e,segment=e,ref=e,chars=e,a=np.empty((0,2)))
        return {v:g for v in VIEWS}
    m=earned(t)
    assert m['end'].max()<min(z['times'])
    d=issued(t,s,z['ix']);j=d['chosen'];stored=load(s)
    assert np.all(d['clock']<z['times'][:,None])
    ready=j>=0;l=d['baseline']
    bill=np.where(ready,2,0)
    size=stored['hi']-stored['lo']
    out={}
    for v in VIEWS:
        x=scale(features(s,d,v),m[v+'_beta'])
        x[np.max(np.abs(x),axis=-1)<=TOL]=0.
        assert (x[~ready]==0.).all()
        if v==DYNAMIC:assert np.all(x[l==j]==0.)
        out[v]=dict(x=x,seen=ready,ready=ready&((j!=l)if v==DYNAMIC else True),
            known=bill,bill=bill,latest=d['clock'],doc=np.where(ready,stored['owner'][j],-1),
            segment=np.where(ready,stored['j'][j],-1),ref=np.where(ready,stored['j'][l],-1),
            chars=np.where(ready,size[j]+size[l],0),a=m[v+'_scales'])
    return out


def stage(g,q,name,purchase):
    if not name.startswith(PIN):return q,g,g['a']
    # Give the original receiver the peer's passages. Query-specific post-read coefficients
    # must stay those of the host. A row invokes at most one request.
    np.testing.assert_array_equal(q>=0,purchase>=0)
    i=np.flatnonzero(q>=0)
    guest={k:v.copy()for k,v in g.items()if k!='a'}
    for k,x in guest.items():
        x[i,purchase[i]]=g[k][i,q[i]]
    return purchase,guest,g['a']


def decide(z,q,g,arm,host):
    choice,panel,a=stage(g,q,arm,host)
    mode=arm if arm in (REDACT,ALWAYS)else BOTH
    u,counts,d=probe(z,choice,panel,a,TOP,mode)
    u['request']=np.broadcast_to(q,u['request'].shape).copy()
    strict(z,u)
    d.update(actual=q)
    for k in ('doc','segment','ref','chars'):
        d[k]=np.where(d['seen'],seen(choice,panel,k),0 if k=='chars'else -1)
    assert np.all(d['latest']<z['times'])
    counts.update(chars=int(d['chars'].sum()),typical=int((d['seen']&(d['segment']==d['ref'])).sum()))
    return u,counts,d


def view(k):
    if k in (ABSOLUTE,RAW_CHOICE):return ABSOLUTE
    if k in (TYPICAL,TYPICAL_CHOICE):return TYPICAL
    return DYNAMIC


def suite(t,s):
    decisions=commands(t,s);z=prior(t,s)
    panel=supply(t,s,z);scores=starting(t,s)
    rows=[];traces={};cache={}
    for k in LABELS:
        key=k.removeprefix(PIN)
        q=decisions[key]if key in OPTIONS else decisions[BOTH]
        identifier=(q.tobytes(),view(k),k if k in (ALWAYS,REDACT)else '',k.startswith(PIN))
        if identifier not in cache:cache[identifier]=decide(z,q,panel[view(k)],k,decisions[BOTH])
        u,count_,d=cache[identifier]
        if k==BOTH:base=d
        hit=d['seen']&base['seen']
        distinct=(base['doc']!=d['doc'])&hit
        same=(base['segment']!=d['segment'])&hit&~distinct
        rows.append(dict(task=t,arm=k,common=int(hit.sum()),different_doc=int(distinct.sum()),
                   within_doc=int(same.sum()),**count_))
        traces[k]=d;scores[k]=u
    for name in (*SHARED,*[PIN+k for k in SHARED],*SAME_QUERY):
        for key in ('cost','seen','untaken'):
            np.testing.assert_array_equal(base[key],traces[name][key])
    for name in (TITLE,BASIC_TOPIC,HISTORIC,PIN+TITLE,PIN+HISTORIC):
        for key in ('doc','ref','latest'):np.testing.assert_array_equal(base[key],traces[name][key])
    for name in (UNIVERSAL,PASSAGE,SOURCE_ONLY):
        np.testing.assert_equal(traces[MANDATORY]['cost'],traces[name]['cost'])
    np.testing.assert_equal(traces[MANDATORY]['doc'],traces[PASSAGE]['doc'])
    for name in SHARED:
        other=traces[PIN+name]
        for key in ('doc','segment','ref','actual'):np.testing.assert_equal(other[key],traces[name][key])
        same=(other['segment']==base['segment'])&(other['ref']==base['ref'])
        np.testing.assert_equal(scores[PIN+name]['p'][:,same],scores[BOTH]['p'][:,same])
    for k in ('p','pred'):np.testing.assert_equal(scores[REDACT][k],z[k])
    f=RUN/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(arms=list(traces),ids=z['ids'],**{k:np.stack([v[k]for v in traces.values()])
                 for k in base}))
        publish(f,dict(config=config(s),records=rows,file=sha(p)))
    m=read(f);assert m['config']==config(s)and m['records']==rows and m['file']==sha(p)
    return scores


def run(s):
    if s=='details':
        evaluate(TRIAL,'extra',secondary());return
    tic=monotonic();register(s);spec=config(s)
    freeze(TRIAL,s,spec,suite,False)
    h=RUN/s/'complete.json'
    files={};rows=[]
    for t in TASKS:
        f=h.parent/(t+'.json');d=read(f)
        assert d['config']==spec and sha(f.with_suffix('.npz'))==d['file']
        files[t]=sha(f);rows+=d['records']
    if not h.exists():
        publish(h,dict(config=spec,files=files,records=table(h.with_suffix('.csv'),rows),
                 utc=utc(),seconds=monotonic()-tic,trial=sha(mark(TRIAL,s))))
    a=read(h)
    assert a['config']==spec and a['files']==files and sha(h.with_suffix('.csv'))==a['records']
    assert sha(mark(TRIAL,s))==a['trial']
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(CLOSE,'review','details'))
    run(p.parse_args().stage)
