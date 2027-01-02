"""Apply locked menus with a common report count and account for source substitutions."""
from value_gaugeorders import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,H,MINUTE,write_file,
    SPEC,WEATHER,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,aligned,stop,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,
    note,model,query,statements,order,combinations,permutations,pair,infer,trial_readings,evaluate_actions,ask_price,
    weights,value,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,BOTH,reserve_force,TOP,probe,seen,
    history,features,path,feed,numeric,sync,expit)
from value_casebook import CONTRACT,frequency
import value_witnessmodel,value_witnesssync,value_witnessask,value_actionloss,value_casereturn
import value_casebooks,value_casequestions,value_incrementask,value_casebook,value_countertest,value_trials
from value_gaugetape import ROOT,VAULT,MONITORS,PAIRS,marker,asset,monitor
import value_gaugetape
from value_gaugeask import (DRAFT,SENT,ROUTES,TAG,OBSERVED,BASIC,PLAIN,TASK,EXACT,question,
      compose,queries,strings,encode,canon,ranking,resolve,index,initial)
import value_gaugeask
from value_actionloss import control,normal,shift,fit_step
import value_assimilate
from value_gaugeread import (RESIDUAL,FOCUS,REFERENCE,AVERAGED,SUBTRACT,MOVES,CHUNK,key,case,ranked,canonical,
    executable,slice_rows,match_support,readings,forecast,split,batches_)
import value_gaugeread
from value_gaugescore import (OLDER,CHECK,COLS,universe,unique,draft,previous,ordered)
import value_gaugescore
from value_gaugeupdate import UPDATE,CHECKED,RESULTS,INDEX,topics,saved,updated
import value_gaugeupdate
from value_gaugefit import (ARCHIVE,MEMORY,PROGRAMS,TRAINED_ON,AUTO,HISTORY,EQUAL_SIZE,
       ABSENT,RESET,NO_FEEDBACK,NO_QUESTION,NO_PHRASE,TITLE,CLASS,FLIP,TOOLS,COUPLED,PRICE,
       lists,programs,ledger,earned,reward)
import value_gaugefit,value_caseorders
from value_gaugeorders import (TRIAL,DIR,MANDATORY,POSSIBLE,EXCESS,UNCENSORED,SAME,OPTIONAL,TOP_MATCH,
    FOCAL_MATCH,OBJECT_MATCH,SIMPLE,SIMPLE_DAY,LIMITED,STRICT,PINNED,VERSIONS,COPIES,LABELS,
    main,additional,meta,register,commands)
import value_gaugeorders

RUN=ROOT/'predictions'


def cfg(s):
    return dict(code=sha(Path(__file__)),trial=TRIAL,stage=s,seed=SEED,seeds=list(SEEDS),
          order=sha(meta(s)),panel={c:sha(marker(c))for c in PANEL},fit=sha(TRAINED_ON),labels=list(LABELS),
          menu=sha(PROGRAMS),tests=main(),more=additional(),modules=[sha(Path(m.__file__))for m in
                  (value_gaugeorders,value_gaugefit,value_gaugeread,value_countertest,value_trials)])


def layout(q):
    used=np.unique(np.concatenate([q[k][q[k]>=0]for k in VERSIONS]))
    out={}
    for k in VERSIONS:
        r=q[k];j=np.flatnonzero(r>=0)
        u=np.full_like(r,-1)
        u[j]=np.searchsorted(used,r[j])
        np.testing.assert_equal(used[u[j]],r[j])
        out[k]=u
    return used,out


def supply(t,z,used):
    n=len(z['ids']);k=z['p'].shape[-1]
    if not len(used):
        zeros=np.zeros((n,0),int);empty=zeros.astype(bool)
        g=dict(x=np.zeros((n,0,k)),seen=empty,ready=empty,a=np.zeros((0,2)),clean=empty,
                focal=zeros,reference=zeros,expected_left=zeros,expected_right=zeros,
                bill=zeros,latest=zeros,known=zeros)
        return {name:g for name in MOVES}
    assert t in eligible()
    menu=[programs(t)[h]for h in used];matrix=earned(t)
    b=combine(t)
    assert b['end'].max()<z['times'].min()
    history_=readings(t,menu,b['ix']);values=readings(t,menu,z['ix'])
    responses=forecast(b['p'].mean(0),b['y'],history_,z['p'].mean(0),values)
    hit=values['bill']>0
    baseline=[np.broadcast_to(np.array([order[i][0]for order in menu]),hit.shape)for i in (1,2)]
    g=dict(seen=hit,latest=values['latest'],bill=values['bill'],known=PAIRS*hit,
           clean=values['clean'],focal=values['focal'],reference=values['reference'],
           expected_left=baseline[0],expected_right=baseline[1])
    out={}
    for name,(x,ready)in responses.items():
        assert np.all(~ready|hit)and not np.any(x[~hit])
        out[name]=g|dict(x=x,ready=ready,a=matrix[name+'_scale'][used])
    return out


def inspect_(z,g,q,full,mode):
    exact=seen(q,g,'clean')
    option=mode if mode in (ALWAYS,REDACT)else BOTH
    u,c,d=probe(z,q,g,g['a'],TOP,option,exact if mode==STRICT else None)
    u['request']=np.broadcast_to(full,u['pred'].shape).copy()
    np.testing.assert_equal(q>=0,full>=0)
    strict(z,u)
    d['q']=full
    for field in ('focal','reference','expected_left','expected_right'):
        d[field]=np.where(q>=0,seen(q,g,field),-1)
    success=d['hits']>0
    exact_focal=success&(d['focal']==d['expected_left'])
    exact_reference=success&(d['reference']==d['expected_right'])
    np.testing.assert_equal(exact,exact_focal&exact_reference)
    assert not np.any(success&(d['focal']==d['reference']))
    assert (d['latest']<z['times']).all()
    c.update(words=0,exact=int(exact.sum()),exact_focus=int(exact_focal.sum()),exact_peer=int(exact_reference.sum()),
             substituted=int((success&~exact).sum()),reader=int(d['seen'].sum())if mode!=REDACT else 0)
    d.update(exact=exact,exposed=success)
    return u,c,d


def suite(t,s):
    z=prior(t,s);original=commands(t,s);ids,mapping=layout(original)
    panels=supply(t,z,ids)
    scores=starting(t,s);rows=[];traces={};cache={}
    assert set(scores).isdisjoint(LABELS)
    for name in LABELS:
        lookup=name if name in VERSIONS else BOTH
        q=mapping[lookup]
        kind=name if name in MOVES else (FOCUS if name in (SIMPLE,SIMPLE_DAY)else RESIDUAL)
        flavor=name if name in (ALWAYS,REDACT,STRICT)else BOTH
        key_=kind,flavor,q.tobytes()
        if key_ not in cache:
            cache[key_]=inspect_(z,panels[kind],q,original[lookup],flavor)
        u,c,d=cache[key_]
        scores[name]=u;rows.append(dict(task=t,arm=name,**c));traces[name]=d
    for name in (*COPIES,*PINNED):
        for attr in ('cost','untaken','hits'):
            np.testing.assert_equal(traces[name][attr],traces[BOTH][attr])
    for attr in ('p','pred'):np.testing.assert_equal(scores[REDACT][attr],z[attr])
    f=RUN/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),evaluated=ids,
               **{k:np.stack([v[k]for v in traces.values()])for k in traces[BOTH]}))
        publish(f,dict(spec=cfg(s),rows=rows,trace=sha(p)))
    m=read(f);assert m['rows']==rows and m['spec']==cfg(s)and m['trace']==sha(p)
    return scores


def run(s):
    if s=='details':
        evaluate(TRIAL,'secondary',additional());return
    tick=monotonic()
    register(s);spec=cfg(s)
    freeze(TRIAL,s,spec,suite,False)
    end=RUN/s/'complete.json';log=[];files={}
    for t in TASKS:
        f=end.parent/(t+'.json');m=read(f)
        assert m['spec']==spec and m['trace']==sha(f.with_suffix('.npz'))
        log+=m['rows'];files[t]=sha(f)
    if not end.exists():
        publish(end,dict(files=files,spec=spec,table=table(end.with_suffix('.csv'),log),
                 trial=sha(mark(TRIAL,s)),seconds=monotonic()-tick,utc=utc()))
    b=read(end)
    assert b['files']==files and b['spec']==spec and b['trial']==sha(mark(TRIAL,s))
    assert b['table']==sha(end.with_suffix('.csv'))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review','details'))
    run(p.parse_args().stage)
