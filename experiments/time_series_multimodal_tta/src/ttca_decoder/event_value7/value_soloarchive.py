"""Learn and validate genuinely one-result retrieval. Reuse the old focal losses when inputs agree."""
from value_gaugeunion import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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
from value_gaugetrial import RUN
import value_topicunion as joint
import value_gaugetrial
from value_gaugepatch import repaired,f as appended,SERVICE
from value_gaugeread import first_valid
import value_gaugepatch
from value_purchases import PREMIUM

DESK=ROOT/'solo'
RAW=VAULT/'solo'
BASE='original_panel'
EXPANDED='recovered_panel'
PANELS=(BASE,EXPANDED)
KINDS=('gain','active','delta','changed')
PARTS=DESK/'training'
TRAINING=PARTS/'complete.json'


def unique_int(xs):return list(dict.fromkeys(int(x)for x in xs if int(x)>=0))


@lru_cache(6)
def map_(t):
    menu=programs(t)
    plans=unique((event,order)for event,order,_ in menu)
    slots={q:i for i,q in enumerate(plans)}
    ids=np.asarray([slots[v[:2]]for v in menu],int)
    assert len(plans)==len(set(ids)) and (ids>=0).all()
    originals=np.full(len(plans),-1,int)
    for i,j in enumerate(ids):
        if originals[j]<0:originals[j]=i
    return plans,ids,originals


def lookup(t,sheet,ix,library):
    """Only the first available identifier is used. A second matching report is no longer required."""
    assert library in PANELS
    c=calendar(t)
    v=(repaired()if library==EXPANDED and c==SERVICE else monitor(c))
    u=aligned(t,ix);i=np.maximum(u,0)
    before=data(t)['times'][ix]
    assert np.all(catalog(c)['time'][i[u>=0]]==before[u>=0])
    rank=np.array([m[1]for m in sheet])
    assert all(set(row)==set(scope(t))for row in set(q[1]for q in sheet))
    valid=np.isfinite(v[TRAINED][i])
    event=np.array([m[0]for m in sheet],int)
    ok=valid[:,:,event].transpose(0,2,1)&(u>=0)[:,None,None]
    who=first_valid(ok,rank);have=who>=0
    record=(i[:,None],who)
    when=np.where(have,np.maximum(v['when'][record],v['through'][i,None]),0)
    bill=np.where(have,v['charge'][record],0)
    x=np.where(have,v[TRAINED][i[:,None],who,event[None,:]],np.nan)
    assert (when<before[:,None]).all()and np.array_equal(bill>0,have)
    assert np.array_equal(np.isfinite(x),have)
    return dict(x=x,ready=have,who=who,bill=bill,latest=when,exact=who==rank[None,:,0])


def changed(a,b):
    assert a.shape==b.shape
    return (~((a==b)|(np.isnan(a)&np.isnan(b)))).any(0)


def fit(t):
    t0=monotonic();z=combine(t);menu,mapping,originals=map_(t)
    prior_=earned(t);focal=reward(prior_,FOCUS)
    start=lookup(t,menu,z['ix'],BASE)
    extended=lookup(t,menu,z['ix'],EXPANDED)
    old=readings(t,[programs(t)[j]for j in originals],z['ix'],(TRAINED,))[TRAINED][:,:,0]
    assert np.all(~np.isfinite(old)|(old==start['x']))
    result_=dict(ids=prior_['ids'],times=prior_['times'],end=prior_['end'],p=prior_['p'],index=prior_['index'],
              menu=mapping,original=originals)
    previous_=old
    counts={}
    for panel,pending in ((BASE,start),(EXPANDED,extended)):
        current=pending['x'];cols=np.flatnonzero(changed(previous_,current))
        record={};counts[panel]=len(cols)
        for k in (*KINDS,'scale'):
            if panel==BASE:
                block=prior_[FOCUS+'_'+k]
                v=block[originals]if k=='scale'else block[:,originals]
            else:v=result_[BASE+'_'+k]
            record[k]=v.copy()
        if len(cols):
            estimates=trial_readings(z,current[:,cols],1)
            u=subset_(z,estimates['index'])
            np.testing.assert_equal(estimates['ids'],prior_['ids'])
            g=accepted(u,estimates)
            for k in KINDS:record[k][:,cols]=g[k]
            record['scale'][cols]=amounts(estimates)
        record['exact']=pending['exact'][prior_['index']]
        record['covered']=pending['ready'][prior_['index']]
        record['refitted']=cols
        result_.update({panel+'_'+k:v for k,v in record.items()})
        previous_=current
    rows=[]
    for j,(v,rank)in enumerate(menu):
        for panel in PANELS:
            r={k:result_[panel+'_'+k][:,j]for k in (*KINDS,'exact','covered')}
            rows.append(dict(task=t,code=j,panel=panel,topic=v,issuer=rank[0],
                observations=len(r['gain']),available=int(r['covered'].sum()),exact=int(r['exact'].sum()),
                used=int(r['active'].sum()),changed=int(r['changed'].sum()),gain=float(r['gain'].sum()),
                net=float(r['delta'].sum())))
    print(utc(),t,len(menu),counts,round(monotonic()-t0,1),flush=True)
    return result_,rows


def cfg():
    return dict(code=sha(Path(__file__)),original=sha(TRAINED_ON),proposal=sha(PROGRAMS),panels=list(PANELS),
       seed=SEED,seeds=list(SEEDS),append=sha(appended(0)),batch=UNIT,ridge=RIDGE,negative=PREMIUM,
       modules=[sha(Path(v.__file__))for v in (value_gaugefit,value_gaugeread,value_gaugepatch,
                      value_casereturn,value_actionloss,value_assimilate)])


@lru_cache(1)
def grade():
    tic=monotonic();spec=cfg();proof={}
    if not TRAINING.exists():
        rows=[]
        for t in TASKS:
            if t not in eligible():continue
            tag=PARTS/(t+'.json');store=RAW/(t+'.npz')
            if not tag.exists():
                f,r=fit(t);write_file(store,f)
                publish(tag,dict(spec=spec,rows=r,hash=sha(store)))
            a=read(tag);assert a['spec']==spec and a['hash']==sha(store)
            proof[t]=sha(tag);rows+=a['rows']
        publish(TRAINING,dict(spec=spec,files=proof,table=table(TRAINING.with_suffix('.csv'),rows),
                   seconds=monotonic()-tic,utc=utc()))
    b=read(TRAINING);assert b['spec']==spec and b['table']==sha(TRAINING.with_suffix('.csv'))
    return b


@lru_cache(6)
def learned(t):
    meta=PARTS/(t+'.json');store=RAW/(t+'.npz')
    assert grade()['files'][t]==sha(meta)and sha(store)==read(meta)['hash']
    with np.load(store,allow_pickle=False)as d:r=dict(d)
    np.testing.assert_equal(r['ids'],prior(t,TRAIN)['ids'])
    return r


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),grade()['seconds'])
