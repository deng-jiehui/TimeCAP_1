"""Learn what was actually useful in past releases, comparing the same dates and event."""
from value_gaugeread import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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

OLDER=ROOT/'older'
CHECK=OLDER/'scores.json'
VIEWS=(RESIDUAL,FOCUS,SUBTRACT)
COLS=('loss','extra','net','used','received','as_requested','changed')


@lru_cache(6)
def universe(t):
    c=calendar(t);u=scope(t)
    n=len(catalog(c)['consequences'])
    return [key(e,ranked(u,i),ranked(u,j))for e in range(n)for i,j in permutations(u,2)]


def unique(items):return list(dict.fromkeys(x for x in items if x is not None))


def draft(t):
    return unique(executable(t,f)for d in initial()if d['t']==t for f in d['found'].values())


def grade(t,menu):
    z=combine(t);all_=readings(t,menu,z['ix'],(TRAINED,))
    rows=batches_(z,all_,0,VIEWS)
    d=rows[RESIDUAL];idx=d['index'];u=subset_(z,idx)
    assert np.all(u['end']<prior(t,TRAIN)['times'].min())
    available=all_['bill'][idx]>0
    focal=all_['focal'][idx];comp=all_['reference'][idx]
    assert not (available&(focal==comp)).any()
    applied=d['active'];brier=d['brier']
    changed=(d['net']!=0).sum(0)
    return dict(loss=brier.sum(0),extra=(brier-rows[FOCUS]['brier']).sum(0),net=d['net'].sum(0),
           used=applied.sum(0),received=available.sum(0),as_requested=all_['clean'][idx].sum(0),
           changed=changed,raw=rows[FOCUS]['brier'].sum(0),simple=rows[SUBTRACT]['brier'].sum(0),
           margin=(d['net']-rows[FOCUS]['net']).sum(0),first=int(u['times'].min()),
           through=int(u['end'].max()),n=len(idx))


def settings():
    return dict(header=sha(Path(__file__)),proposal=sha(ROUTES),seed=SEED,seeds=list(SEEDS),period=EARLY,
         setup=value_gaugeask.cfg(),views=list(VIEWS),regularization=RIDGE,limit=MAXIMUM,block=UNIT,
         code=[sha(Path(m.__file__))for m in (value_gaugeread,value_actionloss,value_assimilate,value_casereturn)])


def file(t,i):return OLDER/t/(str(i)+'.json')


def compute(t,cfg):
    tic=monotonic();menu=unique(universe(t)+draft(t));all_=[];keys={}
    for r in slice_rows(len(menu)):
        temp=menu[r]
        f=file(t,r.start)
        if not f.exists():
            scans=grade(t,temp);rows=[]
            for j,q in enumerate(temp):
                row={k:v[j].item()if isinstance(v,np.ndarray)else v for k,v in scans.items()}
                rows.append(dict(task=t,command=digest(q),event=q[0],x=q[1][0],y=q[2][0],**row))
            publish(f,dict(cfg=cfg,part=digest(temp),rows=rows,key=digest(rows)))
        b=read(f)
        assert b['cfg']==cfg and b['part']==digest(temp)and b['key']==digest(b['rows'])
        all_+=b['rows'];keys[str(r.start)]=sha(f)
    print(utc(),t,len(all_),round(monotonic()-tic,2),flush=True)
    return all_,keys


def run():
    tic=monotonic();cfg=settings()
    if not CHECK.exists():
        rows=[];keys={}
        for t in TASKS:
            if t not in eligible():continue
            results,keys[t]=compute(t,cfg)
            rows+=results
        publish(CHECK,dict(cfg=cfg,files=keys,table=table(CHECK.with_suffix('.csv'),rows),
              utc=utc(),seconds=monotonic()-tic))
    a=read(CHECK)
    assert a['cfg']==cfg and a['table']==sha(CHECK.with_suffix('.csv'))
    return a


@lru_cache(6)
def previous(t):
    hashes=run()['files'][t];entries={}
    for i,v in hashes.items():
        f=file(t,i);assert sha(f)==v
        for r in read(f)['rows']:
            assert r['command']not in entries
            entries[r['command']]=r
    return entries


@lru_cache(6)
def ordered(t):
    entries=previous(t)
    return {a:entries[digest(a)]for a in universe(t)}


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),run()['seconds'])
