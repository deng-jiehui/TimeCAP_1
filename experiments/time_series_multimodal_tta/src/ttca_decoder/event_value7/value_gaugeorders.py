"""Commit full and counterfactual requests before accessing the current panel."""
from value_gaugefit import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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

TRIAL='gaugecomparison'
DIR=ROOT/'search'
MANDATORY='everywhere'
POSSIBLE='query_eligible'
EXCESS='beat_focal'
UNCENSORED='no_retention_training'
SAME='same_day'
OPTIONAL='optional'
TOP_MATCH='same_event'
FOCAL_MATCH='same_focal'
OBJECT_MATCH='same_objects'
SIMPLE='auto_focal'
SIMPLE_DAY='auto_focal_day'
LIMITED='shortlist_day'
STRICT='exact_only'
MORE=(MANDATORY,POSSIBLE,EXCESS,UNCENSORED,SAME,OPTIONAL,TOP_MATCH,FOCAL_MATCH,OBJECT_MATCH,SIMPLE,SIMPLE_DAY,LIMITED)
PINNED=(SAME,TOP_MATCH,FOCAL_MATCH,OBJECT_MATCH,SIMPLE_DAY,LIMITED,ABSENT,FLIP)
VERSIONS=(*TOOLS,*COUPLED,*MORE)
COPIES=(REDACT,ALWAYS,STRICT,*(k for k in MOVES if k!=RESIDUAL))
LABELS=(*VERSIONS,*COPIES)
assert len(LABELS)==len(set(LABELS))


def main():
    return [','.join([BOTH,PRIOR,PRIMARY,AUTO,HISTORY,EQUAL_SIZE,SIMPLE,SAME,TOP_MATCH,FOCAL_MATCH,
              OBJECT_MATCH,TITLE,ABSENT,FOCUS,NO_TOPIC,NO_WORD,NEITHER,FIRST]),
              NO_TOPIC+','+NEITHER,NO_WORD+','+NEITHER]


def additional():
    return [','.join([BOTH,SHUFFLED,FLIPPED,PLAIN,BASIC,TASK,RESET,NO_FEEDBACK,NO_QUESTION,NO_PHRASE,
              CLASS,FLIP,MANDATORY,POSSIBLE,EXCESS,UNCENSORED,OPTIONAL,SIMPLE_DAY,LIMITED,REDACT,ALWAYS,
              STRICT,REFERENCE,AVERAGED,SUBTRACT,MISPAIRED,AVERAGE]),AUTO+','+PRIMARY,SIMPLE+','+PRIMARY]


def restrictions(menu,indices,j):
    h,x,y=menu[j];a=x[0];b=next(l for l in y if l!=a)
    same=[i for i in indices if menu[i][0]==h]
    reference=[i for i in same if menu[i][1][0]==a]
    target=[i for i in indices if menu[i][1][0]==a and menu[i][2][0]==b]
    assert same and reference and target
    return {TOP_MATCH:same,FOCAL_MATCH:reference,OBJECT_MATCH:target}


def assign(frame,allow,score,fallback,primary,only,extra,raw):
    by=frame['options'];menu=frame['menu']
    out={k:reserve(score,by[k],allow)for k in TOOLS}
    q=out[BOTH];requested=q>=0
    for k,choices in frame['links'].items():
        out[k]=np.array([choices[str(j)]if j>=0 else -1 for j in q],int)
    out[MANDATORY]=reserve_force(score,fallback,by[BOTH],np.ones_like(allow))
    out[POSSIBLE]=reserve_force(score,fallback,by[BOTH],allow)
    out[EXCESS]=reserve(np.sqrt(score*extra),by[BOTH],allow)
    out[UNCENSORED]=reserve(raw,by[BOTH],allow)
    out[SIMPLE]=reserve(primary,by[AUTO],allow)
    out[SIMPLE_DAY]=reserve_force(primary,only,by[AUTO],requested)
    out[SAME]=reserve_force(score,fallback,by[AUTO],requested)
    out[OPTIONAL]=reserve(score,by[AUTO],requested)
    out[LIMITED]=reserve_force(score,fallback,by[EQUAL_SIZE],requested)
    for k in (TOP_MATCH,FOCAL_MATCH,OBJECT_MATCH):out[k]=np.full_like(q,-1)
    for j in np.unique(q[requested]):
        stay=q==j
        for k,options in restrictions(menu,by[AUTO],j).items():
            out[k][stay]=reserve_force(score,fallback,options,stay)[stay]
    for k in PINNED:np.testing.assert_equal(out[k]>=0,requested)
    assert not np.any(requested&~allow)and set(out)==set(VERSIONS)
    for i in np.flatnonzero(requested):
        for k in (ABSENT,TOP_MATCH,FOCAL_MATCH,FLIP):assert menu[out[k][i]][0]==menu[q[i]][0]
        if out[TITLE][i]>=0:assert menu[out[TITLE][i]][0]==menu[q[i]][0]
    return out


def choose(t,s):
    z=prior(t,s);allow=possible(z)
    if t not in eligible():
        return {v:np.full(len(allow),-1,int)for v in VERSIONS}|dict(ids=z['ids'],allowed=allow)
    d=earned(t);p=z['p'].mean(0)
    assert d['end'].max()<z['times'].min()
    def price_(r):return ask_price(r,p,d['p'])
    def forced(r):
        _,g=value(r['gain'],r['delta'],r['active'],weights(p,d['p']))
        return np.where(r['active'].sum(0)[None]>=ENOUGH,g,-np.inf)
    current=reward(d,RESIDUAL);single=reward(d,FOCUS)
    score=price_(current);fallback=forced(current)
    contrast=dict(active=current['active'],**{k:current[k]-single[k]for k in ('gain','delta')})
    extra=price_(contrast)
    q=assign(lists()[t],allow,score,fallback,price_(single),forced(single),extra,price_(reward(d,'raw')))
    return q|dict(ids=z['ids'],allowed=allow,bid=score,extra=extra)


def meta(s):return DIR/s/'complete.json'


def config(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),study=TRIAL,s=s,prices=sha(TRAINED_ON),
            contract=sha(PROGRAMS),models=metadata(s),forecasts=sha(mark(COMP,s)),questions=main(),
            additional=additional(),arms=list(LABELS),parents=[sha(Path(m.__file__))for m in
               (value_gaugefit,value_caseorders,value_gaugeread,value_gaugeupdate)])


@lru_cache(2)
def register(s):
    tic=monotonic();f=meta(s);ledger()
    cfg=config(s)
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        files={};counts=[]
        for t in TASKS:
            g=f.parent/(t+'.json');path=g.with_suffix('.npz')
            if not g.exists():
                choices=choose(t,s);write_file(path,choices)
                rows=[dict(task=t,arm=k,assigned=len(choices[k]),allowed=int(choices['allowed'].sum()),
                    requested=int((choices[k]>=0).sum()),queries=len(np.unique(choices[k][choices[k]>=0])))
                     for k in VERSIONS]
                publish(g,dict(cfg=cfg,rows=rows,file=sha(path)))
            m=read(g);assert m['cfg']==cfg and m['file']==sha(path)
            files[t]=sha(g);counts.extend(m['rows'])
            print(utc(),s,t,[(r['arm'],r['requested'])for r in m['rows']if r['arm']in(BOTH,AUTO)],flush=True)
        publish(f,dict(cfg=cfg,files=files,stats=table(f.with_suffix('.csv'),counts),
             seconds=monotonic()-tic,utc=utc()))
    d=read(f)
    assert d['cfg']==cfg and d['stats']==sha(f.with_suffix('.csv'))
    return d


@lru_cache(14)
def commands(t,s):
    path=meta(s).parent/(t+'.json')
    assert sha(path)==register(s)['files'][t]and sha(path.with_suffix('.npz'))==read(path)['file']
    with np.load(path.with_suffix('.npz'),allow_pickle=False)as z:q=dict(z)
    np.testing.assert_equal(q['ids'],prior(t,s)['ids'])
    return q


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=(CLOSE,'review'))
    print(utc(),register(p.parse_args().stage)['seconds'])
