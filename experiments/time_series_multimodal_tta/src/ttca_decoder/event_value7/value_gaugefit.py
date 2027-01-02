"""Later prefix evaluation for every predeclared source pair. Resume independently of LLM generation."""
from value_gaugeupdate import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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

ARCHIVE=ROOT/'estimates'
MEMORY=VAULT/'estimates'
PROGRAMS=ARCHIVE/'commands.json'
TRAINED_ON=ARCHIVE/'complete.json'
BANK='library'
EXTRA='proposals'
AUTO='auto_full'
HISTORY='auto_stable'
EQUAL_SIZE='auto_small'
ABSENT='neutral_reference'
RESET='original'
NO_FEEDBACK='no_feedback'
NO_QUESTION='no_question'
NO_PHRASE='no_phrase'
TITLE='topic_instead'
CLASS='class_instead'
FLIP='reverse_objects'
TOOLS=(*FACTOR,FIRST,TASK,BASIC,PLAIN,AUTO,HISTORY,EQUAL_SIZE)
COUPLED=(RESET,NO_FEEDBACK,NO_QUESTION,NO_PHRASE,TITLE,CLASS,FLIP,ABSENT)
PRICE=(RESIDUAL,FOCUS)


def build(t):
    menu=list(universe(t))
    indices={command:i for i,command in enumerate(menu)}
    def enroll(q):
        if q is None:return -1
        if q not in indices:
            indices[q]=len(menu)
            menu.append(q)
        return indices[q]
    records_={(v['arm'],v['slot']):v for v in initial()+updated()if v['t']==t}
    def ask(r,k=OBSERVED):return enroll(executable(t,r['found'].get(k)))
    options={k:[]for k in TOOLS};links={k:{}for k in COUPLED};trace=[]
    for (arm,slot),row in records_.items():
        j=ask(row)
        options[arm].append(j)
        trace.append(dict(arm=arm,slot=slot,code=j))
        if arm==FIRST:options[TASK].append(ask(row,TASK))
        if arm!=BOTH:continue
        for k in (BASIC,PLAIN):options[k].append(ask(row,k))
        if j<0:continue
        a,b,c=menu[j]
        v={RESET:ask(records_[FIRST,slot]),NO_FEEDBACK:ask(records_[NEITHER,slot]),
           NO_QUESTION:ask(records_[NO_TOPIC,slot]),NO_PHRASE:ask(records_[NO_WORD,slot]),
           TITLE:ask(row,BASIC),CLASS:ask(row,TASK),FLIP:enroll(key(a,c,b)),
           ABSENT:enroll(key(a,b,b))}
        for k,x in v.items():links[k].setdefault(str(j),x)
    by=ordered(t)
    options[AUTO]=list(range(len(universe(t))))
    options[HISTORY]=[i for i in options[AUTO]if by[menu[i]]['loss']>0. and by[menu[i]]['net']>=0.]
    options={k:unique(j for j in v if j>=0)for k,v in options.items()}
    # Same number of ordered combinations as 9B. Only the older, temporal prefix ranks this baseline.
    def score(i):
        u=by[menu[i]]
        return (u['loss']>0 and u['net']>=0,u['loss'],u['extra'],u['net'],u['as_requested'],-i)
    options[EQUAL_SIZE]=sorted(options[AUTO],key=score,reverse=True)[:len(options[BOTH])]
    assert all(q in indices for q in universe(t))
    return dict(menu=menu,options=options,links=links,trace=trace,first=len(universe(t)))


def settings():
    return dict(program=sha(Path(__file__)),source=sha(CHECK),seed=SEED,seeds=list(SEEDS),
        panel=value_gaugescore.settings(),block=UNIT,chunk=CHUNK,version=list(MOVES),prices=list(PRICE),
        correction=MAXIMUM,minimum=ENOUGH,all=list(TOOLS),linked=list(COUPLED),threshold=TOL)


@lru_cache(1)
def lists():
    cfg=settings()|dict(proposals=sha(INDEX),author=sha(Path(value_gaugeupdate.__file__)))
    tic=monotonic()
    if not PROGRAMS.exists():
        items={t:build(t)for t in TASKS if t in eligible()}
        publish(PROGRAMS,dict(cfg=cfg,items=items,key=digest(items),seconds=monotonic()-tic,utc=utc()))
    r=read(PROGRAMS)
    assert r['cfg']==cfg and r['key']==digest(r['items'])
    return r['items']


@lru_cache(6)
def programs(t):return [key(*q)for q in lists()[t]['menu']]


def learn(t,menu):
    z=combine(t);d=readings(t,menu,z['ix'])
    reads=batches_(z,d,1,MOVES)
    obs=reads[RESIDUAL];ix=obs['index'];u=subset_(z,ix)
    np.testing.assert_equal(u['ids'],prior(t,TRAIN)['ids'])
    assert np.all(u['end']<min(prior(t,CLOSE)['times']))
    record=dict(ids=u['ids'],times=u['times'],through=obs['through'],end=u['end'],p=obs['p'],index=ix)
    log={}
    for name,x in reads.items():
        record[name+'_scale']=amounts(x)
        if name not in PRICE:continue
        m=accepted(u,x)
        for field in ('gain','delta','active','changed'):record[name+'_'+field]=m[field]
        log[name]=m
    record.update(raw_gain=obs['brier'],raw_delta=obs['net'],raw_active=obs['active'])
    rows=[];v=log[RESIDUAL];r=log[FOCUS]
    for j,(topic,left,right)in enumerate(menu):
        rows.append(dict(task=t,command=digest(menu[j]),event=topic,target=left[0],peer=right[0],
            assigned=len(ix),bought=int((d['bill'][ix,j]>0).sum()),exact=int(d['clean'][ix,j].sum()),
            used=int(v['active'][:,j].sum()),changed=int(v['changed'][:,j].sum()),
            gain=float(v['gain'][:,j].sum()),net=float(v['delta'][:,j].sum()),
            single=float(r['gain'][:,j].sum()),single_net=float(r['delta'][:,j].sum())))
    return record,rows


def file(t,split_,i):return ARCHIVE/split_/t/(str(i)+'.json')
def asset_(t,split_,i):return MEMORY/split_/t/(str(i)+'.npz')


def store(t,stage):
    tic=monotonic();cfg=settings()|dict(stage=stage)
    single=universe(t)
    part=single if stage==BANK else programs(t)[len(single):]
    if stage==EXTRA:assert programs(t)[:len(single)]==single
    logs={};rows=[]
    for sl in slice_rows(len(part)):
        block=part[sl]
        dest=file(t,stage,sl.start);values=asset_(t,stage,sl.start)
        if not dest.exists():
            start=monotonic();record,examples=learn(t,block)
            write_file(values,record)
            publish(dest,dict(cfg=cfg,file=sha(values),part=digest(block),examples=examples,
                         seconds=monotonic()-start,utc=utc()))
        a=read(dest)
        assert a['cfg']==cfg and a['file']==sha(values)and a['part']==digest(block)
        logs[str(sl.start)]=sha(dest);rows+=a['examples']
    print(utc(),stage,t,len(rows),sum(r['gain']>0 and r['net']>=0 for r in rows),
             round(monotonic()-tic,1),flush=True)
    return logs,rows


def inventory(stage):
    tic=monotonic();cfg=settings()|dict(stage=stage)
    f=ARCHIVE/(stage+'.json')
    if stage==EXTRA:cfg.update(choices=sha(PROGRAMS))
    if not f.exists():
        refs={};rows=[]
        for t in TASKS:
            if t not in eligible():continue
            refs[t],cases=store(t,stage)
            rows+=cases
        publish(f,dict(cfg=cfg,files=refs,table=table(f.with_suffix('.csv'),rows),
             seconds=monotonic()-tic,utc=utc()))
    box=read(f)
    assert box['cfg']==cfg and box['table']==sha(f.with_suffix('.csv'))
    return sha(f),box['files']


@lru_cache(1)
def ledger():
    tic=monotonic()
    lists()
    a,bank=inventory(BANK);b,new=inventory(EXTRA)
    spec=settings()|dict(a=a,b=b,menu=sha(PROGRAMS))
    if not TRAINED_ON.exists():
        publish(TRAINED_ON,dict(spec=spec,files={BANK:bank,EXTRA:new},utc=utc(),seconds=monotonic()-tic))
    c=read(TRAINED_ON);assert c['spec']==spec and c['files']=={BANK:bank,EXTRA:new}
    return c


@lru_cache(2)
def earned(t):
    hashes=ledger()['files'];chunks=[]
    for section in (BANK,EXTRA):
        for i,s in sorted(hashes[section][t].items(),key=lambda x:int(x[0])):
            tag=file(t,section,i);src=asset_(t,section,i)
            assert sha(tag)==s and sha(src)==read(tag)['file']
            with np.load(src,allow_pickle=False)as z:chunks.append(dict(z))
    r={}
    for k in chunks[0]:
        if k in ('ids','times','through','end','p','index'):
            r[k]=chunks[0][k]
            for z in chunks[1:]:np.testing.assert_array_equal(z[k],r[k])
        else:r[k]=np.concatenate([z[k]for z in chunks],axis=0 if k.endswith('_scale')else 1)
    assert r['raw_gain'].shape[1]==len(programs(t))
    np.testing.assert_equal(r['ids'],prior(t,TRAIN)['ids'])
    return r


def reward(d,key_):return {f:d[key_+'_'+f]for f in ('gain','active','delta')}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('choice',choices=(BANK,EXTRA))
    if p.parse_args().choice==BANK:print(utc(),inventory(BANK)[0])
    else:print(utc(),ledger()['seconds'])
