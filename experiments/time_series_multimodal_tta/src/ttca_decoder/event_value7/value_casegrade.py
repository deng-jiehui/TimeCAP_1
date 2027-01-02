"""Frozen candidate menu, chronological payment and an independent check of transfer to the target."""
from value_caserevise import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address,
    combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,possible,pay,amounts,price,accepted,MAXIMUM,
    RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,LATE,starting,strict,mark,freeze,metadata,
    review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,storage,vi,META,
    signature,permutations,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,ROUND,RANGE,MOTIVE,plan,jobs_path,
    done_path,clean,intro,compose,prepare,report,OUTPUT,INDEX,AUTO,ECHO,embed,resolve,links,UNIT,K,
    SMART,MEASURED,CURRENT,LATEST,WRONG,KEYS,identify,key,machine,metadata_,specification,handle,response,
    flatten,store,PROFILES,JOIN,EARLIER,RATE,COMMON,pack,trial_readings,
    external,candidates,earlier,archive,records,BOX,GOAL,SET,ROUTED,SUBJECT,NO_TOPIC,NO_WORD,
    NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,selected,saved,proposals)
import value_caseweather
import value_casebooks,value_casequestions,value_incrementask,value_singletest
from value_actionloss import infer,UNIT
import value_caseindex,scipy.stats
from value_replyorder import evaluate_actions,price
from value_purchases import weights,value
import value_casehistory,value_actionloss,value_replyorder
import value_casereturn
import value_caserevise

PLAIN='same_keywords_off'
SLOT='matched_direct'
LOCKED='same_earlier'
MATCH='same_question'
MATURE='earlier_topic_only'
POOL=(*FACTOR,FIRST,ECHO,AUTO,SMART)
FORCED=(PLAIN,SLOT,LOCKED,MATCH,MATURE)
COSTS=DESK/'value'
PROTOCOL=COSTS/'menu.json'
FIT=COSTS/'estimates.json'
SPECIFIC='same_slot'
NEWEST='without_topic'
HINT='without_rewrite'


def references(t):
    slots={(d['arm'],d['slot']):d for d in links()+proposals() if d['t']==t}
    program=candidates(t,slots.values())
    pos={j:i for i,j in enumerate(program)}
    assert len(pos)==len(program)
    options={k:[]for k in POOL}
    options[SMART]=[pos[k]for k in machine(t)]
    paired={k:{}for k in (*FORCED,SPECIFIC,NEWEST,HINT)}
    trace=[]
    def match(r,arm):
        if arm not in r['found']:return -1
        return pos[key(r['found'][arm])]
    for (arm,i),r in slots.items():
        tags=[arm]
        if arm==SUBJECT:tags.extend((ECHO,AUTO))
        for mode in tags:
            code=match(r,mode)
            trace.append(dict(tag=mode,slot=i,j=code))
            if code<0:continue
            options[mode].append(code)
            if mode!=SUBJECT:continue
            e,v,terms=program[code]
            old=slots[FIRST,i];j=match(old,FIRST)
            # All rules use the earliest matching initial slot for repeated identical orders.
            repl={PLAIN:match(r,ECHO),SLOT:match(r,AUTO),LOCKED:j,MATCH:pos[identify(e,v)],
                  MATURE:match(old,ECHO),SPECIFIC:match(slots[NEITHER,i],NEITHER),
                  NEWEST:match(slots[NO_TOPIC,i],NO_TOPIC),HINT:match(slots[NO_WORD,i],NO_WORD)}
            for k,b in repl.items():paired[k].setdefault(str(code),b)
    assert all(paired[MATCH][str(j)]>=0 for j in options[SUBJECT])
    return dict(program=program,options={k:list(dict.fromkeys(v))for k,v in options.items()},
            paired=paired,trace=trace)


def config():
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),active=sha(BOX/'inventory_0.json'),
            proposal=sha(ROUTED),initial=sha(OUTPUT),alignment=sha(PROFILES),nhood=K,block=UNIT,
            alternatives=list(POOL),same=list(FORCED),keys=list(KEYS),
            code=[sha(Path(m.__file__))for m in (value_caserevise,value_casehistory,value_casereturn,
               value_actionloss,value_replyorder,value_singletest)])


@lru_cache(1)
def lists():
    tic=monotonic();cfg=config()
    if not PROTOCOL.exists():
        data_={t:references(t)for t in TASKS if t in eligible()}
        publish(PROTOCOL,dict(cfg=cfg,plan=data_,digest=digest(data_),seconds=monotonic()-tic,utc=utc()))
    a=read(PROTOCOL)
    assert a['cfg']==cfg and a['digest']==digest(a['plan'])
    return a['plan']


@lru_cache(7)
def programs(t):
    return [identify(*v)for v in lists()[t]['program']]


def training(t):
    menu=programs(t)
    z=combine(t)
    all_=pack(t,menu,z['ix'])
    q=prior(t,TRAIN)
    record={};seen={};d=None
    for k in KEYS:
        h=trial_readings(z,all_[k],1)
        a=amounts(h)
        u=subset_(z,h['index'])
        np.testing.assert_equal(h['ids'],q['ids'])
        assert np.all(u['phase']==1)and int(u['end'].max())<min(prior(t,CLOSE)['times'])
        g=accepted(u,h)
        if d is None:d=u
        else:np.testing.assert_equal(u['ids'],d['ids'])
        seen[k]=g
        record[k+'_scales']=a
        for l in ('active','gain','delta','changed'):record[k+'_'+l]=g[l]
    record.update(ids=u['ids'],index=h['index'],through=h['through'],end=u['end'],p=h['p'])
    begin=int(prior(t,CLOSE)['times'].min())
    forecasts=external(t,menu,begin)
    methods=seen[MEASURED];delta=methods['delta'];gain=methods['gain']
    record['auxiliary']=np.array([v['auxiliary'] for v in forecasts])
    # Report auxiliary forecasting skill separately. Benefit over a recent baseline need not mean
    # the underlying target is helped.
    rows=[]
    for j,command in enumerate(menu):
        bag=forecasts[j]
        inactive=~methods['active'][:,j]
        test=all_['requested'][h['index'],j]
        yes=all_['exposure'][h['index'],j]==K
        assert not np.any(~inactive&~yes) and not np.any(yes&~test)
        assert bag['settled_at']<begin
        rows.append(dict(task=t,code=j,**metadata_(calendar(t),command),**bag,assigned=len(yes),
            received=int(test.sum()),analogs=int(yes.sum()),applied=int((~inactive).sum()),
            changes=int(methods['changed'][:,j].sum()),net=float(delta[:,j].sum()),
            gain=float(gain[:,j].sum()),**{k:float(seen[k]['gain'][:,j].sum())for k in KEYS if k!=MEASURED}))
    return record,rows


@lru_cache(1)
def ledger():
    tic=monotonic();plan_=lists();spec=config()|dict(frozen=sha(PROTOCOL))
    if not FIT.exists():
        items={};records_=[]
        for t in plan_:
            f=COSTS/(t+'.json');p=f.with_suffix('.npz')
            if not f.exists():
                matrix,rows=training(t)
                write_file(p,matrix)
                publish(f,dict(cfg=spec,rows=rows,file=sha(p)))
            h=read(f);assert h['cfg']==spec and sha(p)==h['file']
            items[t]=sha(f);records_.extend(h['rows'])
            for arm in (SUBJECT,SMART):
                codes_=plan_[t]['options'][arm]
                rows_=[h['rows'][j]for j in codes_]
                print(utc(),t,arm,len(rows_),sum(v['gain']>0 and v['net']>=0 for v in rows_),
                      sum(v['gain']>0 and v['net']>=0 and v['auxiliary']>0 for v in rows_),
                      round(monotonic()-tic,1),flush=True)
        publish(FIT,dict(cfg=spec,files=items,table=table(FIT.with_suffix('.csv'),records_),
              utc=utc(),seconds=monotonic()-tic))
    g=read(FIT)
    assert g['cfg']==spec and g['table']==sha(FIT.with_suffix('.csv'))
    return g


@lru_cache(7)
def earned(t):
    f=COSTS/(t+'.json');p=f.with_suffix('.npz')
    assert ledger()['files'][t]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as g:d=dict(g)
    np.testing.assert_equal(d['ids'],prior(t,TRAIN)['ids'])
    return d


def performance(d,k):
    return {w:d[k+'_'+w]for w in ('active','gain','delta','changed')}


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),ledger()['seconds'])
