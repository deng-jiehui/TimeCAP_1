"""Build competing menus before grading them on the later training prefix."""
from value_witnessrevise import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,price,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,
    ROOT,VAULT,BEFORE,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,EVENT_MIN,CLOSE_BY,DECLARED,aligned,note,model)
import value_witnessmodel,value_casebooks,value_casehistory,value_pairedask
from value_caseindex import query,statements,order
from value_casequestions import TOKEN
from itertools import combinations,permutations
import value_caseindex,value_casequestions,value_countertopic,value_incrementask
from value_witnessask import (DRAFT,IDEAS,WORDS,FIRST_MAP,MAX_SOURCES,SUBJECT,SOURCE,MATCH,TASK,SEARCH,
     ACTUAL,pair,context,terms,corpus,encode,index,first)
from value_actionloss import infer
from value_casereturn import trial_readings
from value_replyorder import evaluate_actions,price as ask_price
from value_purchases import weights,value
import value_witnessask,value_actionloss,value_casereturn,value_replyorder,value_purchases
from value_witnessread import (SINGLE,RIVAL,SOLO,CLOCKS,CONTROLS,KEYS,TRAIL,PROFILES,program,canonical,
    read_order,collect,auxiliary,records)
import value_witnessread
from value_caserevise import (NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,SUBJECT as BOTH)
import value_caserevise
from value_witnessrevise import (REVISED,FEEDBACK,RECORDS,ROUTED,after,saved,updated)
import value_witnessrevise

RANK='auto_best'
FIXED='all_objects'
CLEVER='auto_pair'
REFER='auto_single'
BARE='without_terms'
OLD='same_draft'
EQUAL='same_without_feedback'
UNLEARN='same_without_idea'
BASEWORD='same_without_phrase'
ORIGINAL='class_words'
COMPARE=(BARE,OLD,EQUAL,UNLEARN,BASEWORD,ORIGINAL)
POOL=(*FACTOR,FIRST,MATCH,TASK,SEARCH,RANK,FIXED,CLEVER,REFER)
STAGE=ROOT/'inventory'
PROTOCOL=STAGE/'menu.json'
FIT=STAGE/'replay.json'


def dedup(values):return list(dict.fromkeys(values))


def forms(t):
    n=len(catalog(calendar(t))['consequences'])
    return [*combinations(range(n),2),*((j,j)for j in range(n))]


def stats(t,u,i,j):
    if i!=j:
        d=records()[t][int(u),min(i,j),max(i,j)]
        return (d['brier'],d['net'],d['aux_rate'],d['eligible'])
    # A single-event competitor uses past event skill averaged over the alternatives for that event.
    vals=[v for (e,a,b),v in records()[t].items()if e==u and i in (a,b)]
    return tuple(sum(d[k]for d in vals)for k in ('brier','net','aux_rate','eligible'))


def automatics(t,rows):
    # Same delivery allowance as an LLM query. No access to current returns, LLM choices or text.
    who=scope(t).tolist();z=catalog(calendar(t));pool={}
    baseline=dedup(tuple(sorted(f['which']))for r in rows if r['arm']==FIRST
                   for key,f in r['found'].items()if key in (TASK,SEARCH))
    for i,j in forms(t):
        s={e:stats(t,e,i,j)for e in who}
        def best(k):return sorted(sorted(who,key=lambda u:s[u][k],reverse=True)[:MAX_SOURCES])
        candidates=dedup([tuple(sorted(who[:MAX_SOURCES])),*(tuple(best(k))for k in (0,2,3)),*baseline])
        pool[i,j]=[program(g,i,j)for g in candidates]
    return pool


def references(t):
    rows=[r for r in first()+updated() if r['t']==t]
    slots={(r['arm'],r['slot']):r for r in rows}
    assert len(rows)==len(slots)
    menu=[];ids={}
    def enroll(order):
        if order is None:return -1
        if order not in ids:
            ids[order]=len(menu)
            menu.append(order)
        return ids[order]
    def resolve(r,k=ACTUAL):return enroll(read_order(r['found'].get(k)))
    options={u:[]for u in POOL}
    by_pair=automatics(t,rows)
    for (i,j),commands in by_pair.items():
        for cmd in commands:
            x=enroll(cmd)
            for k in (RANK,CLEVER if i!=j else REFER):options[k].append(x)
        options[FIXED].append(enroll(program(sorted(scope(t)),i,j)))
    trace=[];replacements={k:{}for k in COMPARE}
    for (arm,loc),r in slots.items():
        options[arm].append(resolve(r))
        trace.append(dict(arm=arm,slot=loc,code=resolve(r)))
        if arm==FIRST:
            for k in (TASK,SEARCH):options[k].append(resolve(r,k))
        if arm!=BOTH:continue
        options[MATCH].append(resolve(r,MATCH))
        u=resolve(r)
        if u<0:continue
        same={BARE:resolve(r,MATCH),OLD:resolve(slots[FIRST,loc]),EQUAL:resolve(slots[NEITHER,loc]),
             UNLEARN:resolve(slots[NO_TOPIC,loc]),BASEWORD:resolve(slots[NO_WORD,loc]),ORIGINAL:resolve(r,TASK)}
        for k,q in same.items():replacements[k].setdefault(str(u),q)
    options={k:dedup(u for u in values if u>=0)for k,values in options.items()}
    # Full choice of events, including each singleton, on exactly the agent-nominated reporting objects.
    match_event={};match_source={}
    for j in options[BOTH]:
        g,a,b=menu[j]
        match_event[str(j)]=[enroll(cmd)for cmd in by_pair[min(a,b),max(a,b)]]
        match_source[str(j)]=[enroll(program(g,u,v))for u,v in forms(t)]
    return dict(program=menu,options=options,paired=replacements,trace=trace,same_event=match_event,
        same_sources=match_source)


def config():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),first=sha(FIRST_MAP),
          updated=sha(ROUTED),older=sha(PROFILES),settings=value_witnessread.settings(),
          versions=list(POOL),pairs=list(COMPARE),epochs=UNIT,max_shift=MAXIMUM,
          learner=sha(Path(value_witnessrevise.__file__)))


@lru_cache(1)
def lists():
    tic=monotonic();spec=config()
    if not PROTOCOL.exists():
        items={t:references(t)for t in TASKS if t in eligible()}
        publish(PROTOCOL,dict(cfg=spec,plan=items,key=digest(items),utc=utc(),seconds=monotonic()-tic))
    a=read(PROTOCOL)
    assert a['cfg']==spec and a['key']==digest(a['plan'])
    return a['plan']


@lru_cache(7)
def programs(t):return [program(*v)for v in lists()[t]['program']]


def training(t):
    menu=programs(t);z=combine(t)
    out=collect(t,menu,z['ix'])
    record={};seen={}
    for k in KEYS:
        h=trial_readings(z,out[k],1);u=subset_(z,h['index'])
        np.testing.assert_array_equal(u['ids'],prior(t,TRAIN)['ids'])
        assert (u['phase']==1).all()
        g=accepted(u,h);seen[k]=g
        record[k+'_scales']=amounts(h)
        for field in ('active','gain','delta','changed'):record[k+'_'+field]=g[field]
        # Log raw post-reading payoff to price search without access to the learned retention decision.
        if k==TRAINED:
            record.update(ids=u['ids'],index=h['index'],through=h['through'],end=u['end'],p=h['p'],
                 raw_gain=h['brier'],raw_delta=h['net'],raw_active=h['active'])
    cut=prior(t,CLOSE)['times'].min()
    assert (u['end']<cut).all()
    aux=auxiliary(t,menu,cut)
    record['external']=np.asarray([d['aux_rate']for d in aux])
    record['surrogate']=np.asarray([d['aux_false']for d in aux])
    record['coverage']=out['count'][record['index']]
    current=seen[TRAINED]
    rows=[]
    for j,(who,a,b)in enumerate(menu):
        rows.append(dict(task=t,code=j,sources=','.join(catalog(calendar(t))['entities'][list(who)]),
            left=a,right=b,**aux[j],assigned=len(u['ids']),read=int((record['coverage'][:,j]>0).sum()),
            used=int(current['active'][:,j].sum()),changed=int(current['changed'][:,j].sum()),
            net=float(current['delta'][:,j].sum()),**{k:float(seen[k]['gain'][:,j].sum())for k in KEYS}))
    return record,rows


@lru_cache(1)
def ledger():
    tic=monotonic();plan_=lists();spec=config()|dict(frozen=sha(PROTOCOL))
    if not FIT.exists():
        items={};records_=[]
        for t in plan_:
            f=STAGE/(t+'.json');p=f.with_suffix('.npz')
            if not f.exists():
                matrix,rows=training(t)
                write_file(p,matrix)
                publish(f,dict(cfg=spec,rows=rows,file=sha(p)))
            h=read(f);assert h['cfg']==spec and sha(p)==h['file']
            items[t]=sha(f);records_.extend(h['rows'])
            for arm in (BOTH,RANK):
                codes_=plan_[t]['options'][arm]
                rows_=[h['rows'][j]for j in codes_]
                print(utc(),t,arm,len(rows_),sum(v['forecast']>0 and v['net']>=0 for v in rows_),
                      sum(v['forecast']>0 and v['net']>=0 and v['aux_rate']>0 for v in rows_),
                      round(monotonic()-tic,1),flush=True)
        publish(FIT,dict(cfg=spec,files=items,table=table(FIT.with_suffix('.csv'),records_),
              utc=utc(),seconds=monotonic()-tic))
    g=read(FIT)
    assert g['cfg']==spec and g['table']==sha(FIT.with_suffix('.csv'))
    return g


@lru_cache(7)
def earned(t):
    f=STAGE/(t+'.json');p=f.with_suffix('.npz')
    assert ledger()['files'][t]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as g:d=dict(g)
    np.testing.assert_equal(d['ids'],prior(t,TRAIN)['ids'])
    return d


def performance(d,k):
    return {w:d[k+'_'+w]for w in ('active','gain','delta','changed')}


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),ledger()['seconds'])
