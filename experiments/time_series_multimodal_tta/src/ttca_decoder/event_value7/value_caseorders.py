"""Logged intentions before retrieval. No current response, coverage or future fact sets a purchase price."""
from value_casegrade import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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
    NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,selected,saved,proposals,PLAIN,SLOT,LOCKED,MATCH,MATURE,POOL,
    FORCED,COSTS,PROTOCOL,FIT,SPECIFIC,NEWEST,HINT,lists,programs,ledger,earned,performance)
import value_caseweather
import value_casebooks,value_casequestions,value_incrementask,value_singletest
from value_actionloss import infer,UNIT
import value_caseindex,scipy.stats
from value_replyorder import evaluate_actions,price
from value_purchases import weights,value
import value_casehistory,value_actionloss,value_replyorder
import value_casereturn
import value_caserevise
import value_casegrade

TRIAL='caseverification'
DIR=DESK/'requests'
EARLY_REWARD='unverified'
AUTOMATIC='automatic'
DAY_ONLY='same_day'
FREE='same_day_free'
FACT_ONLY='external_only'
DEMAND='mandatory'
INSPECT='always_inspect'
REFERENCE='same_entity'
OUTPUT_COST='even'
PEER='even_peer'
VERSIONS=(*POOL,*FORCED,SPECIFIC,NEWEST,HINT,EARLY_REWARD,AUTOMATIC,DAY_ONLY,FREE,
        FACT_ONLY,DEMAND,INSPECT,REFERENCE)
COPIES=(ALWAYS,REDACT,LATE,LATEST,CURRENT,WRONG)
LABELS=(*VERSIONS,*COPIES,OUTPUT_COST,PEER)


def main():
    return [','.join([SUBJECT,PRIOR,PRIMARY,SMART,AUTOMATIC,AUTO,MATCH,DAY_ONLY,FREE,
           NO_TOPIC,NO_WORD,NEITHER,PLAIN,CURRENT,LATEST,WRONG]),
           OUTPUT_COST+','+PEER,NO_TOPIC+','+NEITHER,NO_WORD+','+NEITHER]


def additional():
    return [','.join([SUBJECT,FIRST,ECHO,SHUFFLED,FLIPPED,EARLY_REWARD,SLOT,LOCKED,MATURE,SPECIFIC,NEWEST,
         HINT,FACT_ONLY,DEMAND,INSPECT,REFERENCE,ALWAYS,REDACT,LATE]),SMART+','+PRIMARY,AUTOMATIC+','+PRIMARY]


def reserve_force(primary,backup,choices,eligible_):
    out=reserve(primary,choices,eligible_)
    use=(out<0)&eligible_
    if use.any():
        alt=reserve(backup,choices,use,True)
        out[use]=alt[use]
    return out


def schedule(frame,allow,raw,external,basic):
    program=frame['program']
    v=frame['options']
    score=raw*(external>0.)
    then_={k:reserve(score,v[k],allow) for k in POOL}
    query=then_[SUBJECT]
    seen_=query>=0
    for k,by in frame['paired'].items():
        then_[k]=np.asarray([by[str(idx)]if idx>=0 else -1 for idx in query],int)
    then_[EARLY_REWARD]=reserve(raw,v[SUBJECT],allow)
    then_[AUTOMATIC]=reserve(raw,v[SMART],allow)
    then_[FREE]=reserve(score,v[SMART],seen_)
    then_[DAY_ONLY]=reserve_force(score,basic,v[SMART],seen_)
    then_[FACT_ONLY]=reserve(np.broadcast_to(external,score.shape),v[SUBJECT],allow)
    then_[DEMAND]=reserve_force(score,basic,v[SUBJECT],np.ones_like(allow))
    then_[INSPECT]=reserve_force(score,basic,v[SUBJECT],allow)
    by_entity=defaultdict(list)
    for j in v[SMART]:by_entity[program[j][0]].append(j)
    found=np.full(len(query),-1,int)
    for i in np.flatnonzero(seen_):
        ids=by_entity[program[query[i]][0]]
        values=score[i,ids]
        if values.max()<=0:values=basic[i,ids]
        found[i]=ids[int(values.argmax())]
    then_[REFERENCE]=found
    assert set(then_)==set(VERSIONS)
    assert not np.any(seen_&~allow)
    for k in (DAY_ONLY,REFERENCE,SLOT,MATCH,PLAIN):np.testing.assert_equal(then_[k]>=0,seen_)
    for i in np.flatnonzero(seen_):
        assert program[then_[MATCH][i]][:2]==program[query[i]][:2]
        assert program[then_[REFERENCE][i]][0]==program[query[i]][0]
    return then_


def choose(t,s):
    z=prior(t,s)
    allowed=possible(z)
    if t not in eligible():
        return {v:np.full(len(allowed),-1,int)for v in VERSIONS}|dict(ids=z['ids'],allowed=allowed)
    d=earned(t)
    assert d['end'].max()<z['times'].min()
    frame=lists()[t]
    p=z['p'].mean(0);now=performance(d,MEASURED)
    b=price(now,p,d['p'])
    _,fallback=value(now['gain'],now['delta'],now['active'],weights(p,d['p']))
    # For compulsory queries prefer a source supported by early usable examples, even when every gain is negative.
    fallback=np.where(now['active'].sum(0)[None]>=ENOUGH,fallback,-np.inf)
    plan_=schedule(frame,allowed,b,d['auxiliary'],fallback)
    return plan_|dict(ids=z['ids'],allowed=allowed,price=b,certified=(d['auxiliary']>0))


def meta(s):return DIR/s/'complete.json'


def config(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),study=TRIAL,s=s,prices=sha(FIT),
            contract=sha(PROTOCOL),models=metadata(s),forecasts=sha(mark(COMP,s)),questions=main(),
            additional=additional(),arms=list(LABELS),parents=[sha(Path(m.__file__))for m in
               (value_casegrade,value_caserevise,value_casereturn,value_singletest,value_replyorder)])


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
            print(utc(),s,t,[(r['arm'],r['requested'])for r in m['rows']if r['arm']in(SUBJECT,SMART)],flush=True)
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
