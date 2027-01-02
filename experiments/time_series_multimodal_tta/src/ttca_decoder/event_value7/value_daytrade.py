"""Fit the option to decline before reading and the option to keep after reading on disjoint earlier dates."""
from value_daychoices import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,write_file,TRAIN,CLOSE,
    SEAL,eligible,MEAN,mark,result,pick,PRIMARY,PRIOR,rows,bank,slice_,FULL,SAME,DEFAULT,BROAD,
    REDACT,choose,forecast,normal,VAULT,HOME,CONTROL,VERSION,select,partition,dates,MAXIMUM,MIN,
    TICK,TOP,ALWAYS,PRICES,learned,tariff,agenda,INTAKE,FILE,SIGN,SUBJECT,library,source,items,
    WIRE,TOKEN,records,INVENTORY,signature,split,paragraphs,edition,materials,storage,vi,canonical,META,DB,
    datetime,timezone,re,json,gzip,sqlite3,TITLE,RELEASE,FILES,PROOF,LOCATION,TIMES,MAXAGE,
    slots,index,support,text,relevant,meta,vectors)
from value_clippingask import (SYSTEM,REVISION,LIMIT,prepare,write,jobs_path,done_path,PAID,HIDDEN,MOVED)
from value_countertopic import request
from value_casebook import CONTRACT,frequency
from value_index import query
from value_inquiry import fetch
import value_linebook,value_casebook,value_countertopic,value_signalbook,value_index
from value_daydraft import (TASK,BASE,DEPOT,FOUNDATION,LATER,FINAL,GROUPS,EARLY,PROMISE,OFFER,NONE,LENGTH,
    MAXLINE,RULES,portion,locations,info,history,context,generate,interface,invoke,decode,present,finalize,first)
import value_daydraft
from value_daylookup import (FIXED,HIST,DUAL,STATIC,THEME,CLAUSE,WHOLE,ACTS,PRESET,PROPOSE,LIMIT_CHARS,TEST,
    PREFIX,TIME,METHOD,routine,written,programs,protocols,schema,root,file,tag,checkpoint,plan,
    phrases,encode,lookup,highest,batch,summary,search_paths,search_for,returning,search,trace,article,
    assemble,judge_root,scores_file,judge_spec,judge,ratings,dispatch,options)
from value_signalresponse import (pay,amounts,evaluate_actions,forecast_panel,control,fisher,
      weights,price,deliver,strict,posterior,new_prior,seen,collect,empty,freeze,review_calibration,
      BASE as DIAGNOSE,pairs,evaluate,align,save_summary,REPS,BLOCKS,evaluator,training,absent,
      patch,probe,vote,RIDGE,TOL,ENOUGH)
from value_actionloss import condition,EPSILON,REGULARIZATION
from value_backcast import moved
import value_daylookup,value_signalresponse,value_pairs,value_trials,value_factorials as factorial
import value_bench,value_incrementbook,value_actionloss
from value_dayanswer import (BLIND,UNCERTAIN,UNFILTERED,RAW,STRENGTH,VIEWS,TURN,WARMUP,VALID,CHECK,SPLITS,
    AUDIT,LEDGER,part,offset,prior,take,merge,join,stack,ratings_,earlier,responses,collapse,exposure,
    regress,demean,scale,learn,apply,profile,paid,fee,proof,dialog)
import value_dayanswer
from value_daylessons import (STUDY,CARD,WINDOW,METHODS,LATE,JOB,SNIPPET,LANGUAGE,SCOPE,desc,
     measure,trials,memory,similar,unique,neighbors,recalled,note,stimulus,vocab,path,job,
     details,feedback)
import value_daylessons
from value_daychoices import (PILOT,CONTROLLED,COLD,REPEAT,UNAIDED,RANDOM,PLACEBOS,BORROW,TRAINED_TOPIC,TRAINED_WORDS,DEFAULTS,CHOICES,OPTIONS,MIRROR,COLLISION,FEE,ECHO,designs,requests_,signature_,arrange,support_,form,drafts,answered)
import value_daychoices,value_family,value_countertest,value_purchases

TRIAL='date_request'
ROOT=BASE/TRIAL
STORE=DEPOT/TRIAL
DONE=ROOT/'prices.json'
LOCKED='committed'
PEER='same_purse'
INDEPENDENT='independent_on_paid'
MATCH={k:'same_'+k for k in STATIC}
MUST='must_ask'
IMPOSE='always_ask'
AUTOALL='required_auto'
MATCH_FORCE='auto_if_valid'
INTEGRATE='agent_or_automatic'
REPLACE='replace_agent_by_auto'
SUPPLEMENT='automatic_plus_agent'
REPLAY='hidden_fallback'
FILLED={k:'fill_'+k for k in PLACEBOS}
CORE=STATIC+(FULL,THEME,CLAUSE,COLD,BORROW,REPEAT,*PLACEBOS)
WHAT={k:WHOLE if k==FULL else k for k in CORE}
CONTENT=(FIXED,CLAUSE,THEME,WHOLE)
TRAINING=(COLD,TRAINED_WORDS,TRAINED_TOPIC,WHOLE)
CELLS=dict(submitted=CONTENT,available=CONTENT,reward=TRAINING,disclosure=TRAINING)
DESIGN={k:tuple(k+'_'+str(i)for i in range(4))for k in CELLS}
BUDGET=CORE+(BROAD,MUST,IMPOSE,AUTOALL,PEER,INDEPENDENT,MATCH_FORCE,*MATCH.values(),
         INTEGRATE,REPLACE,SUPPLEMENT,REPLAY,*FILLED.values(),*(k for v in DESIGN.values()for k in v))
TECHNIQUE='Prepaid at most one search of identical dated body candidates with one blind reading. Identical returns pay identical rates.'


def record(h,v):
    # Automatic observations are the only fitting data for a common reader, including its final retention rate.
    m=len(STATIC)
    f={k:u[:,:m]for k,u in fee(v).items()}
    return f|dict(key=h['key'][:,:m])


def fraction(observations,n):
    v=join(*observations)
    w=exposure(np.where(v['active'],v['key'],''))
    out=[]
    for s in (-1,1):
        a=w*(v['sign']==s)
        gain=float((a*v['numerator']).sum())
        cost=float((a*v['denominator']).sum())
        supported=(a.sum(1)>0).sum()>=ENOUGH
        out.append(float(np.clip(gain/cost,0.,1.))if supported and cost>TOL else 0.)
    return np.tile(out,(n,1))


def payoff(t):
    m=len(OPTIONS)
    observations=[record(responses(t,TURN,PRESET),dialog(PRESET,t))]
    outcomes=[]
    for j,k in enumerate((VALID,CHECK)):
        z=prior(t,k)
        assert prior(t,(TURN,VALID)[j])['end'].max()<z['times'].min()
        h=take(answered(t),offset(t,k))
        mod=profile(t,k)
        paid_=paid(t,k,h,mod)
        coef=fraction(observations,m)
        result_=evaluate_actions(z,paid_,coef)
        r={**result_,**{s:paid_[s]for s in ('hit','specific','incidental','outside')}}
        r.update(raw_gain=paid_['brier'],raw_delta=paid_['net'],raw_active=paid_['active'],
          prior=z['p'].mean(0),end=z['end'],date=z['times'],submitted=h['requests']!='',
          row=z['ids'],phase=np.full(len(z['ids']),j),slope=np.full(len(z['ids']),mod['slope']),
          fraction=np.tile(coef[0],(len(z['ids']),1)))
        outcomes.append(r)
        observations.append(record(h,paid_))
    v=join(*outcomes)
    np.testing.assert_equal(v['row'],info(t,LATER)['ids'])
    return v|dict(coeff=fraction(observations,m))


def ledger(t):return ROOT/'prices'/(t+'.json'),STORE/'prices'/(t+'.npz')


def fit_spec():
    return dict(controller=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),technique=TECHNIQUE,
         readers=BLIND,labels=list(OPTIONS),orders=list(BUDGET),dates=list(SPLITS),
         previous=[sha(scores_file(PRESET,FOUNDATION)),sha(proof(PRESET)),sha(CARD),sha(form(LATER)),
                sha(scores_file(PRESET,LATER)),sha(scores_file(PILOT,LATER))],
         common='automatic only, at most unit mass per date, deduplicate responses by prompt',
         minimum=ENOUGH,ridge=RIDGE,maximum=MAXIMUM,controls=list(STATIC),
         code=[sha(Path(m.__file__))for m in (value_dayanswer,value_daylessons,value_daychoices,
            value_daylookup,value_signalresponse,value_purchases,value_countertest)])


def sales(t,g):
    report=[]
    for i,k in enumerate((VALID,CHECK)):
        ix=g['phase']==i
        for j,name in enumerate(OPTIONS):
            v={key:float(g[key][ix,j].sum())for key in ('submitted','hit','specific','incidental','outside',
                 'raw_active','raw_gain','raw_delta','active','gain','delta','changed')}
            a,b=g['fraction'][ix][0]
            report.append(dict(task=t,period=k,choice=name,n=int(ix.sum()),slope=float(g['slope'][ix][0]),
                     against=float(a),for_=float(b),**v))
    return report


def fit():
    start=monotonic();cfg=fit_spec()
    if not DONE.exists():
        files={};report=[]
        for t in TASKS:
            f,p=ledger(t)
            if not f.exists():
                g=payoff(t);write_file(p,g)
                publish(f,dict(cfg=cfg,file=sha(p),rows=sales(t,g)))
            r=read(f);assert r['cfg']==cfg and r['file']==sha(p)
            files[t]=sha(f);report+=r['rows']
            print(t,len(r['rows']),round(monotonic()-start,2),flush=True)
        publish(DONE,dict(cfg=cfg,files=files,table=table(DONE.with_suffix('.csv'),report),
               seconds=monotonic()-start,utc=utc()))
    h=read(DONE);assert h['cfg']==cfg and h['table']==sha(DONE.with_suffix('.csv'))


@lru_cache(7)
def market(t):
    f,p=ledger(t);g=read(DONE)
    assert g['cfg']==fit_spec()and g['files'][t]==sha(f)and read(f)['file']==sha(p)
    with np.load(p,allow_pickle=False)as a:return dict(a)


def quote(t,z):
    v=market(t)
    assert v['end'].max()<z['times'].min()
    p=z['p'].mean(0)
    score=price(v,p,v['prior'])
    _,backup=value_purchases.value(v['raw_gain'],v['raw_delta'],v['raw_active'],weights(p,v['prior']))
    return score,backup


def mask(offers):
    return np.array([[bool(v[k])for k in OPTIONS]for v in offers])


def rank(ok,score,fallback):
    n,m=ok.shape
    assert ok.shape==score.shape==fallback.shape and m==len(OPTIONS)
    def best(keys,forced=False):
        ids=np.asarray([OPTIONS.index(k)for k in keys])
        j=choose(score[:,ids],ok[:,ids],fallback[:,ids]if forced else None)
        return np.where(j>=0,ids[j],-1)
    def guard(who,flag):return np.where(flag,who,-1)
    v={k:best([action])for k,action in WHAT.items()}
    v[BROAD]=best(STATIC)
    v[AUTOALL]=best(STATIC,True)
    v[MUST]=best([WHOLE],True)
    valid=v[MUST]>=0
    submitted=v[FULL]>=0
    available=ok[:,OPTIONS.index(COLD)]
    # Fallback to a simple question is symmetric for a refused or malformed draft.
    v[IMPOSE]=np.where(valid,v[MUST],best([FIXED],True))
    v[REPLAY]=np.where(available,best([COLD],True),best([FIXED],True))
    for k,extra in FILLED.items():
        v[extra]=np.where(ok[:,OPTIONS.index(k)],best([k],True),best([FIXED],True))
    v[PEER]=guard(v[AUTOALL],submitted)
    v[INDEPENDENT]=guard(v[BROAD],submitted)
    v[MATCH_FORCE]=guard(v[AUTOALL],valid)
    for k,out in MATCH.items():v[out]=guard(best([k],True),submitted)
    # Offer one extra action and stop if no positive action exists. In a tie automatic wins.
    v[INTEGRATE]=best((*STATIC,WHOLE))
    v[REPLACE]=guard(v[AUTOALL],v[INTEGRATE]>=0)
    v[SUPPLEMENT]=np.where(v[BROAD]>=0,v[BROAD],v[FULL])
    cases=dict(submitted=submitted,available=valid,reward=submitted&available,disclosure=valid&available)
    for group,items_ in CELLS.items():
        flag=cases[group]
        for k,name in zip(items_,DESIGN[group],strict=True):
            ix=OPTIONS.index(k)
            assert ok[flag,ix].all()
            v[name]=guard(ix,flag)
    for k in (PEER,*MATCH.values()):np.testing.assert_equal(v[k]>=0,submitted)
    for k in (REPLAY,IMPOSE,*FILLED.values()):np.testing.assert_equal(v[k]>=0,v[AUTOALL]>=0)
    np.testing.assert_equal(v[INTEGRATE]>=0,v[REPLACE]>=0)
    np.testing.assert_equal(v[MUST]>=0,v[MATCH_FORCE]>=0)
    assert len(v)==len(BUDGET)and set(v)==set(BUDGET)
    for j in v.values():
        active=j>=0
        assert ok[np.flatnonzero(active),j[active]].all()
    return {k:v[k]for k in BUDGET}


def decide(t,z,s):
    return rank(mask(drafts(s)[t]),*quote(t,z))


def spec(s):
    return dict(module=sha(Path(__file__)),scenario=s,seed=SEED,seeds=list(SEEDS),orders=list(BUDGET),
         training=sha(DONE),prior=sha(SEAL),common=sha(mark('rival_evidence',s)),offers=sha(form(s)))


def mark_(s):return ROOT/s/'orders.json'


def reserve(s):
    now=monotonic();drafts(s);cfg=spec(s);m=mark_(s)
    if not m.exists():
        ledger={};report=[]
        for t in TASKS:
            p=m.parent/(t+'_orders.npz');f=p.with_suffix('.json')
            if not f.exists():
                z=rows(t,s)
                orders=decide(t,z,s)
                write_file(p,dict(ids=z['ids'],actions=list(orders),q=np.stack(list(orders.values()))))
                r=[dict(task=t,arm=k,paid=int((v>=0).sum()),own=int((v==OPTIONS.index(WHOLE)).sum()))for k,v in orders.items()]
                publish(f,dict(cfg=cfg,rows=r,hash=sha(p)))
            v=read(f);assert v['cfg']==cfg and v['hash']==sha(p)
            ledger[t]=sha(f);report+=v['rows']
        publish(m,dict(cfg=cfg,tasks=ledger,table=table(m.with_suffix('.csv'),report),
              utc=utc(),seconds=monotonic()-now))
    assert read(m)['cfg']==cfg and read(m)['table']==sha(m.with_suffix('.csv'))

def reserved(t,s,z):
    m=mark_(s)
    p=m.parent/(t+'_orders.npz');f=p.with_suffix('.json')
    h=read(m)
    assert h['cfg']==spec(s)and h['tasks'][t]==sha(f)and read(f)['hash']==sha(p)
    with np.load(p,allow_pickle=False)as a:
        np.testing.assert_equal(z['ids'],a['ids'])
        return dict(zip(map(str,a['actions']),a['q'],strict=True))



def authorized(orders,n):
    v=np.zeros((n,len(OPTIONS)),bool)
    for q in orders.values():
        active=q>=0
        v[np.flatnonzero(active),q[active]]=True
    return v


def request_spec(label,s):
    assert label==LOCKED and s in (CLOSE,FINAL)
    return protocols(label,s,OPTIONS,[sha(Path(__file__)),sha(mark_(s)),sha(form(s)),sha(DONE)])


def acquire(label,t,s):
    assert label==LOCKED
    z=info(t,s);offers=drafts(s)[t]
    v=authorized(reserved(t,s,z),len(offers))
    return [{k:offer[k]if allowed else ''for k,allowed in zip(OPTIONS,row,strict=True)}
             for offer,row in zip(offers,v,strict=True)]


if __name__=='__main__':
    x=ArgumentParser(description=__doc__)
    x.add_argument('stage',choices=('fit',CLOSE,FINAL))
    s=x.parse_args().stage
    if s=='fit':fit()
    else:reserve(s)
