"""One proposed search, three automatic alternatives. Explicitly register overlap and refusal."""
from value_daylessons import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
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
import value_daylessons,value_dayblind
from value_dayblind import UNAIDED,RANDOM,PLACEBOS

PILOT='teaching'
CONTROLLED='matched'
COLD='hidden_outcomes'
REPEAT='identical_once'
BORROW='past_request'
DEFAULTS=STATIC
TRAINED_TOPIC='only_topic_feedback'
TRAINED_WORDS='only_phrase_feedback'
CHOICES=ACTS+(COLD,BORROW,REPEAT,TRAINED_TOPIC,TRAINED_WORDS,*PLACEBOS)
OPTIONS=STATIC+CHOICES
MIRROR='baseline'
COLLISION='duplicate'
FEE=STUDY/'schedule'
ECHO='copy'


def old(t,u):
    if u['status']!=ECHO:return ''
    s=canonical(u['raw']).strip('"`. ')
    assert decode(s)[0]==ECHO
    v=s.split('|')[0].strip('" `.')
    if (len(v)>MAXLINE or re.search(r'\b(?:19|20)\d{2}\b|[<>{}]',v)
            or not re.search('[a-zA-Z]{2}',v)):return ''
    return query(SPEC[t]['question']+' '+v)


def designs(t,current,earlier):
    proposal=current[PAID]
    new=written(t,proposal)
    new[COLD]=written(t,current[HIDDEN])[WHOLE]
    # Replay one real older request, if any. No re-ranking by outcome.
    new[BORROW]=next((written(t,u['question'])[WHOLE]for u in earlier if u['question']['status']=='ok'),'')
    new[REPEAT]=new[WHOLE]or old(t,proposal)
    # Two crossed interventions, used only on the common support of two valid proposals.
    # Deliberately retain repeated terms in these artificial pairs, without a second author call.
    control=current[HIDDEN]
    for key,u,v in ((TRAINED_TOPIC,proposal,control),(TRAINED_WORDS,control,proposal)):
        new[key]=written(t,dict(status='ok',topic=u['topic'],phrase=v['phrase']))[WHOLE]if (
                    u['status']=='ok'and v['status']=='ok')else ''
    for k in PLACEBOS:new[k]=written(t,current[k])[WHOLE]
    assert tuple(new)==CHOICES
    assert bool(new[THEME])==bool(new[CLAUSE])==bool(new[WHOLE])
    return new


@lru_cache(3)
def requests_(s):
    data_=feedback(s);counter=value_dayblind.outcomes(s)
    now=vocab(s);past=vocab(FOUNDATION)
    bytask={}
    for t in TASKS:
        z=info(t,s)
        if t not in eligible():
            bytask[t]=[{k:''for k in CHOICES}for i in z['ids']]
            continue
        choices=recalled(t,s,now,past)
        bytask[t]=[designs(t,data_[t][str(uid)]|counter[t][str(uid)],[memory()[t][j]for j in choices[i]])
                   for i,uid in enumerate(z['ids'])]
    return bytask


def signature_(label,s):
    assert label==PILOT and s==LATER
    return protocols(label,s,CHOICES,[sha(path(s)),sha(value_dayblind.file(s)),sha(CARD),sha(Path(__file__)),sha(checkpoint(PRESET,s))])


def arrange(label,t,s):
    assert label==PILOT and s==LATER
    return requests_(s)[t]


def support_(s):
    return dict(method=sha(Path(__file__)),stage=s,order=list(OPTIONS),seed=SEED,seeds=list(SEEDS),
        actual=sha(path(s)),controls=sha(value_dayblind.file(s)),basic=sha(file(PRESET,s)),bank=sha(CARD))


def form(s):
    return FEE/s/'scenarios.json'


@lru_cache(3)
def drafts(s):
    start=monotonic();f=form(s)
    if not f.exists():
        m=plan(PRESET,s,schema,programs);u=requests_(s)
        orders={};summaries=[]
        for t in TASKS:
            r=m[t]['work'];np.testing.assert_equal(m[t]['ids'],info(t,s)['ids'])
            orders[t]=[q|a for q,a in zip(r,u[t],strict=True)]
            for k in OPTIONS:
                strings=[x[k]for x in orders[t]if x[k]]
                counts=Counter(strings)
                summaries.append(dict(task=t,arm=k,total=len(r),submitted=len(strings),unique=len(counts),
                       largest=max(counts.values(),default=0)))
        publish(f,dict(cfg=support_(s),decisions=orders,digest=digest(orders),
             table=table(f.with_suffix('.csv'),summaries),utc=utc(),seconds=monotonic()-start))
    h=read(f)
    assert h['cfg']==support_(s)and h['table']==sha(f.with_suffix('.csv'))and h['digest']==digest(h['decisions'])
    return h['decisions']


@lru_cache(7)
def answered(t):
    m=earlier(t,LATER,PRESET);u=ratings_(PILOT,t,LATER,signature_)
    all_=merge(m,u)
    requested=np.array([[vi.signature(v[k])if v[k]else ''for k in OPTIONS]for v in drafts(LATER)[t]])
    np.testing.assert_equal(all_['requests'],requested)
    for name in ('key','match','stamp','scans'):
        # An identical addressable request always delivers the same recorded result.
        y=all_[name]
        for i,group in enumerate(requested):
            observed={}
            for j,v in enumerate(group):assert observed.setdefault(v,y[i,j])==y[i,j]
    return all_


if __name__=='__main__':
    cli=options((PILOT,),(LATER,))
    if cli.action=='prepare':drafts(cli.stage)
    dispatch(cli,signature_,arrange)
