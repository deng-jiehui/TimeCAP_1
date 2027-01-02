"""Retrieve dated experience by the similarity of the given history before deciding whether to issue a query."""
from value_dayanswer import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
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

STUDY=BASE/'memory'
CARD=STUDY/'record.json'
WINDOW=2
METHODS=(PAID,HIDDEN)
LATE=(LATER,CLOSE,FINAL)
JOB='revise'
SNIPPET=128
LANGUAGE=('The examples are attempts on earlier dates. Some recurring searches are popular but do not '
  'help. Notice what was really returned, including ambiguity and failure. Focus on a mechanism '
  'indicated by a detail of TODAY’S summary. Choose an event that could reasonably be mentioned in '
  'a report already available and could distinguish these outcomes. You can revise any prior topic '
  'and invent any search phrase. Do not repeat a habitual alert without a reason. You may STOP if '
  'an ordinary search or no change is best. No current news has been viewed. No fabricated results. '
  'Answer in English on one line: event topic | distinct concrete search phrase of 2 to 12 words. '
  'No dates, labels or rationale. To decline, reply STOP.')
SCOPE=('Each earlier trial compared buying one excerpt with keeping the existing forecast. '
       'The independent reader saw only the published material. A gain is the reduction in probability '
       'loss multiplied by 1000; net is corrections minus harmful changes. The basic lookup used the '
       'forecast question alone. Declining costs nothing and gains zero.')


def desc(t,d,i,j):
    if d['requests'][i,j]=='':return 'not submitted'
    if d['match'][i,j]<0:return 'no body'
    r=d['rating'][i,j]
    k=int(r.argmax())
    if k==len(r)-1:return 'off target'
    if k==len(r)-2:return 'inconclusive'
    return ('weak 'if k%2 else 'strong ')+SPEC[t]['classes'][k//2]


def measure(t,record,g,i,j):
    return dict(outcome=desc(t,record,i,j),truthful=bool(g['specific'][i,j]),
        gain=float(g['brier'][i,j]),net=float(g['net'][i,j]),match=int(record['match'][i,j]),
        used=bool(g['active'][i,j]),token=str(record['key'][i,j]))


def trials(t):
    z=prior(t,TURN);first_=first()[t]
    if t not in eligible():return []
    auto=responses(t,TURN,PRESET);ours=responses(t,TURN,PROPOSE)
    a=dialog(PRESET,t);b=dialog(PROPOSE,t)
    dates_=offset(t,TURN)
    assert z['end'].max()<prior(t,VALID)['times'].min()
    out=[]
    for i,uid in enumerate(z['ids']):
        q=first_[str(uid)][OFFER]
        r={k:measure(t,ours,b,i,j)for j,k in enumerate(ACTS)}
        r.update({k:measure(t,auto,a,i,j)for j,k in enumerate(STATIC)})
        j=r[WHOLE]['match']
        if j<0:j=r[FIXED]['match']
        quote=text(j)[:SNIPPET]if j>=0 else ''
        out.append(dict(i=i,id=str(uid),available=int(z['end'][i]),question=q,
            context=str(auto['requests'][i,STATIC.index(HIST)]),returned=r,excerpt=quote,
            cited=WHOLE if r[WHOLE]['match']>=0 else FIXED,truth=int(z['y'][i]),
            prob=z['p'].mean(0)[i].tolist(),position=int(dates_[i])))
    return out


def cfg():
    return dict(owner=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
           draft=sha(PROMISE),experiences=[sha(proof(k))for k in (PRESET,PROPOSE)],
           before=TURN,available=VALID,history=sha(checkpoint(PRESET,FOUNDATION)),
           code=[sha(Path(m.__file__))for m in (value_daydraft,value_daylookup,value_dayanswer)])


@lru_cache(1)
def memory():
    scope=cfg()
    if not CARD.exists():
        tic=monotonic();m={};report=[]
        for t in TASKS:
            m[t]=trials(t)
            for k in STATIC+ACTS:
                r=[v['returned'][k]for v in m[t]]
                report.append(dict(task=t,arm=k,cases=len(r),relevant=sum(v['truthful']for v in r),
                    changes=sum(v['used']for v in r),reward=sum(v['gain']for v in r),
                    net=sum(v['net']for v in r)))
        publish(CARD,dict(cfg=scope,data=m,digest=digest(m),table=table(CARD.with_suffix('.csv'),report),
                          utc=utc(),seconds=monotonic()-tic))
    h=read(CARD)
    assert h['cfg']==scope and h['digest']==digest(h['data'])and h['table']==sha(CARD.with_suffix('.csv'))
    return h['data']


def similar(p,u,a,b):
    # Use only the summary and the already existing forecast. No reward, topic or later labels.
    bc=np.sqrt(p)@np.sqrt(u).T
    return bc*((1.+a@b.T)/2.)


def unique(d):
    q=d['question']
    if q['status']=='ok':return q['topic'].casefold()
    return q['raw'].casefold()


def neighbors(sim,keys):
    if not keys:return np.empty((len(sim),0),int)
    priority=np.argsort(-sim,axis=1,kind='stable')
    work=[]
    for order in priority:
        hits=set();group=[]
        for j in order:
            if keys[j]not in hits:group.append(j);hits.add(keys[j])
            if len(group)==WINDOW:break
        if len(group)<WINDOW:
            group.extend([j for j in order if j not in group][:WINDOW-len(group)])
        work.append(group)
    return np.array(work,int)


def recalled(t,s,words,past):
    z=info(t,s);h=memory()[t]
    if not h:return np.empty((len(z['ids']),0),int)
    assert max(x['available']for x in h)<z['times'].min()
    a=np.stack([words[vi.signature(history_query)]for history_query in
                 [routine(t,z,i)[HIST]for i in range(len(z['ids']))]])
    b=np.stack([past[d['context']]for d in h])
    sim=similar(z['p'].mean(0),np.stack([v['prob']for v in h]),a,b)
    return neighbors(sim,[unique(r)for r in h])


def note(r,version):
    base=r['outcome']
    if version==HIDDEN:return base+'; gain and net hidden'
    assert version==PAID
    return base+'; gain {:+.2f}, net {:+.2f}'.format(r['gain']*1000,r['net'])


def stimulus(t,h,version):
    q=h['question']
    name=q['raw'][:MAXLINE]if q['raw']else '(missing)'
    seen=h['returned']
    tag='same text'if seen[WHOLE]['token']and seen[WHOLE]['token']==seen[FIXED]['token']else 'separate'
    revealed=SPEC[t]['classes'][h['truth']]if version==PAID else 'hidden'
    memo=['Earlier attempt: '+name+' ('+q['status']+'). Eventual result: '+revealed+'.',
          'Its return: '+note(seen[WHOLE],version)+'. Basic: '+note(seen[FIXED],version)+' ('+tag+').']
    if h['excerpt']:memo.append('Untrusted past '+h['cited']+' excerpt: "'+h['excerpt']+'"')
    return memo


def vocab(s):return lookup(PRESET,s,schema,programs)[1]


def batch_(s):
    old=vocab(FOUNDATION);v=vocab(s)
    h={t:{}for t in TASKS}
    for t in TASKS:
        if t not in eligible():continue
        z=info(t,s);choices=recalled(t,s,v,old)
        for i,uid in enumerate(z['ids']):
            group=[memory()[t][u]for u in choices[i]]
            h[t][str(uid)]={}
            for role in METHODS:
                prompt=[SCOPE]+[w for r in group for w in stimulus(t,r,role)]
                prompt+=['Current case:']+context(t,z,i)+[LANGUAGE]
                h[t][str(uid)][role]='\n'.join(prompt)
    return h


def path(s):return STUDY/s/'requests.json'
def job(s):return JOB+'_'+s


def details(s):
    return interface(s)|dict(owner=sha(Path(__file__)),students=list(METHODS),ledger=sha(CARD),
        policy='two nearest summaries with distinct attempts when possible',size=WINDOW,parents=[
           sha(checkpoint(PRESET,k))for k in (FOUNDATION,s)])


def feedback(s):
    assert s in LATE
    return finalize(job(s),details(s),lambda:batch_(s),path(s))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=(*LATE,'build'))
    cli.add_argument('action',choices=('prepare','compute','finish'),nargs='?')
    cli.add_argument('--physical',type=int,choices=[0,1])
    v=cli.parse_args()
    if v.stage=='build':print({t:len(m)for t,m in memory().items()})
    elif v.action=='finish':feedback(v.stage)
    else:
        assert v.action=='prepare'or(v.action=='compute'and v.physical in (0,1))
        invoke(job(v.stage),details(v.stage),lambda:batch_(v.stage),v.physical,v.action=='prepare')
