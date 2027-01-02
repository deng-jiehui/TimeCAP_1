"""Give query authors the outcome of their previous idea. Mask or misassign rewards at one stage at a time."""
from value_casereturn import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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
    external,candidates,earlier,archive,records)
import value_caseweather
import value_casebooks,value_casequestions,value_incrementask,value_singletest
from value_actionloss import infer,UNIT
import value_caseindex,scipy.stats
from value_replyorder import evaluate_actions
from value_purchases import weights,value
import value_casehistory,value_actionloss,value_replyorder
import value_casereturn

BOX=DESK/'revision'
GOAL=BOX/'questions.json'
SET=BOX/'paired.json'
ROUTED=BOX/'compiled.json'
CONDITION='known'
SUBJECT='both'
NO_TOPIC='hidden_topic'
NO_WORD='hidden_writer'
NEITHER='both_hidden'
SHUFFLED='false_topic'
FLIPPED='false_writer'
LEVELS=(PAID,HIDDEN,MOVED)
FACTOR={SUBJECT:(PAID,PAID),NO_TOPIC:(HIDDEN,PAID),NO_WORD:(PAID,HIDDEN),NEITHER:(HIDDEN,HIDDEN),
        SHUFFLED:(MOVED,PAID),FLIPPED:(PAID,MOVED)}
NAME='case_subjects'
NEW='case_revisions'
MEASURES=('auxiliary','improvement','net','last','current')
MESSAGE=('Experience comes only from previously settled training cases. The catalog returns a proxy, not '
  'proof of the event. Drop a misleading idea or try a different one. The system retrieves 16 historical '
  'analogs from the same source using three past observable cues. Positive numbers are better. '
  'Scores in order are: external outcome loss saved versus recent examples, target loss saved versus '
  'leaving the prediction untouched, net target decisions fixed, target loss saved versus recent examples '
  'and versus using the current cues alone. Values can be noisy or withheld. Favor target benefits, '
  'not just accurate proxies. A new draft is free. An unsupported search can be declined.')
TEMPLATE=('Do not claim an exact match to a missing fact. You may test a proxy by naming what is actually '
          'recorded. Do not copy the quoted question if its measured result did not help.')


def scores(v,arm):
    assert arm in LEVELS
    if arm==HIDDEN:return '[withheld]'
    if not v:return '[unavailable]'
    return '['+' '.join(f'{x:+.3f}'for x in v)+']'


def metrics(d):return [float(d[k])for k in MEASURES]


def cycle(i,n):return (i+max(1,n//2))%n


def amounts_(history):
    active=[r for r in history if r['used']>0]
    return np.mean([metrics(u)for u in active],axis=0).tolist()if active else []


def describe(t,r,arm,level):
    state=r['found'].get(FIRST)
    baseline=('Earlier topic: '+(r['topic']or r['topic_status'])+'. Earlier query: '+
              (r['phrase']or r['word_status'])+'.')
    if not state:return baseline+' No verified proxy was requested.'
    reg=records(t);j=key(state)
    if arm==MOVED:
        c=catalog(calendar(t));e,v,f=j
        if level==TOPIC:j=identify(e,cycle(v,len(c['consequences'])))
        else:
            others=scope(t).tolist()
            j=identify(others[cycle(others.index(e),len(others))],v)
    return (baseline+' Actually mapped to '+state['by_key']+', '+state['event']+', '+
            ' | '.join(state['observed'])+' '+scores(metrics(reg[j]),arm)+'.')


def feedback(r,level,arm,topic=None):
    t=r['t'];reg=records(t);d=catalog(calendar(t));g=scope(t)
    lines=[MESSAGE,describe(t,r,arm,level)]
    if level==TOPIC:
        n=len(d['consequences'])
        lines.append('Average total score among active sources per verification event, with statistically '
              'selected cues. The scores below describe transfer to this target, not which outcome occurred.')
        for j,name in enumerate(d['consequences']):
            v=j if arm!=MOVED else cycle(j,n)
            estimate=amounts_([reg[identify(e,v)]for e in g])
            lines.append(name+' '+scores(estimate,arm))
    else:
        assert topic is not None
        j=topic['outcome']
        lines.append('This topic resolves to: '+d['consequences'][j]+'. Same-event results with '
                     'statistically chosen search cues, listed by publisher, not ranked by reward.')
        for i,e in enumerate(g):
            pos=e if arm!=MOVED else g[cycle(i,len(g))]
            assert identify(pos,j)in reg
            stats=metrics(reg[identify(pos,j)])
            lines.append(d['entities'][e]+' '+scores(stats,arm))
        lines.append('Name one source and conditions in natural language. Consider a different cue than the '
                     'earlier attempt. Any printed source name can be used.')
    lines.append(TEMPLATE)
    return '\n'.join(lines)


def specification_(step):
    return dict(code=sha(Path(__file__)),step=step,seed=SEED,seeds=list(SEEDS),history=sha(PROFILES),
        header=sha(OUTPUT),check=sha(GOAL)if step==TEXT else '',model=REVISION,system=digest(SYSTEM),
        temperature=0.,top_p=1.,limit=LIMIT,modes={k:list(v)for k,v in FACTOR.items()},
        parents=[sha(Path(m.__file__))for m in (value_caseindex,value_casequestions,
              value_casereturn,value_casehistory,value_casebooks)])


def jobs(step):
    prompts={t:{}for t in TASKS}
    if step==TEXT:after={(r['t'],r['slot'],r['arm']):r for r in selected()}
    for r in links():
        t=r['t'];slot=r['slot'];group={}
        if step==TOPIC:
            for k in LEVELS:group[k]=compose(t,r,step,feedback=feedback(r,step,k))
        else:
            for k,(q,w)in FACTOR.items():
                y=after[t,slot,q]
                if y['topic_status']!='ok':continue
                group[k]=compose(t,r,step,y['topic'],feedback(r,step,w,y['found'][ECHO]))
        prompts[t][str(slot)]=group
    return prompts


@lru_cache(4)
def generated(step,physical=None):
    assert step in (TOPIC,TEXT)
    cfg=specification_(step)
    q=prepare(BOX,step,cfg,lambda:jobs(step))
    f=jobs_path(BOX,step)
    print(utc(),step,read(f)['size'],read(f)['distinct'],read(f)['longest'],flush=True)
    return write(done_path(BOX,step),f,q,cfg,physical)


def choices():
    content=generated(TOPIC)
    rows=[]
    for t in TASKS:
        for i,r in plan(t).items():
            for k in LEVELS:
                state,choice=clean(content[t][i][k])
                rows.append(dict(t=t,slot=int(i),arm=k,**r,topic=choice,phrase='',topic_status=state))
    return rows


@lru_cache(1)
def selected():return resolve(NAME,choices(),GOAL)


def full():
    info={(r['t'],r['slot'],r['arm']):r for r in selected()}
    content=generated(TEXT)
    for t in TASKS:
        for i,r in plan(t).items():
            for a,(q,w)in FACTOR.items():
                d=info[t,int(i),q]
                if d['topic_status']=='ok':state,value_=clean(content[t][i][a])
                else:state,value_='na',''
                yield dict(t=t,slot=int(i),arm=a,**r,topic=d['topic'],phrase=value_,
                           topic_status=d['topic_status'],word_status=state)


@lru_cache(1)
def saved():
    tic=monotonic();spec=specification_(TEXT)|dict(source=sha(done_path(BOX,TEXT)))
    if not SET.exists():
        v=list(full())
        count={k:dict(Counter(u['word_status']for u in v if u['arm']==k))for k in FACTOR}
        publish(SET,dict(spec=spec,rows=v,table=table(SET.with_suffix('.csv'),v),key=digest(v),
           status=count,seconds=monotonic()-tic,utc=utc()))
    b=read(SET);assert b['spec']==spec and b['key']==digest(b['rows'])
    return b['rows']


@lru_cache(1)
def proposals():return resolve(NEW,saved(),ROUTED)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=(TOPIC,TEXT,'goals','check','terms','links','recall'))
    p.add_argument('--physical',type=int,choices=(0,1))
    p.add_argument('--delay',type=int,choices=DELAY,default=0)
    a=p.parse_args()
    if a.step in (TOPIC,TEXT,'goals','terms'):
        # Shared loaders only accept physical RTX 3090 0/1 as logical 2/3 and verify identity before loading.
        assert a.physical is not None
        if a.step in (TOPIC,TEXT):generated(a.step,a.physical)
        elif a.step=='goals':embed(NAME,choices(),a.physical)
        else:embed(NEW,saved(),a.physical)
    elif a.step=='check':print(utc(),Counter(r['topic_status']for r in selected()))
    elif a.step=='links':print(utc(),len(proposals()),read(SET)['status'])
    else:print(utc(),store(BOX,links()+proposals(),a.delay)['count'])
