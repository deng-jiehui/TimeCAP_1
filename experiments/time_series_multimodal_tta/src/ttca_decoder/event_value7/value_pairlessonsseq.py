"""Return settled gains over both skipping and the statistical alternative to a free topic proposer."""
from value_pairbrief import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,LOW,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,locate,partition,timeline,
    price,amounts,evaluate_actions,deliver,TOP,correct,source,registered,extra,REGISTER,BENCHMARK,CLINIC,
    MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,choose,forecast,
    ROOT,CACHE_,SEAL,PREVIOUS,MECHANISM,venues,new_prior,train,options,view,compare,producer,END,DATA,ledger,payoff,offered,infer,weights)
from value_pairbrief import (WORK,INITIAL,DRAFT,TYPES,TEXT,TARGET,PEER,CLOCK,OPEN,PLANS,STYLE,SYSTEM,
    plan,PAID,HIDDEN,MOVED,parse,OUTSIDE,REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    vi,query,signature,storage,META,REVISION,LIMIT,clean,jobs_path,done_path,cleanid,direct,identifiers,
    index,service_info,goal,shuffle,settings,run,tag,row_title,term,headers,manifest,embed,rank,
    selected,words_for,saved,drafts)
import value_pairbrief,value_duelledger,re

TOPIC='revised_open'
REPORT=WORK/'topics.json'
NUM='statistical'
TRAINING=(PAID,HIDDEN,MOVED)
FACTOR={NEITHER:(HIDDEN,HIDDEN),NO_TOPIC:(HIDDEN,PAID),NO_WORD:(PAID,HIDDEN),BOTH:(PAID,PAID),
        'misplaced_topic':(MOVED,PAID),'misplaced_words':(PAID,MOVED),
        'numeric':(NUM,NUM),'numeric_topic':(NUM,PAID),'numeric_words':(PAID,NUM),
        'draft_topic':(INITIAL,PAID)}
MULTIPLIER=1000.
GUIDE=('Two older periods are separated by /. Each number is the average forecast loss saved '
     '(x1000) after subtracting the better average return of keeping the initial answer and '
     'the same archive automatic search. Positive is better. The first period used no search '
     'as reference. Blank means scores are hidden. Small differences may be chance.')


def outcome(h,first,second):
    # Do not even pass the last period's labels or returns into the score computation.
    p=h['p']
    w=p[:,second]*(1.-p[:,second]+p[:,first])
    w=(w+TOL)/(w.sum()+len(w)*TOL)
    g,n=payoff(h)
    assert len(h['gain'])==len(w)
    gain=(w@h['gain']-max(0.,float(w@g)))*MULTIPLIER
    return np.column_stack([gain,h['delta'].sum(0)-max(0.,n.sum())])


@lru_cache(72)
def lessons(t,s,a,b):
    v=ledger(t,s);r=train(t)
    dt=r['times'][v['index'][v['step']==THIRD]].min()
    signals=[]
    for u in (FIRST,SECOND):
        i=v['step']==u
        assert r['end'][v['index'][i]].max()<dt
        h={k:v[k][i]for k in ('rival','gain','delta','p')}
        signals.append(outcome(h,a,b))
    return np.stack(signals,axis=1)


@lru_cache(24)
def scores(t,a,b):
    g={}
    for k,r in index(t).items():
        x=lessons(t,r['service'],a,b)
        g[k]=x[r['rows']].mean(0)
    return g


def order(t,r,values,salt):
    keys=shuffle(t,r,values,salt)
    def score(k):
        g,n=values[k].T
        return (-min(g),-g.mean(),-n.mean())
    return sorted(keys,key=score)


def numeric(t,r):
    values=scores(t,r['a'],r['b'])
    ranked=order(t,r,values,'fields')
    return ranked[int(r['aim'])%len(ranked)]


def moved(t,r,names,why):
    keys=shuffle(t,r,names,why+'-shift')
    return dict(zip(keys,keys[1:]+keys[:1]))


def render(v):return '/'.join(f'{r[0]:+.2f}'for r in v)


def show(t,r,title,stat,mode,why):
    assert mode in TRAINING
    names=shuffle(t,r,title,why)
    permutation=moved(t,r,names,why)
    lines=[]
    for k in names:
        j=permutation[k]if mode==MOVED else k
        extra=''if mode==HIDDEN else ' ['+render(stat[j])+']'
        lines.append(title[k]+extra)
    return lines


def recover(t,answer,old=''):
    # Named headings are candidates. No record is returned or paid for until the writer checks it.
    words=' '.join(re.findall('[a-z0-9]+',answer.casefold()))
    titles={k:' '.join(re.findall('[a-z0-9]+',v['title'].casefold()))for k,v in index(t).items()}
    matches=[k for k,u in titles.items()if ' '+u+' ' in ' '+words+' ']
    if len(matches)==1:return matches[0]
    return old if len(matches)==0 else ''


@lru_cache(1)
def boot():
    return [r|dict(hit=recover(r['task'],r['answer'],r['hit']))for r in drafts()]


def request(r,mode):
    t=r['task'];fields={k:x['title']for k,x in index(t).items()}
    gains=scores(t,r['a'],r['b'])
    action=' Reply KEEP to repeat the matched topic.'if r['hit']else ''
    lead=['First draft: '+r['answer'],'Provisional match (inspect): '+fields.get(r['hit'],'none')+'.']
    items=show(t,r,fields,gains,mode,'fields')
    return '\n'.join([*goal(t,r),*service_info(t),*lead,GUIDE,
        'Each heading averages all two-record comparisons that it permits.',*items,
        'Revise your query after the historical trial. Decide whether one question could reliably add '
        'evidence beyond the default. Return any single English archive search of 2 to 18 words '
        'including a measurement and its timing. You may request outside news. We will search '
        'before proposing two records. Write STOP to decline. No explanations.'+action])


def proposals():
    jobs={t:{}for t in TASKS}
    for r in boot():
        jobs[r['task']][r['i']]={mode:request(r,mode)for mode in TRAINING}
    return jobs


def config():
    return settings()|dict(pilot=sha(DRAFT),update=sha(Path(__file__)),arms={k:list(v)for k,v in FACTOR.items()},
        score_multiplier=MULTIPLIER,section=TOPIC)


@lru_cache(1)
def replies():
    d=run(TOPIC,config(),proposals)
    return [dict(task=r['task'],i=r['i'],a=r['a'],b=r['b'],aim=r['aim'],arm=k,old=r['hit'],
                answer=d[r['task']][r['i']][k])for r in boot()for k in TRAINING]


@lru_cache(1)
def topics():
    data=replies()
    return saved(TOPIC,data,words_for(data),config(),REPORT)


@lru_cache(1)
def assignments():
    out={(r['task'],r['i'],r['arm']):r|dict(hit=recover(r['task'],r['answer'],r['hit']))for r in topics()}
    for r in boot():
        t=r['task'];i=r['i']
        out[t,i,INITIAL]=r|dict(arm=INITIAL)
        k=numeric(t,r)
        out[t,i,NUM]=r|dict(hit=k,status=NUM,text=index(t)[k]['title'],arm=NUM)
    return out


def go(mode,physical=None):
    if mode in ('compute','embed'):assert physical in (0,1)
    if mode=='prepare':run(TOPIC,config(),proposals,only=True)
    elif mode=='compute':run(TOPIC,config(),proposals,physical)
    elif mode=='embed':embed(TOPIC,words_for(replies()),config(),physical)
    else:print(Counter((x['arm'],x['status'])for x in topics()))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','compute','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    v=p.parse_args();go(v.mode,v.physical)
