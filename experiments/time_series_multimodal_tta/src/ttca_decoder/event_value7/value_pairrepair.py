"""Return one explicit tool rejection and permit a revised, verified search or a refusal."""
from value_pairedterms import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,LOW,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,locate,partition,timeline,
    price,amounts,evaluate_actions,deliver,TOP,correct,source,registered,extra,REGISTER,BENCHMARK,CLINIC,
    MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,choose,forecast,
    ROOT,CACHE_,SEAL,PREVIOUS,MECHANISM,venues,new_prior,train,options,view,compare,producer,END,DATA,ledger,payoff,offered,infer,weights)
from value_pairedterms import (WORK,INITIAL,DRAFT,TYPES,TEXT,TARGET,PEER,CLOCK,OPEN,PLANS,STYLE,SYSTEM,
    plan,PAID,HIDDEN,MOVED,parse,OUTSIDE,REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    vi,query,signature,storage,META,REVISION,LIMIT,clean,jobs_path,done_path,cleanid,direct,identifiers,
    index,service_info,goal,shuffle,settings,run,tag,row_title,term,headers,manifest,embed,rank,
    selected,words_for,saved,drafts)
from value_pairedterms import (TOPIC,REPORT,NUM,TRAINING,FACTOR,MULTIPLIER,GUIDE,lessons,scores,
    order,numeric,moved,render,show,topics,assignments,boot)
import value_pairbrief,value_pairlessonsseq,value_duelledger,re
from value_pairedterms import (WRITE,CLOSED,PILOT,HEADER,WRITER,RANK,TASK,entries,aliases,label,allow,
         prompt,words,resolve,parse_pair,completed)
from value_nominatebefore import (NEW,OLD,FREE,NAMES,HEADINGS,RESULT,finish,catalog)
import value_pairedterms,value_nominatebefore

ACTION='tool_response'
RECOVERY=WORK/'recovered.json'
UPFRONT='first_'
BLOCK='later_'
TAG='renewed_'
ERROR={
   'role':'A role is missing. Copy it even when the name looks familiar.',
   'conflict':'A record was given the wrong role. A related location or other index remains a reference.',
   'unknown':'A name was not found. An entire heading is not a record name.',
   'syntax':'The response cannot be read. Two record lookups need one vertical bar.',
   'duplicate':'The two records are identical.',
   'incomparable':'These records do not constitute a valid comparison in this archive.'}
RETRY=('You may keep the intention but revise either lookup or change the publisher for this exact '
       'measurement. See the available records below. Copy exactly the two lines identifying the two '
       'different records, separated by |. Keep both role labels. You may use two references. '
       'Both must come from the SAME heading. If this cannot be answered, return STOP or NEW '
       'followed by an unrestricted external search query. No commentary or predictions.')


def other(t,k):
    title=entries(t,k)[0]['quantity']
    return [m for m in index(t)if entries(t,m)[0]['quantity']==title]


def feedback(r):
    t=r['t'];k=r['heading']
    msg=[*goal(t,r|dict(aim=r['goal'])),'You asked: '+r['question'],
       'First result: '+index(t)[k]['title'],'Rejected: '+r['received'],ERROR[r['status']],RETRY]
    # Do not show prices, answers, ranks or ex post outcomes in this repair. The initial question
    # and the failure are its only feedback. A version is distinct even in one published series.
    for j in other(t,k):
        kind=index(t)[j]['service']
        msg.extend([index(t)[j]['title']+' — '+TEXT[kind]])
        people=aliases(t,j)
        if -1 in people:msg.append('Compare the named series to its EARLIER edition.')
        if kind==BENCHMARK:
            msg.append('This heading requires the US cash index and a single industry fund.')
        if not any(v['role']==TARGET for v in people.values()):
            msg.append('There is no LOCAL record in this heading.')
        for i in shuffle(t,r|dict(aim=r['goal']),people,'repair'):
            a=people[i]
            msg.append(a['role']+' '+a['key'])
    return '\n'.join(msg)


@lru_cache(1)
def rows():
    return {p+r['arm']+'_'+r['t']+'_'+r['i']:r for p,source_ in ((UPFRONT,completed()),(BLOCK,finish()))
          for r in source_ if r['status']in ERROR}


def jobs():
    out={t:{}for t in TASKS}
    for name,r in rows().items():
        out[r['t']].setdefault(r['i'],{})[name]=feedback(r)
    return out


def config():
    return settings()|dict(owner=sha(Path(__file__)),source=[sha(CLOSED),sha(RESULT)],
       previous=[sha(Path(m.__file__))for m in (value_pairedterms,value_nominatebefore)],stage=ACTION)


def reconcile(t,k,raw):
    if raw.strip().upper().startswith('NEW '):return 'outside',k,-1
    matches=[];why=''
    for u in other(t,k):
        flag,j=parse_pair(raw,aliases(t,u),allow(t,u))
        if j>=0:matches.append((flag,u,j))
        if u==k:why=flag
    if len(matches)==1:return matches[0]
    return ('ambiguous'if matches else why),k,-1


def correct_(r,raw):
    t=r['t'];k=r['heading']
    status,h,j=reconcile(t,k,raw)
    s=index(t)[h]['service'];a=r|dict(index=j,status=status,service=s,heading=h,
           initial_status=r['status'],old=r['received'],received=raw,old_heading=k)
    if j>=0:
        p=options(t,s)[j]
        assert p['key']==h and p['quantity']==entries(t,k)[0]['quantity']
        ids=aliases(t,h)
        def join(field):return ' | '.join(ids[p[x]][field]for x in ('left','right'))
        a.update(names=join('key'),roles=join('role'))
    return a


@lru_cache(1)
def repairs():
    cfg=config()|dict(instructions=sha(jobs_path(WORK,ACTION)),reply=sha(done_path(WORK,ACTION)))
    f=RECOVERY
    if not f.exists():
        x=run(ACTION,config(),jobs)
        data={name:correct_(r,x[r['t']][r['i']][name])for name,r in rows().items()}
        published=[r|dict(original=name)for name,r in data.items()]
        publish(f,dict(cfg=cfg,data=data,signature=digest(data),table=table(f.with_suffix('.csv'),published),
             utc=utc()))
    a=read(f)
    assert a['cfg']==cfg and a['signature']==digest(a['data'])and a['table']==sha(f.with_suffix('.csv'))
    return a['data']


def revised(prefix,path):
    out=[];remedy=repairs()
    for r in path:
        name=prefix+r['arm']+'_'+r['t']+'_'+r['i']
        if r['status']in ERROR:out.append(remedy[name])
        else:
            assert name not in remedy
            out.append(r)
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('prepare','compute','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    v=p.parse_args()
    if v.mode=='finish':
        print(Counter((r['initial_status'],r['status'])for r in repairs().values()))
        print(Counter((r['arm'],r['status'])for r in revised(BLOCK,finish())if r['arm']==BOTH))
    else:
        if v.mode=='compute':assert v.physical in (0,1)
        run(ACTION,config(),jobs,v.physical,v.mode=='prepare')
