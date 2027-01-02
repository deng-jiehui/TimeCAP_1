"""Train-time proposal without a purchase obligation. Earlier numerical scores and later reader are unchanged."""
from value_pairedterms import (WORK,INITIAL,DRAFT,TYPES,TOPIC,REPORT,NUM,TRAINING,FACTOR,MULTIPLIER,
        GUIDE,SYSTEM,plan,PAID,HIDDEN,MOVED,parse,OUTSIDE,REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,
        vi,query,signature,storage,META,REVISION,LIMIT,clean,jobs_path,done_path,cleanid,direct,identifiers,
        index,service_info,goal,shuffle,settings,run,tag,row_title,term,headers,manifest,embed,rank,
        selected,words_for,saved,drafts,lessons,scores,order,numeric,moved,render,show,topics,
        boot,CLOSED,TASKS,Path,sha,read,publish,digest,table,utc,ArgumentParser,lru_cache,Counter,
        prompt,assignment,completed)
import value_pairedterms as w
import value_pairlessonsseq as h

FREE='propose_before_buying'
NAMES='proposed_addresses'
HEADINGS=WORK/'proposals.json'
RESULT=WORK/'proposed_queries.json'
OLD=tuple(k for k,(a,b)in FACTOR.items()if a in (INITIAL,NUM))
NEW=tuple(k for k in FACTOR if k not in OLD)
SUGGEST=('You are the investigator in a TRAINING simulation. Propose a hypothesis for later trials '
    'even if past gains were negative. A separate learned decision can decline every search. '
    'This proposal commits no resources. Revise the draft to give the most informative feasible '
    'test. Return any single English archive search of 2 to 18 words including a measurement '
    'and its timing. You may request outside news. We will search before proposing two records. '
    'Write STOP if no identifiable measurement exists. No explanations.')


def inquiry(r,mode):
    prompt_=h.request(r,mode)
    before,anchor,after=prompt_.partition('Revise your query after the historical trial.')
    assert anchor and after and before.endswith('\n')
    return before+SUGGEST+(' Reply KEEP to repeat the matched topic.'if r['hit']else '')


def config():
    return h.config()|dict(alternative=sha(Path(__file__)),section=FREE,template=sha(REPORT),
                           reuse=list(OLD),fresh=list(NEW))


def jobs():
    out={t:{} for t in TASKS}
    for r in boot():out[r['task']][r['i']]={k:inquiry(r,k)for k in TRAINING}
    return out


@lru_cache(1)
def suggestions():
    x=run(FREE,config(),jobs)
    return [dict(task=r['task'],i=r['i'],a=r['a'],b=r['b'],aim=r['aim'],arm=k,old=r['hit'],
               answer=x[r['task']][r['i']][k])for r in boot()for k in TRAINING]


@lru_cache(1)
def titles():
    d=suggestions()
    return saved(FREE,d,words_for(d),config(),HEADINGS)


def catalog():
    return {(r['task'],r['i'],r['arm']):r|dict(hit=h.recover(r['task'],r['answer'],r['hit']))for r in titles()}


def wordcfg():
    return config()|dict(stage=NAMES,earlier=sha(CLOSED),authors=sha(Path(w.__file__)),topics=sha(HEADINGS))


def words():
    out={t:{}for t in TASKS}
    by=catalog()
    for r in boot():
        t=r['task'];i=r['i'];d=out[t][i]={}
        for k in NEW:
            a,b=FACTOR[k]
            u=by[t,i,a]
            if u['hit']and b!=NUM:d[k]=prompt(u,b)
    return out


@lru_cache(1)
def finish():
    cfg=wordcfg()|dict(job=sha(jobs_path(WORK,NAMES)),reply=sha(done_path(WORK,NAMES)))
    f=RESULT
    if not f.exists():
        x=run(NAMES,wordcfg(),words)
        by=catalog()
        ref={(r['t'],r['i'],r['arm']):r for r in completed()if r['arm']in OLD}
        rows=[]
        for r in boot():
            t=r['task'];i=r['i']
            rows.extend(ref[t,i,k]if k in OLD else assignment(t,i,k,by,x)for k in FACTOR)
        publish(f,dict(cfg=cfg,rows=rows,signature=digest(rows),table=table(f.with_suffix('.csv'),rows),utc=utc()))
    v=read(f)
    assert v['cfg']==cfg and v['signature']==digest(v['rows'])and v['table']==sha(f.with_suffix('.csv'))
    return v['rows']


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('proposal','writer'))
    p.add_argument('mode',choices=('prepare','compute','embed','finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    v=p.parse_args()
    if v.mode in ('compute','embed'):assert v.physical in (0,1)
    first=v.step=='proposal'
    if v.mode=='finish':
        if first:print(Counter((r['arm'],r['status'])for r in titles()))
        else:
            for k in FACTOR:print(k,Counter(r['status']for r in finish()if r['arm']==k))
    elif v.mode=='embed':
        assert first
        embed(FREE,words_for(suggestions()),config(),v.physical)
    else:
        step,cfg,form=(FREE,config(),jobs)if first else (NAMES,wordcfg(),words)
        run(step,cfg,form,v.physical,v.mode=='prepare')
