"""Test which part of a search depends on verified training rewards, with the forecast engine fixed."""
from value_claimdraft import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean,index,window,REGISTRY,FILES,HOME,LABEL,MASKS,ALL,PARTS,postings,
    OFFSETS,csr_matrix,csc_matrix,TOKEN,CLIPS,MAX_TERMS,SUPPORT,FREQUENT,STOP,measure,
    standard,strength,summary,candidates,shortlist,expand,PUBLISHED,readback,side,REGISTER,
    initial_rows,SIGN,source,items,BILL,SUBJECT,ranges,SPACE,STORAGE,INTAKE,FILE,REPORTS,WIRE,RESERVED,
    STRENGTH,RULES,INITIAL,library,local,global_,services,menu,re,key,readings,rooms,retrieve,convert,cold,
     MEMORY,START,EMBEDDINGS,DRAFT,LEDGER,LANGUAGE,FORMAT,screen,instructions,drafts,study,history,expansion)
import value_claimdesk
from value_clippingstudy import (vectors,storage,vi,META,signature,query,DRAFT_ARM,BASIC,
    AUTO,TRIAL as CARRIED,WIDTH,accept_topic,resolve,setup,cues,title_query,read_signal,sliced,
    DRAFTING,STATISTICAL,SEMANTIC,EXPAND,COLD,TOOLS,unique_orders)
from value_clippingask import ANGLES,header as ask,run,options
from value_clippingtrade import (DEFAULT,SAME,SAME_STAT,SAME_SEM,SAME_TOP,FORCE,BROAD,
    CONTROLS,COUNCIL,FRAMES,MARGINAL,EQUAL,FULL,price_data,agenda,appoint)
from value_clippingedit import POLICIES,SINGLE,STAGES_,present,DIRECTION
from value_inquiry import fetch
from value_incrementask import request
import value_clippingstudy,value_clippingtrade,value_clippingedit,value_inquiry,value_incrementask
import value_claimread
import value_claimdraft

from value_claimparse import recovered,parse_pair,size,identity,short,AUGMENTED,FLEX
import value_claimparse

SUBJECT_STEP='revise_rival'
KEY_STEP='revise_rival_terms'
SLIPS=SPACE/'expressions.json'
REV='Propose a better test for the two outcomes. The test should distinguish them using available reports. '
GUIDE=(REV+'You can change the topic freely or name an upstream event. Write only its short English '
       'description of 2 to 12 words. Use KEEP for the old topic or STOP to abandon unproductive searches.')
FEEDBACK=('Past trials use only earlier settled dates. The left terms support the alternative, '
          'right terms support the original. Saved is the improvement in probability loss per date '
          'times a thousand. Net is the total change in correct predictions averaged across three '
          'forecast models. Higher is better. No search or keeping the original earns zero. '
          'An additional filter can decline the search or ignore a retrieved result.')


def evidence(d,flag):
    x=d['pair'];labels=' | '.join(' '.join(a)for a in x)if x else '(no valid pair)'
    words=labels+'; informative on {}/{} dates'.format(d['visible'],d['n'])
    if flag==HIDDEN:return words+'; saved and net hidden'
    mul=1 if flag==PAID else -1
    return words+'; saved {:+.3f}; net {:+.2f}'.format(mul*1000*d['gain']/d['n'],mul*d['net'])


def panel(r,flag):
    return [FEEDBACK,'Earlier subject: '+(r['topic']or '(none)')]+[
       label+': '+evidence(r['past'][k],flag)for k,label in ((COLD,'Earlier draft'),(EXPAND,'Expanded'),
                                                   (SEMANTIC,'Semantic'),(STATISTICAL,'Statistical'))]


def questions():
    tasks={t:{}for t in TASKS}
    for r in recovered():
        t=r['t'];h=instructions(t,r)
        tasks[t][r['i']]={k:'\n'.join(h+panel(r,k)+[GUIDE])for k in STAGES_}
    return tasks


def settings(step):
    cfg=dict(version=sha(Path(__file__)),dep=[sha(Path(v.__file__))for v in
          (value_claimparse,value_claimread,value_claimdraft,value_clippingedit,value_clippingtrade,value_clippingstudy)],
          draft=sha(START),past=sha(AUGMENTED),embedding=sha(EMBEDDINGS),step=step,
          modes={k:list(v)for k,v in POLICIES.items()},seed=SEED,seeds=list(SEEDS),
          model=REVISION,temperature=0.,top_p=1.,system=digest(SYSTEM),output=LIMIT)
    if step==KEY_STEP:cfg['topics']=sha(done_path(MEMORY,SUBJECT_STEP))
    return cfg


@lru_cache(1)
def headlines():
    replies=run(SUBJECT_STEP,settings(SUBJECT_STEP),questions);items=[]
    for r in recovered():
        t=r['t'];answer=replies[t][r['i']];states={};proposal={}
        for stage in STAGES_:states[stage],proposal[stage]=accept_topic(answer[stage],r['topic'])
        for k in (SEMANTIC,STATISTICAL):
            test=r['requests'][k];states[k]=k;proposal[k]=' '.join(test[0])+' versus '+' '.join(test[1])
        states[COLD]='proposal';proposal[COLD]=r['topic']
        items.append(r|dict(headlines=proposal,topic_status=states,initial=answer))
    return items


def terms():
    jobs={t:{}for t in TASKS}
    for r in headlines():
        t=r['t'];a=instructions(t,r);jobs_=dict()
        for k,(topic,editor)in POLICIES.items():
            u=r['headlines'][topic]
            if not u or editor==EXPAND:continue
            h=a+(panel(r,editor)if editor!=COLD else [])
            jobs_[k]='\n'.join(h+['Test this subject: '+u,FLEX])
        if jobs_:jobs[t][r['i']]=jobs_
    return jobs


def resolve_(r,out):
    t=r['t'];z=train(t)
    q={};states={}
    for k,(topic,editor)in POLICIES.items():
        u=r['headlines'][topic]
        if not u:states[k]='no_topic';q[k]=[]
        elif editor==EXPAND:states[k]=EXPAND;q[k]=expansion(t,z,r,u)
        else:states[k],q[k]=parse_pair(out[k])
    for k in SINGLE:
        origin=k if k!=DRAFTING else EXPAND
        q[k]=r['requests'][origin];states[k]=origin
    q['auto_auto']=r['requests'][STATISTICAL]
    q['auto_terms']=expansion(t,z,r,r['headlines'][PAID])
    for k,a in [(SAME_STAT,STATISTICAL),(SAME_SEM,SEMANTIC),(SAME_TOP,'auto_terms')]:
        q[k]=short(q[a],size(q[FULL]))
        assert bool(q[k])==bool(q[FULL])
    for name,cells in FRAMES.items():
        common=min(size(q[v])for v in cells)
        for arm,k in zip(MARGINAL[name],cells,strict=True):
            q[arm]=short(q[k],common)
    return r|dict(words=q,states=states,replies=out)


@lru_cache(1)
def policies():
    c=settings(KEY_STEP);f=done_path(MEMORY,KEY_STEP)
    if not SLIPS.exists():
        output=run(KEY_STEP,c,terms)
        rows=[resolve_(v,output[v['t']].get(v['i'],{}))for v in headlines()]
        publish(SLIPS,dict(cfg=c,digest=digest(rows),raw=sha(f),rows=rows,utc=utc()))
    d=read(SLIPS)
    assert d['cfg']==c and d['digest']==digest(d['rows'])and d['raw']==sha(f)
    return d['rows']


def available(t):
    bank=[];requests=[];lookup={}
    for r in policies():
        if r['t']!=t:continue
        ref={}
        for k,v in r['words'].items():
            x=identity(v)
            if not x:ref[k]=-1;continue
            if x not in lookup:
                lookup[x]=len(requests);requests.append(x)
            ref[k]=lookup[x]
        bank.append(dict(i=r['i'],a=r['a'],b=r['b'],aim=r['aim'],indices=ref))
    return bank,requests


if __name__=='__main__':
    a=options()
    selector,fn=(SUBJECT_STEP,questions)if a.step=='idea'else (KEY_STEP,terms)
    if a.action=='finish':
        if a.step=='idea':
            for k in STAGES_:print(k,Counter(r['topic_status'][k]for r in headlines()))
        else:
            for k in POLICIES:print(k,Counter(r['states'][k]for r in policies()))
    else:run(selector,settings(selector),fn,a.physical,a.action=='prepare')
