"""Learn what to ask and how to find it, keeping the selection and wording interventions separate."""
from value_clippingstudy import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean)
from value_wordwire import LABEL,HOME,TOKEN,BLOCK,INVENTORY,side
import value_wordwire,value_pairbrief,value_casequestions,value_contrastbase,value_countertopic,re
from value_clippingask import (ROOT,BACKEND,BASE,WORD,DRAFT,NEWS,ANGLES,SUGGEST,TERMS,header,subject,names,
    initial,cfg,run,subjects,query_jobs,prompt,drafts,options)
from value_airedwords import (PUBLISHED,TALK,RULES,CHANNELS,readback,checked,csr_matrix,LENGTH)
from value_assimilate import normal
from value_topicunion import PRIMARY,PRIOR
from value_actionloss import condition
import value_clippingask,value_airedwords,value_assimilate,value_actionloss
from value_clippingdesk import (REFERENCE,NAMES,PROVIDERS,MAX_TERMS,SLAB,SUPPORT,FREQUENT,UNIT,REGULAR,STOP,
    READY,desk,shelf,counts,measure,observed,menu,contrast,standard,summary,signals,strength,candidates,
    shortlist,expand,dictionary,normal,condition,data)
import value_clippingdesk
from value_clippingseed import (vectors,storage,vi,META,signature,query,REGISTER,DRAFT_ARM,BASIC,MATCH,
    AUTO,TRIAL,WIDTH,accept_topic,resolve,initial_rows,setup,cues,title_query)
import value_clippingseed,value_inquiry,value_incrementask
from value_clippingstudy import (PRIOR_FEEDBACK,DRAFTING,STATISTICAL,SEMANTIC,EXPAND,COLD,TOOLS,
    sliced,read_signal,semantic,rows,prior_feedback)
import value_clippingstudy

TOPIC='edit_news'
AUTHOR='edit_query'
STAGES_=(PAID,HIDDEN,MOVED)
NONE='unused'
FULL=BOTH
POLICIES={NEITHER:(HIDDEN,HIDDEN),NO_TOPIC:(HIDDEN,PAID),NO_WORD:(PAID,HIDDEN),FULL:(PAID,PAID),
     'reverse_subject':(MOVED,PAID),'reverse_terms':(PAID,MOVED),
     'statistical_topic':(STATISTICAL,PAID),'semantic_topic':(SEMANTIC,PAID),
     'statistical_terms':(PAID,EXPAND),'untrained_subject':(COLD,PAID),
     'trained_subject_cold_terms':(PAID,COLD)}
SINGLE=(STATISTICAL,SEMANTIC,COLD,DRAFTING)
TICKETS=ROOT/'orders_available.json'
COEFFICIENT=1000
DIRECTION=('Study completed trials. The saved loss compares each search with the same strong '
    'background forecast and is scaled by 1000 per date. Net correct is the total across dates '
    'averaged over trained predictors. Higher is better. A loss saving of zero is what no search earns. '
    'Consider both performance and coverage. Missing words can be revised.')
GUIDE=('Suggest one topic for a new training trial. You may invent a different subject. You can use '
       'news and local public reports even if television does not cover the location. '
       'If the prior topic was good write KEEP, to try a different one write only its English subject '
       'of two to twelve words, or write STOP to drop this idea. Do not specify a particular date or year.')
FORM=('Write your own one to six specific English keywords for an OR search, separated by spaces. '
      'One word per term. Avoid repetitions, explanations, filler, numbers or symbols. '
      'You can write STOP if a search would be unhelpful. A later policy may decline the search, '
      'so proposing a trial does not force a purchase.')


def present(d,mode):
    words=' '.join(d['terms'])if d['terms']else '(no search)'
    state='hits {}/{} dates'.format(d['visible'],d['n'])
    if mode==HIDDEN:return words+'; '+state+'; saved and net hidden'
    a=1. if mode==PAID else -1.
    return '{}; {}; saved {:+.3f}; net {:+.2f}'.format(words,state,
                 a*COEFFICIENT*d['gain']/d['n'],a*d['net'])


def evidence(v,mode):
    assert mode in STAGES_
    p=v['past']
    return [DIRECTION,'Prior proposal: '+(v['flexible']or '(none)'),
            'Its trial: '+present(p[COLD],mode),
            'Statistical trial: '+present(p[STATISTICAL],mode),
            'Semantic trial: '+present(p[SEMANTIC],mode),
            'Expansion of the proposal: '+present(p[EXPAND],mode)]


def stories():
    jobs={t:{}for t in TASKS}
    for v in prior_feedback():
        t=v['t']
        jobs[t][v['i']]={a:'\n'.join(header(t,v)+evidence(v,a)+[GUIDE])for a in STAGES_}
    return jobs


def config(step):
    v=dict(source=sha(Path(__file__)),step=step,lessons=sha(PRIOR_FEEDBACK),draft=sha(REGISTER),
      limit=LIMIT,revision=REVISION,seed=SEED,seeds=list(SEEDS),temperature=0.,top_p=1.,
      objectives={k:list(p)for k,p in POLICIES.items()},roles=list(STAGES_),system=digest(SYSTEM),
      dependencies=[sha(Path(m.__file__)) for m in (value_clippingstudy,value_clippingseed,
          value_clippingdesk,value_clippingask,value_casequestions,value_countertopic)])
    if step==AUTHOR:v['subjects']=sha(done_path(ROOT,TOPIC))
    return v


@lru_cache(1)
def themes():
    data_=run(TOPIC,config(TOPIC),stories)
    out=[]
    for v in prior_feedback():
        t=v['t'];i=v['i']
        answers=data_[t][i];topics={};states={}
        for k in STAGES_:
            states[k],topics[k]=accept_topic(answers[k],v['flexible'])
        for k in (SEMANTIC,STATISTICAL):
            states[k]=k;topics[k]=' '.join(v['requests'][k])
        topics[COLD]=v['flexible'];states[COLD]=v['entrance']
        out.append(v|dict(themes=topics,theme_status=states,topic_replies=answers))
    return out


def headline(v,topic):
    return header(v['t'],v)+['Subject for this search: '+topic]


def authors():
    jobs={t:{}for t in TASKS}
    for v in themes():
        group={}
        for k,(subject,m)in POLICIES.items():
            topic=v['themes'][subject]
            if not topic or m==EXPAND:continue
            parts=headline(v,topic)
            if m!=COLD:
                parts.extend(evidence(v,m))
                parts.append('Stay on the new subject: '+topic)
            group[k]='\n'.join(parts+[FORM])
        if group:jobs[v['t']][v['i']]=group
    return jobs


def fold(v,results):
    q={};states={}
    t=v['t'];d=dictionary(t);z=train(t)
    for k,(subject,m)in POLICIES.items():
        topic=v['themes'][subject]
        if not topic:states[k]='no_topic';q[k]=[]
        elif m==EXPAND:
            w=q[FULL]
            q[k]=expand(d,z,v,topic,len(w)or WIDTH)
            states[k]='automatic'
        else:
            states[k],q[k]=resolve(results[k])
    for k in SINGLE:
        q[k]=v['requests'][k]
        if k in (SEMANTIC,STATISTICAL):
            q[k]=semantic(t)[v['i']][:WIDTH]if k==SEMANTIC else shortlist(d,z,v)[:WIDTH]
        states[k]=k
    return v|dict(terms=q,states=states,term_replies=results)


@lru_cache(1)
def policies():
    cfg_=config(AUTHOR)
    a=done_path(ROOT,AUTHOR)
    if not TICKETS.exists():
        answers=run(AUTHOR,cfg_,authors)
        records=[]
        for v in themes():
            records.append(fold(v,answers[v['t']].get(v['i'],{})))
        publish(TICKETS,dict(spec=cfg_,answers=sha(a),data=records,digest=digest(records),utc=utc()))
    a_=read(TICKETS)
    assert a_['spec']==cfg_ and a_['answers']==sha(a)and a_['digest']==digest(a_['data'])
    return a_['data']


if __name__=='__main__':
    a=options()
    k,f=(TOPIC,stories)if a.step=='idea'else (AUTHOR,authors)
    if a.action=='finish':
        if k==TOPIC:
            for name in STAGES_:print(name,Counter(r['theme_status'][name]for r in themes()))
        else:
            for name in POLICIES:print(name,Counter(r['states'][name]for r in policies()))
    else:run(k,config(k),f,a.physical,a.action=='prepare')
