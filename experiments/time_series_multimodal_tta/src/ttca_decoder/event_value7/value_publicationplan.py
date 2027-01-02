"""One question menu, with the same opportunities and same document for wording interventions."""
from value_pairedask import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,SPEC,write_file,
    combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,possible,pay,amounts,price,accepted,MAXIMUM,
    RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,freeze,metadata,
    review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,storage,vi,META,
    signature,permutations,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,prepare)
from value_pairedask import (fixed,normalize,query,labels,load,calendar,state,MAX_AGE,DIM,
    STORE,FIRST_DIR,STORE_PAIRS,SEARCH,TOPICS,AUTO,CLASS,TASK,BASIC,HELP,DEFAULTS,
    prompt,settings,draft,saved,automatic,strings,params,embed,probes)
from value_publicationindex import (RECORD,LOCAL,STAGES,facts,layout,visible,note,path,cfg,
   prepare_stage,index,mapping,document_rank,shelves,addresses,retrieve,values)
import value_pairedask,value_publicationindex,value_meaningbank
from value_passagecredit import (MEMO,DYNAMIC,TYPICAL,ABSOLUTE,BLIND,TASK_FIRST,CUE_FIRST,STATIC,
     TREAT,REFERENCE,FAMILY,LAMBDA,design,requests,weight,fit,scale,features,steps,evidence,grade,UNIT)
import value_passagecredit
from value_passagerevise import (EDIT,TAG,BOOK,BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,
    FAKE_WORD,FACTOR,LEVELS,history,revise,edits,all_items)
import value_passagerevise
from value_phraseplanseq import MECHANICAL,SIGNED,phrases
import value_phraseplanseq

CHART=STORE/'training'
PLAN=CHART/'plan.json'
HISTORY='passage_control_automatic'
LEARNED='automatic'
DATA='corpus'
DIRECT='task_only'
FULL='pool'
MENU=(*FACTOR,FIRST,LEARNED,DATA,DIRECT,FULL)
PEER='same_question'
TITLE='same_document'
BASIC_TOPIC='same_topic'
EARLIER='old_words'
EARLY_TERM='first_query'
NO_FITTING='without_feedback'
LOCKED='locked_topic'
CONSTANT='locked_words'
HISTORIC='historical_terms'
HISTORIC_TOPIC='historical_topic'
SAME_DAY='same_day'
PAIRS=(PEER,TITLE,BASIC_TOPIC,CUE_FIRST,EARLIER,EARLY_TERM,NO_FITTING,LOCKED,
       CONSTANT,HISTORIC,HISTORIC_TOPIC)


def alternatives(t):
    terms=phrases()[t]
    for k,u in terms.items():
        v=u[MECHANICAL]
        if v['query']:yield k,v['query']


def historic():
    return [dict(t=t,topic=x,phrase=x,slot=i)for t in TASKS if t in eligible()for i,x in alternatives(t)]


def fresh():
    a=probes(TAG,all_items());b=probes(HISTORY,historic())
    old={row['topic']for row in historic()}
    def get(x):return b(x)if x in old else a(x)
    return get


def configure(t,raw):
    base,lookup,indices=design(t,raw)
    pool={v:i for i,v in enumerate(base)};spec=SPEC[t];goal=spec['question']
    def add(a,b):
        if not a or not b:return -1
        return pool.setdefault((a,b),len(pool))
    actions={k:[]for k in MENU};actions[DIRECT]=indices
    waiting={k:{}for k in PAIRS}
    history_=dict(alternatives(t))
    for _,word in history_.items():actions[DATA].extend((add(word,word),add(goal,word),add(word,goal)))
    actions[LEARNED]=indices+actions[DATA]
    registry={(r['slot'],r['arm']):r for r in raw if r['t']==t}
    details=[]
    for (i,arm),r in registry.items():
        q,subject,writer,main=lookup[i,arm]
        details.append(dict(slot=i,arm=arm,reference=q,subject=subject,writer=writer,j=main))
        if main<0:continue
        actions[arm].append(main)
        if arm!=BOTH:continue
        previous=registry[i,FIRST]
        cls=str(r['b'])+'_'+str(r['aim'])
        if cls not in history_:cls=str(r['a'])+'_'+str(r['aim'])
        word=history_.get(cls,goal)or goal
        matched={PEER:q,TITLE:subject,BASIC_TOPIC:add(r['topic'],r['topic']),CUE_FIRST:writer,
              EARLIER:add(r['topic'],previous['phrase']),EARLY_TERM:lookup[i,FIRST][-1],
              NO_FITTING:lookup[i,NEITHER][-1],LOCKED:lookup[i,NO_WORD][-1],
              CONSTANT:add(registry[i,NO_TOPIC]['topic'],r['phrase']),
              HISTORIC:add(r['topic'],word),HISTORIC_TOPIC:add(word,r['phrase'])}
        assert set(matched)==set(PAIRS)
        for k,j in matched.items():waiting[k].setdefault(str(main),j)
    actions[FULL]=actions[LEARNED]+actions[BOTH]
    for k,v in actions.items():
        assert not v or min(v)>=0
        actions[k]=list(dict.fromkeys(v))
    for k in PAIRS:assert set(waiting[k])==set(map(str,actions[BOTH]))
    return dict(program=[list(v)for v in pool],rows=details,options=actions,match=waiting)


def spec():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),earlier=sha(TOPICS),
          conditions=sha(BOOK),history=sha(SIGNED),terms=[sha(META/(k+'.json'))for k in (TAG,HISTORY)],
          parents=[sha(Path(m.__file__))for m in
             (value_passagerevise,value_publicationindex,value_phraseplanseq,value_passagecredit)])


@lru_cache(1)
def catalog():
    tic=monotonic();cfg_=spec()
    if not PLAN.exists():
        inputs=all_items();v={t:configure(t,inputs)for t in TASKS if t in eligible()}
        publish(PLAN,dict(spec=cfg_,data=v,digest=digest(v),utc=utc(),seconds=monotonic()-tic))
    m=read(PLAN);assert m['spec']==cfg_ and m['digest']==digest(m['data'])
    return m['data']


def program(t):return [tuple(q)for q in catalog()[t]['program']]


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('embed','prepare'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage=='embed':
        # Same embedding library, visible logical 2 or 3 on verified physical RTX 3090 0 or 1.
        assert a.physical is not None
        embed(HISTORY,historic(),a.physical)
    else:
        for t,d in catalog().items():print(t,len(d['program']),{k:len(v)for k,v in d['options'].items()})
