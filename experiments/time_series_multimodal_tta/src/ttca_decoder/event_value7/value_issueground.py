"""Tell the author what the broad title query actually returned and ask for discriminating text."""
from value_appendices import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,digest,lru_cache,DAY,Counter,defaultdict,READY,ready,document,latest,BUCKET,ALT,
    AREA,RELEASE,hashkey,datetime,date,timezone)
from value_appendices import split,terms,records,INVENTORY
from value_appendices import (EARLY,TRAIN,CLOSE,STARTS,MAX_AGE,added,boundaries,provenance,text,
       storage,vi,signature,clean,META,LEDGER)
from value_appendices import (normalize,query,labels,load,calendar,state,DIM,matching,heading)
from value_appendices import (write_file,eligible,combine,prior,SPEC,fixed,plan,jobs_path,done_path,
        prepare,write,request,REVISION,SYSTEM,LIMIT,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE)
import value_minutespages,value_passagebank,value_fragmentindex,value_meaningbank,value_pairedask
from value_appendices import (ROOT,BANK,TRACK,ASSET,TYPE,DESCRIPTOR,FIRST_ID,sections,passage,spans,ref,
    title,end,visible,index)
import value_appendices
from value_pairedask import TOPICS as OLD,saved
from value_crossproposal import TOPICS as FIRST_TOPIC,interpreted
import value_crossproposal
from value_issuequery import (LOG,BOARD,BEFORE,ADDED,DELAYED,VERSION,split_by_issue,view,
    head_scores,choose,open_sections,take,issue_lookup)
from value_data import data,SETUP
import value_issuequery
from value_issuefiles import (FRESH,OLD_NEWS,WAIT,MODES,words,match,tag,loc,INBOX,PRIVATE,re)
import value_issuefiles
from value_issuenext import eligible_days,inbox,assemble
from value_topiccredit import split_times,evidence,MIN
from value_actionloss import control,infer
from value_singletest import (batches,subset_,possible,pay,amounts,accepted,MAXIMUM,
     RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,freeze,
     metadata,review_calibration,evaluate,reserve,result,pick)
from value_passagerevise import (BOTH,NO_TOPIC,NO_WORD,NEITHER,FAKE_TOPIC,FAKE_WORD,FACTOR,LEVELS)
from value_crossproposal import display
import value_issuenext,value_topiccredit,value_actionloss,value_assimilate,value_singletest
from value_issuelexicon import (HISTORY,TRACES,HEADS,CUES,HINTS,STAR,WORD_LIMIT,clause,keys,parse,positions,
    headlines,retrieve,sparse,corpus,periods,stable,vocabulary,inspect,detail,grade,inventory,learn)
import value_issuelexicon
from value_issueask import (PLAN as PREVIEW,QUESTIONS as EARLIER,ANSWERS as FIRST_ANSWERS,
    STAT,EXTRA,SCHEME,TOP_REQUEST,CUE_REQUEST,brief,parents,ratings,cues as original,rank,
    questions as proposed,answers as preliminary,topic as original_header)
import value_issueask

PLAN=ROOT/'ground'
QUESTIONS=PLAN/'questions.json'
ANSWERS=PLAN/'searches.json'
BROAD='wide_'
POS='A retrieval target must specify one to four required keywords from the title of a publication. '
NEXT=(POS+'A blank wildcard with a few exclusions is too broad. Choose a distinguishing subject that '
    'could give repeated, relevant evidence. Use words likely to appear together, not alternatives. '
    'Use the historical index above or new words. Output only the required keywords with spaces. '
    'No vertical bar, generic wildcard, labels or explanation. Write STOP only if indefensible.')
BODY=('Design a literal search within the complete publication. Write a group of English keywords that '
    'would support the favored outcome, then the character | then a group that would support the rival. '
    'The two groups must have no words in common. Each group has 1 to 6 words. The search measures '
    'each word separately and checks which side is more strongly present. Use earlier signs when '
    'available, and you may add new terms. This is a draft for a policy which can reject it before '
    'or after reading. No labels or explanation. If there is no contrast, use - in place of the '
    'right group. STOP if no search makes sense.')


def broad(raw):
    status,q=parse(raw)
    if status=='ok':return status,q
    # The original parser accepted a wildcard and a veto independently, but not in combination.
    parts=raw.lower().strip(' .').split('|')
    if len(parts)!=2 or parts[0].strip()!=STAR:return status,q
    omit=clause(parts[1])
    if not omit:return status,q
    return 'wide','| '+omit


@lru_cache(1)
def initial():
    return {(r['t'],r['slot'],r['arm']):r for r in proposed()}


def retry(t,r,i,mode):
    lines=original_header(t,r,i,mode).split('\n')[:-1]
    first=initial()[t,i,mode]
    status,q=broad(first['raw'])
    prev=inspect(t,q)if q else None
    lines.append('Previous title draft: '+first['raw']+'.')
    if not prev:lines.append('The draft had invalid syntax.')
    else:
        rows=retrieve(t,EARLY,q);unfiltered=retrieve(t,EARLY,STAR)
        days=int(np.sum((unfiltered>=0)&(rows==unfiltered)))
        lines+=['Of the matching training cases, '+str(days)+' would give exactly the same publication '
           'as an unrestricted search.','Total matches in this earlier index: '+str(prev['days'])+'.',
           'A result of the unrestricted search: '+learn()[t]['groups'][STAR]['sample'][:100]+'.']
    return '\n'.join([*lines,NEXT])


def cues(t,r,i,q,m,mode):
    base=original(t,r,i,q,m,mode).split('\n')[:-1]
    return '\n'.join([*base,BODY])


def config(step):
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),temperature=0.,top_p=1.,
        limit=LIMIT,model=REVISION,system=digest(SYSTEM),initial=sha(EARLIER),history=sha(TRACES),step=step,
        previous=sha(QUESTIONS)if step==TEXT else '',first=sha(FIRST_ANSWERS)if step==TEXT else '',
        arms={k:list(v)for k,v in SCHEME.items()},modules=[sha(Path(m.__file__))for m in
               (value_issuelexicon,value_issueask,value_issuenext,value_pairedask)])


def jobs(step):
    batch={t:{}for t in TASKS}
    if step==TEXT:d={(r['t'],r['slot'],r['arm']):r for r in questions()}
    for t in TASKS:
        for key,row in plan(t).items():
            i=int(key);u=batch[t][key]={}
            if step==TOPIC:
                for k in LEVELS:u[k]=retry(t,row,i,k)
            else:
                for k,(j,l)in SCHEME.items():
                    r=d[t,i,j]
                    if r['topic']:u[k]=cues(t,row,i,r['topic'],r['content'],l)
                    old=initial()[t,i,j]
                    if j!=STAT:
                        status,q=broad(old['raw'])
                        if status=='wide':u[BROAD+k]=original(t,row,i,'* '+q,inspect(t,q),l)
    return batch


@lru_cache(6)
def launch(step,physical=None,only=False):
    learn()
    if step==TEXT:questions()
    spec=config(step)
    batch=prepare(PLAN,step,spec,lambda:jobs(step))
    path=jobs_path(PLAN,step);b=read(path)
    print(utc(),step,b['size'],b['distinct'],b['longest'],flush=True)
    if not only:return write(done_path(PLAN,step),path,batch,spec,physical)

def expansion():
    raw=launch(TOPIC)
    for t in TASKS:
        for key,r in plan(t).items():
            for mode in (*LEVELS,STAT):
                s=raw[t][key][mode]if mode!=STAT else rank(t,r)
                ok,q=parse(s)if mode!=STAT else ('ok',s)
                if mode!=STAT and (q==STAR or '|'in q or len(q.split())>4):ok,q='invalid',''
                m=inspect(t,q)if q else {}
                yield dict(t=t,slot=int(key),**r,arm=mode,raw=s,status=ok,topic=q,content=m)


def generated():
    u=launch(TEXT);headers={(r['t'],r['slot'],r['arm']):r for r in questions()}
    for t in TASKS:
        for key,r in plan(t).items():
            for k,(j,m)in SCHEME.items():
                first=headers[t,int(key),j]
                ans=u[t][key].get(k,'')
                flag,v=parse(ans,False)if first['topic']else ('na','')
                yield dict(t=t,slot=int(key),arm=k,**r,topic=first['topic'],mode=j,feedback=m,word_status=flag,
                    status=first['status'],reply=ans,phrase=v,days=first['content'].get('days',0))
                if j==STAT:continue
                old=initial()[t,int(key),j]
                status,q=broad(old['raw'])
                if status!='wide':continue
                ans=u[t][key][BROAD+k]
                flag,v=parse(ans,False)
                yield dict(t=t,slot=int(key),arm=BROAD+k,**r,topic=q,mode=j,feedback=m,word_status=flag,
                    status=status,reply=ans,phrase=v,days=inspect(t,q)['days'])
    for r in preliminary():
        if r['mode']!=STAT and broad(initial()[r['t'],r['slot'],r['mode']]['raw'])[0]!='wide':
            yield r|dict(arm=BROAD+r['arm'])


@lru_cache(2)
def proof(step):
    tic=monotonic();f=QUESTIONS if step==TOPIC else ANSWERS
    cfg=config(step)|dict(output=sha(done_path(PLAN,step)))
    if not f.exists():
        rows=list(expansion()if step==TOPIC else generated())
        public=[{k:v for k,v in r.items()if k!='content'}for r in rows]
        publish(f,dict(cfg=cfg,rows=rows,key=digest(rows),table=table(f.with_suffix('.csv'),public),
                 seconds=monotonic()-tic,utc=utc()))
    v=read(f)
    assert v['cfg']==cfg and v['key']==digest(v['rows'])and sha(f.with_suffix('.csv'))==v['table']
    return v['rows']


def questions():return proof(TOPIC)
def answers():return proof(TEXT)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('prepare',TOPIC,'terms',TEXT,'finish'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.stage in (TOPIC,TEXT):
        assert a.physical is not None
        launch(a.stage,a.physical)
    elif a.stage=='prepare':launch(TOPIC,only=True)
    elif a.stage=='terms':
        print(utc(),Counter((r['arm'],r['status'])for r in questions()))
        launch(TEXT,only=True)
    else:print(utc(),Counter((r['arm'],r['word_status'])for r in answers()))
