"""A second, purely syntactic entrance. Do not reissue old topics or previously answered requests."""
from value_clippingdesk import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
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

from value_inquiry import fetch as vectors
from value_incrementask import storage,vi,META,signature
from value_pairbrief import query
import value_inquiry,value_incrementask

PATCH='named_indices'
REGISTER=ROOT/'flexible.json'
DRAFT_ARM='cold'
BASIC='rank'
MATCH='semantic'
AUTO='automatic'
TRIAL='headline_search'
WIDTH=4


def accept_topic(s,old=''):
    k,x=parse(s)
    if k==REPEAT and old:return k,old
    if k=='stop':return 'stop',''
    if k!='ok'or not 2<=len(x.split())<=18 or re.search(r'\b(?:19|20)[0-9]{2}\b',x):
        return 'invalid',''
    return 'ok',x


def resolve(s,old=()):
    s=s.lower().strip().strip('\x60". ')
    if s=='stop':return 'stop',[]
    if s=='keep'and len(old):return REPEAT,list(old)
    if not re.fullmatch(r'[a-z]+(?:[,\s]+[a-z]+)*',s):return 'invalid',[]
    tokens=re.split('[,\\s]+',s)
    terms=list(dict.fromkeys(w for w in tokens if w not in ('or','and')))
    disallowed={'no','stop','query','keep','terms','keywords','instead','revised','here'}
    if len(tokens)>MAX_TERMS+2 or set(tokens)&disallowed or not 1<=len(terms)<=MAX_TERMS:
        return 'invalid',[]
    if any(not TOKEN.fullmatch(w)for w in terms):return 'invalid',[]
    if not any(w not in STOP for w in terms):return 'invalid',[]
    if len(terms)!=len(tokens):return 'collapsed',terms
    return 'ok',terms


def recovered():
    for r in drafts():
        s,x=accept_topic(r['proposed'])
        assert not r['topic']or r['topic']==x
        yield r|dict(flexible=x,entrance=s)


def jobs():
    u={t:{}for t in TASKS}
    for r in recovered():
        if r['flexible']and not r['topic']:
            u[r['t']][r['i']]={WORD:prompt(r['t'],r,r['flexible'])}
    return u


def setting():
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),parent=sha(DRAFT),
                original=cfg(WORD),maximum=MAX_TERMS,terms=sha(Path(value_clippingdesk.__file__)))


@lru_cache(1)
def initial_rows():
    spec=setting()
    if not REGISTER.exists():
        a=run(PATCH,spec,jobs)
        records=[]
        for v in recovered():
            raw=v['response']if v['topic']else a[v['t']].get(v['i'],{}).get(WORD,'')
            state,words=resolve(raw)if v['flexible']else ('no_topic',[])
            records.append(v|dict(draft_words=words,draft_status=state,draft_response=raw))
        publish(REGISTER,dict(spec=spec,table=table(REGISTER.with_suffix('.csv'),records),
                rows=records,parents=sha(done_path(ROOT,PATCH)),utc=utc()))
    x=read(REGISTER)
    assert x['spec']==spec and x['table']==sha(REGISTER.with_suffix('.csv'))
    assert x['parents']==sha(done_path(ROOT,PATCH))
    return x['rows']


def setup(t,r):
    return ' '.join([SPEC[t]['question'],'Signs of',SPEC[t]['classes'][r['a']],ANGLES[r['aim']]])


def cues(txt):return 'Language about '+txt

def title_query(txt):return query(txt,2)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','compute','finish'))
    p.add_argument('--physical',type=int,choices=[0,1])
    v=p.parse_args()
    if v.action=='compute':assert v.physical is not None
    if v.action!='finish':run(PATCH,setting(),jobs,v.physical,v.action=='prepare')
    else:print(Counter(x['draft_status']for x in initial_rows()))
