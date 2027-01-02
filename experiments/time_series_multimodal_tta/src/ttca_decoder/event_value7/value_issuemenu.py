"""Materialize paired lexical searches, keeping explicit tokens and both directions for each action."""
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
from value_issueground import (PLAN,QUESTIONS,ANSWERS,BROAD,broad,questions,answers)
from value_topicprobe import gradients,orientation
from value_assimilate import normal
from value_soloarchive import (weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,
    evaluate_actions,unique_int)
import value_topicprobe,value_issueground,value_countertest,value_soloarchive

from itertools import combinations
METHOD='newissue'
STOCK=ROOT/'allocation'
MENU=STOCK/'programs.json'
AUTO='numeric_pair'
QUERY=EXTRA
TARGET='authored_header'
FULL='automatic'
FULL_SAME='automatic_retained'
EVERY='all_candidates'
EVERYTHING='any_heading'
PLAIN='first_usable'
WILD=BROAD+BOTH
WILD_NONE=BROAD+NEITHER
FIXED='same_issue'
SAME_CUE='same_cue'
POSITIVE='positive_only'
WRONG='inverse'
FIRST='top_word'
LEVEL_A='no_word_data'
CONTROL='hidden_at_order'
REVERSE='opposite'
NO_TRAIN='immediate'
SLOTS=(*SCHEME,AUTO,TARGET,FULL,EVERY,EVERYTHING,WILD,WILD_NONE,PLAIN)
ADAPTED=(FIXED,SAME_CUE,POSITIVE,WRONG,FIRST,LEVEL_A,CONTROL)
SPANS=(1,2,4,8,12)


def cue(phrase):
    a,b=keys(phrase)
    assert a.isdisjoint(b)
    return [(w,1)for w in sorted(a)]+[(w,-1)for w in sorted(b)]


def optimize(row,a,b,n):
    r=detail(row,a,b)
    if not r.size:return []
    sign,ranking=orientation(r)
    return [(row['words'][j],int(sign[j]))for j in ranking[:n]]


def index_(slot,a,b,topic,weighted):
    if not topic or not weighted:return None
    assert len(set(w for w,s in weighted))==len(weighted)and all(s in (-1,1)for w,s in weighted)
    if a>b:a,b=b,a;weighted=[(w,-s)for w,s in weighted]
    assert a<b
    return a,b,topic,tuple(sorted(weighted))


def menu(t):
    forms={};options={k:[]for k in SLOTS};paired={k:{}for k in ADAPTED};trace=[]
    heads={(r['slot'],r['arm']):r for r in questions()if r['t']==t}
    rows={(r['slot'],r['arm']):r for r in answers()if r['t']==t}
    old={(r['slot'],r['arm']):r for r in preliminary()if r['t']==t}
    groups=learn()[t]['groups']
    k=len(SPEC[t]['classes'])
    for v in heads.values():
        if v['topic']:groups=groups|{v['topic']:v['content']}
    assert len(rows)==len(plan(t))*(len(SCHEME)+len(FACTOR))
    def program(slot,a,b,topic,word):
        key=index_(slot,a,b,topic,word)
        return forms.setdefault(key,len(forms))if key else -1
    def add(label,slot,a,b,topic,word):
        j=program(slot,a,b,topic,word)
        options[label].append(j)
        trace.append(dict(label=label,slot=slot,topic=topic,size=len(word),q=j))
        return j
    for key,r in plan(t).items():
        i=int(key);a,b=r['a'],r['b']
        q=heads[i,STAT]['topic'];h=heads[i,PAID]['topic']
        # The statistical writer and 9B receive the same earlier publications for any chosen title.
        for name,heading in ((AUTO,q),(TARGET,h)):
            best=optimize(groups[heading],a,b,WORD_LIMIT)if heading else []
            add(name,i,a,b,heading,best)
        x=old[i,BOTH];add(PLAIN,i,a,b,x['topic'],cue(x['phrase']))
        for label in (*SCHEME,WILD,WILD_NONE):
            item=rows[i,label]
            words_=cue(item['phrase'])
            j=add(label,i,a,b,item['topic'],words_)
            if label!=BOTH or j<0:continue
            c=rows[i,NO_WORD];p=rows[i,NO_TOPIC]
            assert c['topic']==item['topic']==h
            positive=[x for x in words_ if x[1]>0]
            actions={FIXED:(h,optimize(groups[h],a,b,len(words_))),
                 SAME_CUE:(q,words_),POSITIVE:(h,positive),WRONG:(h,[(w,-s)for w,s in words_]),
                 FIRST:(h,words_[:1]),LEVEL_A:(h,cue(c['phrase'])),CONTROL:(p['topic'],cue(p['phrase']))}
            for tag,(txt,u)in actions.items():paired[tag].setdefault(str(j),program(i,a,b,txt,u))
    for a,b in combinations(range(k),2):
        for txt,row in groups.items():
            for size in SPANS:
                w=optimize(row,a,b,size)
                v=add(EVERY,-1,a,b,txt,w)
                if txt in learn()[t]['groups']:options[FULL].append(v)
                if txt==STAR:options[EVERYTHING].append(v)
    family=[]
    for a,b,h,kw in forms:
        family.append(dict(a=a,b=b,topic=h,terms=[v for v,s in kw],sign=[s for v,s in kw]))
    for label,x in options.items():options[label]=unique_int(x)
    assert set(options[FULL])<=set(options[EVERY])
    assert set(options[EVERYTHING])<=set(options[FULL])
    for d in paired.values():assert set(map(int,d))==set(options[BOTH])
    return dict(form=family,options=options,paired=paired,inputs=trace,
          end=learn()[t]['through'])


def cfg():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),slots=list(SLOTS),adapt=list(ADAPTED),
          lengths=list(SPANS),history=sha(TRACES),topic=sha(QUESTIONS),words=sha(ANSWERS),
          modules=[sha(Path(m.__file__))for m in (value_issuelexicon,value_issueground,value_topicprobe)])


@lru_cache(1)
def menus():
    tic=monotonic()
    if not MENU.exists():
        assert not (OUT/'frozen.json').exists()
        pack={t:menu(t)for t in TASKS if t in eligible()}
        rows=[dict(task=t,**v)for t,item in pack.items()for v in item['inputs']]
        publish(MENU,dict(cfg=cfg(),tasks=pack,key=digest(pack),utc=utc(),seconds=monotonic()-tic,
              table=table(MENU.with_suffix('.csv'),rows)))
    m=read(MENU)
    assert m['cfg']==cfg()and m['key']==digest(m['tasks'])and m['table']==sha(MENU.with_suffix('.csv'))
    return m['tasks']


if __name__=='__main__':
    ArgumentParser().parse_args()
    for t,r in menus().items():print(utc(),t,len(r['form']),{k:len(v)for k,v in r['options'].items()})
