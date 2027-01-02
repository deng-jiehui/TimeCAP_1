"""Reopen genuine unresolved requests at a shared expanded catalog. No extra search for successful orders."""
from value_inquiry import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,key,paths,marker,access,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,steps,LOW,BANK,VALUES,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,path,locate,partition,timeline,content,
    numbers,design,learn,predict,configuration,memory)
from value_inquiry import (TOPIC,TEXT,LEVELS,SCHEME,STATS,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    SHUFFLED,FLIPPED,EXTRA,PAID,HIDDEN,MOVED,prepare,write,jobs_path,done_path,vi,query,
    signature,storage,META,REVISION,LIMIT,clean,base)
from value_inquiry import (WAVE,APPEND,WAVES,DRAFT,REQUESTS,MOTIVES,folder,subjects,roster,handles,
    setup,token,config,measure,entity,fetch,rank,institution,quantitative,seal,re)
import value_inquiry,value_listorder
from value_queryscope import (amounts,bids,PREMIUM,PRIMARY,PRIOR,ALWAYS,REDACT,mark,freeze,
       result,pick,review_calibration,evaluate)
from value_replyorder import evaluate_actions
from value_countertest import probe,seen,TOP
from value_trials import absent,strict
import value_boundaryorders,value_replyorder,value_crossoptions,value_incrementbook
import value_countertest,value_trials,value_localized,value_peerfeeds,value_purchases

from value_localpay import fit_path,USABLE,library,quotes
from value_revising import (ORDERS,NOTHING,METER,TARGET,CYCLES,STATS,OUTSIDE,ALL,COST,
        key_,name,first,records,topics,ranked,PREVIOUS,finish)
import value_localpay,value_revising,value_feedbackplan

from value_unanchored import (product,headings,targets,CARRY,HIDE,IDENTITIES,recover,normalize,OUTSIDE)
from value_supplements import (DEST,BENCHMARK,CLINIC,REGISTER,PROVIDERS,extra,added,registered)
from value_localmenu import consensus,forecast
import value_supplements,value_unanchored

ASK='newtitles'
MATCHES=DEST/'resolved.json'
FOLDER=DEST/'paper'
VIEWS=(HIDE,CARRY)
COPY='reply'
SILENT='unavailable'
HOLD='stop'
FAILED='invalid'
ORDERING='alternate'
RULE=('A search issued earlier did not find the requested report. Below are the names of newly '
   'indexed fields. The numbers are unavailable until you order. Return ONE title verbatim from '
   'the list, without a number, if it would directly answer the original query. The period, '
   'entity, unit and underlying observation must be the same. A closely related index, different '
   'market, or a different publisher is not an answer if the exact one was specified. Never '
   'substitute a different numerator, denominator, subject or aggregation period. '
   'If no title is a direct answer, return STOP. No commentary.')


@lru_cache(7)
def titles(t):
    return [r['subject']+' '+r['name']+' | '+r['quantity']for r in added(t)]


def failure(h,r):
    if h['status']==OUTSIDE and h['literal']<0:return METER,h['terms']
    if r['status']==OUTSIDE and r['literal']<0:return TARGET,r['terms']
    return '', ''


@lru_cache(1)
def queries():
    w=WAVE;a=targets(w);u=headings(w)
    rows=[]
    for (t,i),slot in first(w).items():
        if not extra(t):continue
        for k,(x,y)in SCHEME.items():
            for mode in VIEWS:
                for side in ORDERS:
                    r=a[t,i,side,k,mode];h=u[t,i,side,x,mode]
                    step,text=failure(h,r)
                    if not step:continue
                    rows.append(dict(t=t,i=i,a=slot['a'],b=slot['b'],side=side,identity=mode,
                              arm=k,stage=step,terms=text,parent=h['terms']if step==TARGET else '',
                              rid=len(rows)))
    return rows


def prompt(t,r,side):
    choices=titles(t)
    if side==ORDERS[1]:choices=choices[::-1]
    memo=['Original topic: '+r['parent']]if r['parent']else []
    return '\n'.join([SPEC[t]['question'],*memo,'The unresolved request: '+r['terms'],RULE,
                       'Available titles:',*choices])


def jobs():
    a={t:{}for t in TASKS}
    for r in queries():
        t=r['t']
        if titles(t):a[t][str(r['rid'])]={s:prompt(t,r,s)for s in ORDERS}
    return a


def config():
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),revision=REVISION,
           temperature=0.,top_p=1.,system=digest(base.SYSTEM),tokens=LIMIT,
           question=sha(product(WAVE,METER)),terms=sha(product(WAVE,TARGET)),
           original=[sha(name(WAVE,k))for k in CYCLES],
           deliveries=sha(REGISTER),library=[sha(Path(m.__file__))for m in
               (value_supplements,value_unanchored,value_revising,value_inquiry)])


def run(physical=None,only=False):
    f=jobs_path(FOLDER,ASK);cfg=config()
    a=prepare(FOLDER,ASK,cfg,jobs)
    x=read(f);print(utc(),x['size'],x['distinct'],x['longest'],flush=True)
    if not only:return write(done_path(FOLDER,ASK),f,a,cfg,physical)


def parse(raw,choices):
    v=' '.join(raw.strip(' "\x60.\n').casefold().split())
    if v=='stop':return HOLD,NOTHING
    keys=[i for i,c in enumerate(choices)if v==' '.join(c.casefold().split())]
    if len(keys)!=1:return FAILED,NOTHING
    return COPY,keys[0]


@lru_cache(1)
def resolve():
    f=MATCHES
    cfg=config()|dict(answer=sha(done_path(FOLDER,ASK)),prompts=sha(jobs_path(FOLDER,ASK)))
    if not f.exists():
        responses=run();rows=[]
        for r in queries():
            t=r['t'];opts=titles(t)
            replies=responses[t].get(str(r['rid']),{})
            pair=[replies.get(s,'')for s in ORDERS]
            outcomes=[parse(v,opts)if opts else (SILENT,NOTHING)for v in pair]
            j=consensus([k for _,k in outcomes])
            rows.append(r|dict(first=pair[0],other=pair[1],left=outcomes[0][0],right=outcomes[1][0],
                  result=j,title=opts[j]if j>=0 else ''))
        publish(f,dict(cfg=cfg,rows=rows,table=table(f.with_suffix('.csv'),rows),
                      key=digest(rows),utc=utc()))
    a=read(f)
    assert a['cfg']==cfg and a['key']==digest(a['rows'])and a['table']==sha(f.with_suffix('.csv'))
    return a['rows']


def pairs(t):
    # Require invariance in the original question and in the order of the supplemental index.
    groups=defaultdict(dict)
    for v in resolve():
        if v['t']==t:
            groups[v['i'],v['identity'],v['arm'],v['a'],v['b']][v['side']]=v['result']
    matches=[]
    for (i,identity,arm,a,b),d in groups.items():
        j=consensus([d.get(o,NOTHING)for o in ORDERS])
        if j>=0:matches.append(dict(slot=i,identity=identity,arm=arm,a=a,b=b,j=j))
    return matches


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('prepare','compute','finish'))
    p.add_argument('--physical',choices=(0,1),type=int)
    v=p.parse_args()
    if v.step=='finish':
        a=resolve()
        for t in TASKS:
            if extra(t):
                x=[r for r in a if r['t']==t]
                print(t,len(x),sum(r['result']>=0 for r in x),len(pairs(t)),
                     Counter(r['left']for r in x),Counter(r['right']for r in x))
    else:
        if v.step=='compute':assert v.physical in (0,1)
        run(v.physical,v.step=='prepare')
