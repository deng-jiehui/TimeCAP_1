"""Revise the event pair, then write a new search. Withhold or permute the feedback for each step."""
from value_witnessread import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,price,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,
    ROOT,VAULT,BEFORE,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,EVENT_MIN,CLOSE_BY,DECLARED,aligned,note,model)
import value_witnessmodel,value_casebooks,value_casehistory,value_pairedask
from value_caseindex import query,statements,order
from value_casequestions import TOKEN
from itertools import combinations,permutations
import value_caseindex,value_casequestions,value_countertopic,value_incrementask
from value_witnessask import (DRAFT,IDEAS,WORDS,FIRST_MAP,MAX_SOURCES,SUBJECT,SOURCE,MATCH,TASK,SEARCH,
     ACTUAL,pair,context,terms,corpus,encode,index,first)
from value_actionloss import infer
from value_casereturn import trial_readings
from value_replyorder import evaluate_actions,price as ask_price
from value_purchases import weights,value
import value_witnessask,value_actionloss,value_casereturn,value_replyorder,value_purchases
from value_witnessread import (SINGLE,RIVAL,SOLO,CLOCKS,CONTROLS,KEYS,TRAIL,PROFILES,program,canonical,
    read_order,collect,auxiliary,records)
import value_witnessread
from value_caserevise import (NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,SUBJECT as BOTH)
import value_caserevise

REVISED=ROOT/'revised'
FEEDBACK=REVISED/'subjects.json'
RECORDS=REVISED/'requests.json'
ROUTED=REVISED/'routed.json'
HEAD='witness_first_revisions'
FULL='witness_second_revisions'
HELP=('These are earlier training results, measured on dates after fitting. In each bracket: '
    'forecasting skill on the two external events vs historical frequency in thousandths, '
    'total target probability loss saved vs no change, net correct decisions gained. Higher is better. '
    'The last two may matter more. Small gains or rare events can be unreliable. Missing scores are withheld '
    'or unavailable. The archive maps phrases to recorded proxies, not necessarily exact answers. '
    'Keep a useful idea, revise a weak or mismatched one, or stop. Do not assume a proxy means the opposite '
    'of what it says. Use two distinct observable descriptions for clarity.')


def ordered(seq,arm):
    assert arm in LEVELS
    n=len(seq)
    if arm==MOVED:return [seq[(i+n//2)%n]for i in range(n)]
    return seq


def summary(d,arm):
    if arm==HIDDEN or d['eligible']==0 or d['aux_count']==0:return '[withheld]'
    return f"[{d['aux_rate']*1000:+.2f} {d['brier']:+.3f} {d['net']:+.1f}]"


def previous(item):
    before='Previous request: '+((item['x']+' | '+item['y'])if item['x']else item['topic_status'])
    before+=' / '+(item['w']or item['word_status'])+'.'
    m=item['found'].get(ACTUAL,item['found'].get(MATCH))
    if m is not None:
        before+=' What the archive understood: '+m['one']+' | '+m['other']+'.'
        if m['collapsed']:before+=' These were indistinguishable.'
        if ACTUAL in item['found']:before+=' Returned names: '+', '.join(m['issuers'])+'.'
    return before


def history_(item,step,level,pair_=None):
    t=item['t'];d=catalog(calendar(t));names=d['consequences'];r=records()[t]
    lines=[HELP,previous(item)]
    if step==TOPIC:
        lines.append('Previously recorded events. Refer to the words, not indices, in the search.')
        lines.extend(str(i)+' '+name for i,name in enumerate(names))
        lines.append('Scores for differences between two event probabilities averaged over reporting sources.')
        keys=list(combinations(range(len(names)),2))
        for (i,j),(x,y)in zip(keys,ordered(keys,level)):
            lines.append(f'{i} vs {j} '+summary(r[-1,x,y],level))
    else:
        assert pair_ is not None and not pair_['collapsed']
        lines.append('The new pair maps to '+pair_['one']+' | '+pair_['other']+'.')
        lines.append('Scores for this specific pair, using each source on its own.')
        i,j=sorted((pair_['i'],pair_['j']))
        who=scope(t).tolist()
        for e,b in zip(who,ordered(who,level)):
            lines.append(d['entities'][e]+' '+summary(r[b,i,j],level))
    return '\n'.join(lines)


def jobs(step):
    prompts={t:{}for t in TASKS}
    if step==TEXT:prior_={(r['t'],r['slot'],r['arm']):r for r in after()}
    for item in first():
        t=item['t'];slot=item['slot'];group={}
        if step==TOPIC:
            for k in LEVELS:group[k]=context(t,item,step,feedback=history_(item,step,k))
        else:
            for k,(q,w)in FACTOR.items():
                r=prior_[t,slot,q];ref=r['found'].get(MATCH)
                if ref is None or ref['collapsed']:continue
                group[k]=context(t,item,step,r['x'],r['y'],history_(item,step,w,ref))
        prompts[t][str(slot)]=group
    return prompts


def settings_(step):
    return dict(code=sha(Path(__file__)),step=step,seed=SEED,seeds=list(SEEDS),history=sha(PROFILES),
        header=sha(FIRST_MAP),check=sha(FEEDBACK)if step==TEXT else '',system=digest(SYSTEM),
        model=REVISION,temperature=0.,top_p=1.,limit=LIMIT,factor={k:list(v)for k,v in FACTOR.items()},
        base=value_witnessread.settings(),revision=sha(Path(value_caserevise.__file__)))


@lru_cache(4)
def generated(step,physical=None):
    cfg=settings_(step)
    q=prepare(REVISED,step,cfg,lambda:jobs(step))
    f=jobs_path(REVISED,step)
    print(utc(),step,read(f)['size'],read(f)['distinct'],read(f)['longest'],flush=True)
    return write(done_path(REVISED,step),f,q,cfg,physical)


def revised():
    head=generated(TOPIC)
    a=[]
    for t in TASKS:
        for i,r in plan(t).items():
            for k in LEVELS:
                flag,x,y=pair(head[t][i][k])
                a.append(dict(t=t,slot=int(i),arm=k,**r,x=x,y=y,w='',topic_status=flag))
    return a


@lru_cache(1)
def after():return index(HEAD,revised(),FEEDBACK)


def proposals_():
    states={(r['t'],r['slot'],r['arm']):r for r in after()}
    d=generated(TEXT)
    for t in TASKS:
        for i,r in plan(t).items():
            for k,(q,w)in FACTOR.items():
                v=states[t,int(i),q]
                if v['topic_status']!='ok':flag,phrase='na',''
                elif v['found'][MATCH]['collapsed']:flag,phrase='collapsed',''
                else:flag,phrase=clean(d[t][i][k])
                yield dict(t=t,slot=int(i),**r,arm=k,x=v['x'],y=v['y'],w=phrase,
                    topic_status=v['topic_status'],word_status=flag)


@lru_cache(1)
def saved():
    tic=monotonic();cfg=settings_(TEXT)|dict(data=sha(done_path(REVISED,TEXT)))
    if not RECORDS.exists():
        u=list(proposals_())
        counts={k:dict(Counter(r['word_status']for r in u if r['arm']==k))for k in FACTOR}
        publish(RECORDS,dict(config=cfg,items=u,key=digest(u),table=table(RECORDS.with_suffix('.csv'),u),
              status=counts,seconds=monotonic()-tic,utc=utc()))
    v=read(RECORDS)
    assert v['config']==cfg and v['key']==digest(v['items'])
    return v['items']


@lru_cache(1)
def updated():return index(FULL,saved(),ROUTED)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('step',choices=(TOPIC,TEXT,'topic_vectors','inspect','vectors','list','search'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.step in (TOPIC,TEXT,'topic_vectors','vectors'):
        # All generation and embeddings check physical 0/1 is the visible RTX 3090 mapped to 2/3.
        assert a.physical is not None
        if a.step in (TOPIC,TEXT):generated(a.step,a.physical)
        elif a.step=='vectors':encode(FULL,saved(),a.physical)
        else:encode(HEAD,revised(),a.physical)
    elif a.step=='inspect':
        print(utc(),Counter((r['arm'],r['topic_status'],r['found'].get(MATCH,{}).get('collapsed'))for r in after()))
    elif a.step=='list':print(utc(),len(saved()),read(RECORDS)['status'])
    else:print(utc(),len(updated()),read(ROUTED)['unique'])
