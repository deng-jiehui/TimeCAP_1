"""Second-round failure-driven search. The primary phrase is frozen before the challenge.

Use only earlier public records without the proposed evidence for the challenge memory.
A reply can use any unspent term or decline. The held-forward period plays no role here.
"""
from value_swap import (OUT,ROOT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,monotonic,utc,
       data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,stats,
       state,previous,history,controls,posterior,limit,clean,signature,informative,legacy,moved,reach,BOUND,
       absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,STATION,ARTICLE,VIEW,MIN,
       periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,re,EXPLORE,ALL,FORMS,
       TYPES,DEPLOY,CLIP,RIDGE,EPS,posterior_,fast,prior_value,quality,tickets,columns,base,marker as costed,
       load,mixed,pre,response_,additional,CALENDAR)
import value_swap
from value_atlas import (HOUSE,BOOK,POWER,LANG,DEPTH,HARMONIC,ISSUE,PRESS,bank,STAMP,softmax,rankdata,ndtri,
               sha256,expit,logit,brier,metrics)
import value_atlas
from value_assimilate import normal,residual as orthogonal
import value_assimilate

from value_witnesses import (OPTIONS,FIRST,REG,SMALL,GAP,SHARE,estimate,pairwise,class_covariance,mark as quotes,
        shared,witnesses,entries,trends)
import value_witnesses
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from itertools import permutations,combinations

from value_facets import (ROOM,NOTE,POINT,AERO,TAPE,PAPER,DATES,POINTS,NAMES,SPAN,HALF,LENS,EXTRA,TRACE,SAMPLE,
        LIMITED,MONEY,AGE,collection)
import value_facets
from value_antecedent import prepare
from value_assembly import fit as joint

from value_sense import (AREA,QUERIES,RECIPE,TRIALS,SLOTS,EXAMPLES,MIN_EVENTS,MAX_TERMS,FIRST,
          choices,statistics_,norm,identifier,selected,parse)
from value_antecedent import project as regress
import value_sense

from value_qualifier import (PANEL,INDEX,TYPED,AUTOMATIC,COMPETITORS,SPLIT,FACETS,CODES,BASE,
     SCALE,GOAL,listed,receipts,assignment,regress)
import value_qualifier

from value_subtype import (LEDGER,CELLS,SMOOTH,RISK,TOLERANCE,SCENES,METHODS,METHOD,BASIS,CHOSEN,
       adjust,measure,allowed,multiplier,couple,payout,plan,extract,mark as priced,load_,opportunity,issued)
import value_subtype

from value_counsel import (STYLE,CONDITIONS,SCOPE,QUEST,ALLOW,ROOMLOG,history_,merit,
             rewards,fee,keep,charges,permitted,scores,schedule,apply)
import value_counsel

from value_sense import tasks,term
from value_qualifier import available,ordered as prioritize,peak,response
from value_antecedent import residual as expected

SECOND=ROOM/'challenges'
WRITTEN=SECOND/'new.json'
MATCHED=SECOND/'matched.json'
METHODS_=('structural','conditional','misled')
ONE='taught'
LIMITED_=24
COUNTER='confound'
YES='support'
K=5


def positive(t,kind,c,author=ONE):
    return tuple(selected()[t].get(identifier(kind,c,YES),{}).get(author,()))


@lru_cache(128)
def feedback(t,kind,c):
    # Aggregate over equal respondents at the same clock before counting a success a second time.
    h,_=history(t,FIRST);n=len(h['ix']);p=h['p'][:,c]
    cats=collection(t);reserved=positive(t,kind,c);positions=choices(t)[kind]
    candidates=sorted(set(w for j in positions for w in cats[j]['vocab'])-set(reserved))
    if not candidates:return []
    flags=np.zeros((n,len(candidates)),bool)
    counts=np.zeros_like(flags)
    for j in positions:
        r=cats[j];x=r['current_peak'][h['ix']]
        already=available(r,reserved)
        high=peak(x,already)
        previous=high==0.
        for i,w in enumerate(r['vocab']):
            if w in reserved:continue
            col=candidates.index(w)
            live=previous&np.isfinite(x[:,i])
            counts[:,col]|=live
            flags[:,col]|=live&(x[:,i]>0.)
    truth=(h['y']==c).astype(float)
    err=truth-p
    hits=flags.sum(0)
    total=flags.T@truth
    indicated=flags.T@p
    power=(flags.T@err)/np.sqrt(1.+flags.T@(p*(1.-p)))
    ranking=np.argsort(-abs(power),kind='stable')[:LIMITED_]
    return [(candidates[i],int(hits[i]),int(total[i]),float(indicated[i]),float(power[i]))for i in sorted(ranking)
            if counts[:,i].any()]


def lesson(t,kind,c,v):
    primary=list(positive(t,kind,c))
    old=selected()[t][identifier(kind,c,COUNTER)][ONE]
    error=len(set(old)&set(primary))
    rows=feedback(t,kind,c);data_=rows if v!='misled'else rows[len(rows)//2:]+rows[:len(rows)//2]
    examples=[]
    for (name,*_),(_,n,y,p,z)in zip(rows,data_,strict=True):
        hint=name
        if v!='structural':hint+=f' (n={n}, actual {y}, expected {p:.1f}, surprise {z:+.2f})'
        examples.append(hint)
    lbl=SPEC[t]['classes'][c]
    instructions=['A previous search policy needs repair. '+SPEC[t]['question'],CONTRACT[frequency(t)],
         'The forecast claim to challenge is "'+lbl+'". Topic: '+kind+'.',
         'On the first pass, we searched for: '+('; '.join(primary)or 'no terms')+'.',
         f'Last challenge repeated {error} first-pass terms. Repeated terms cannot distinguish errors.',
         'Now imagine those first-pass terms were NOT found in a returned record. '
         'Find evidence in that record that makes the claim LESS likely than the forecast predicts.']
    if v!='structural':
        instructions+=['The history below is limited to these residual cases. Actual is the number of times '
               'the claim was true. Prefer negative surprise with support and a clear reason that can generalize. '
               'Ignore boilerplate.']
    instructions+=['Searchable remaining expressions:\n'+'\n'.join(examples),
         'Return the most specific search terms indicating a likely false alarm. List ONE to FIVE exact terms from '
         'the remaining expressions separated by semicolons. Codes in parentheses are also allowed. '
         'No scores or explanations. If nothing qualifies, answer STOP.']
    return '\n'.join(instructions)


def active(t):
    return [(kind,c)for kind,c,role in tasks(t)if role==COUNTER and feedback(t,kind,c)]


@lru_cache(1)
def jobs():
    return {t:{identifier(kind,c,COUNTER):{v:lesson(t,kind,c,v)for v in METHODS_}
             for kind,c in active(t)}for t in TASKS}


def metadata():
    return dict(code=sha(Path(__file__)),initial=sha(RECIPE),vocabulary=sha(NOTE),cutoff=FIRST,
       seed=SEED,seeds=list(SEEDS),temperature=0.,top_p=1.,max_tokens=LIMIT,model=REVISION,
       system=digest(SYSTEM),methods=list(METHODS_),size=LIMITED_,first=ONE,maximum=K,
       resolver=sha(Path(value_sense.__file__)))


@lru_cache(1)
def second():return verify(WRITTEN,jobs(),metadata())


def check():
    f=MATCHED
    if f.exists():new_words();return
    logs=[];mapping={}
    for t in TASKS:
        mapping[t]={}
        for kind,c in active(t):
            key_=identifier(kind,c,COUNTER)
            variants={}
            for v,q in second()[t][key_].items():
                eligible_=[w[0]for w in feedback(t,kind,c)]
                status,labels,missing=parse(q,eligible_)
                if len(labels)>K:status='overrun';labels=[]
                assert not set(positive(t,kind,c))&set(labels)
                variants[v]=labels
                logs.append(dict(task=t,claim=c,kind=kind,variant=v,status=status,raw=clean(q),
                     first=';'.join(positive(t,kind,c)),confirmed=';'.join(labels),unknown=';'.join(missing)))
            mapping[t][key_]=variants
    publish(f,dict(method=sha(WRITTEN),mapping=mapping,table=table(f.with_suffix('.csv'),logs),utc=utc()))
    print(utc(),Counter(z['status']for z in logs))


@lru_cache(1)
def new_words():
    d=read(MATCHED);assert d['method']==sha(WRITTEN)and d['table']==sha(MATCHED.with_suffix('.csv'))
    return d['mapping']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=('plan','write','verify'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.mode=='plan':
        work=request(jobs())[0];print(utc(),len(work),max(len(text)for text,_ in work.values()))
    elif a.mode=='write':
        # Physical RTX 3090 0/1 appear as CUDA 2/3. The shared writer verifies UUID before loading.
        write(WRITTEN,metadata(),jobs(),a.physical);check()
    else:check()
