"""Ground the search ideas and generate alternatives before opening the trial outcomes.

A statistical comparator is allowed to prefer corroboration, diversify across sources,
or select individual stable fields. All competitors see the same table, clocks and opportunity.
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

from value_caucus import (OFFICE,PLAN,PREFIX,NUM,DRAWS,REPORTS,TEMPER,support,statistics,
        sort_value,one_per,term,chances,key,pairs,raw,requests)
from value_voices import (RESOLVED,answers,OTHER,GROUPS,MIXED,DENSE,FILTER)
import value_caucus,value_voices

CONFIG=OFFICE/'proposals.json'
WRITER='lesson'
TRAIN='fresh'
DIRECT=('fresh','repeat','last','first','all','cost')
FITTED=(*DIRECT,'diverse')
AUTO=(*FITTED,*OTHER)
WRITTEN=('open','catalogue','shuffled','lesson')
BUDGET=3
MAXPATH=6
STRICT='grounded'
STYLES=(STRICT,'exact',MIXED,DENSE)
SPECIAL=('issued','topic','identical','one','verified','repeatable','alternate','readable')
PATHS=(*AUTO,*WRITTEN,*STYLES[1:],*SPECIAL)
BETA=1.e-8


def stricter(text,title,idx,catalogue):
    a=clean(text).lower();b=clean(title).lower()
    if a==b:return True
    # A truncated query can be used only if there is one unambiguous completion.
    if b.startswith(a+' '):
        options=[j for j,r in enumerate(catalogue)if term(r).lower().startswith(a+' ')]
        return options==[idx]
    return False


def normalized(t,a,b,v,style=STRICT):
    row=answers()[t][key(a,b)][v]
    out=[];book=entries(t)
    if style=='exact':style_=MIXED
    elif style==STRICT:style_=MIXED
    else:style_=style
    for item in row[style_]:
        j=item['index']
        if style==STRICT and not stricter(item['query'],item['resolved'],j,book):continue
        if style=='exact'and item['query'].lower()!=item['resolved'].lower():continue
        out.append(int(j))
    return tuple(out)


def diversify(x,rows,merit,quota):
    # Greedy residual energy on the training memory, excluding repeated issuers.
    if not quota:return ()
    u=x/np.sqrt(np.sum(x*x,axis=0)+BETA)
    reserve=np.ones(len(rows))
    result=[]
    for _ in range(quota):
        score=merit*reserve;j=int(score.argmax())
        if score[j]<=BETA:break
        result.append(j)
        factor=np.clip(1.-np.square(u[:,j]@u),0.,1.)
        reserve=np.minimum(reserve,factor)
        reserve[[i for i,r in enumerate(rows)if r['issuer']==rows[j]['issuer']]]=0.
    return tuple(result)


def route(allowed,rows,merit,kind):
    seq=[]
    for j in allowed:
        pool=[i for i,r in enumerate(rows)if r[kind]==rows[j][kind]]
        t=pool[np.argmax(merit[pool])]
        seq.append(t if merit[t]>BETA else j)
    return tuple(seq)


def timetable(t,a,b):
    scores=support(t,a,b);rows=entries(t)
    merit=sort_value(scores,TRAIN)
    d=witnesses(t,PREFIX)
    choices={}
    for v in DIRECT:
        ranking=sort_value(scores,v)
        choices[v]=tuple([j for j in one_per(rows,ranking)if ranking[j]>BETA][:BUDGET])
    choices['diverse']=diversify(d['fit'],rows,merit,BUDGET)
    for v in OTHER:choices[v]=normalized(t,a,b,v,MIXED)
    for v in WRITTEN:choices[v]=normalized(t,a,b,v,MIXED if v=='open'else STRICT)
    for v in STYLES[1:]:choices[v]=normalized(t,a,b,WRITER,v)
    ids=choices[WRITER]
    choices['issued']=route(ids,rows,merit,'j')
    choices['topic']=route(ids,rows,merit,'issuer')
    choices['identical']=route(ids,rows,abs(scores['common']),'j')
    choices['one']=ids[:1]
    choices['verified']=tuple(j for j in ids if merit[j]>BETA)
    choices['repeatable']=tuple(j for j in ids if abs(scores['common'][j])>BETA)
    choices['alternate']=tuple(j for j in choices['diverse']if j not in ids)
    choices['readable']=tuple(j for j in ids if rows[j]['topic']!=PRESS)
    assert tuple(choices)==PATHS
    for selection in choices.values():
        assert len(selection)==len({rows[j]['issuer']for j in selection})<=BUDGET
    return choices


def parameters():
    return dict(code=sha(Path(__file__)),model=sha(PLAN),version=sha(RESOLVED),earlier=sha(quotes(PREFIX)),
             prior=sha(BOOK),seed=SEED,seeds=list(SEEDS),cost=BUDGET,methods=list(PATHS),core=WRITER,
             issuer=sha(Path(value_voices.__file__)),proposal=sha(Path(value_caucus.__file__)))


def build():
    tic=monotonic();f=CONFIG
    if f.exists():schedule();return
    assert not (OUT/'frozen.json').exists()
    tasks={};rows=[]
    for t in TASKS:
        r=entries(t);tasks[t]={}
        for a,b in pairs(t):
            task=key(a,b)
            proposals=timetable(t,a,b)
            tasks[t][task]=proposals
            for v,ids in proposals.items():
                rows.append(dict(task=t,contrast=task,mode=v,n=len(ids),cost=sum(r[i]['cost']for i in ids),
                   plan='; '.join(term(r[i])for i in ids)))
    publish(f,dict(spec=parameters(),tasks=tasks,table=table(f.with_suffix('.csv'),rows),utc=utc(),
          seconds=monotonic()-tic))
    print(len(rows),[(m,sum(r['n']for r in rows if r['mode']==m))for m in (*FITTED,*WRITTEN)])


@lru_cache(1)
def schedule():
    m=read(CONFIG)
    assert m['spec']==parameters()and m['table']==sha(CONFIG.with_suffix('.csv'))
    return {t:{c:{k:tuple(v)for k,v in d.items()}for c,d in plans.items()}for t,plans in m['tasks'].items()}


def proposals(t,a,b,v):return schedule()[t][key(a,b)][v]


if __name__=='__main__':ArgumentParser().parse_args();build()
