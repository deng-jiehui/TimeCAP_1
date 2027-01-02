"""Two chronological scorecards for revising what to request. Later retention feedback is not visible."""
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

ORDERS=('left','right')
METER='instrument'
TARGET='subject'
CYCLES=(METER,TARGET)
PREVIOUS='unchanged'
TRAINED='feedback'
NOTHING=-1
OUTSIDE='outside'
REWARD='reward'
SCALE=1000.
METRIC=('Make one independent decision about WHAT to investigate. Consider the actual return of '
        'your previous query. A large sector move is not fund inflow. Different denominators '
        'cannot be substituted. Prefer a measurement with benefits in both past periods over '
        'relying on its name, initial position or one lucky result. No new values are visible. '
        'Respond only with an English archive search query (2-18 words) identifying one exact '
        'quantity including its timing or aggregation. Write KEEP for the old receipt, STOP if '
        'no useful option, or NEW followed by a different outside query.')
SUBJECT=('The tool returns exactly the stated measurement. Decide whether this could actually '
        'answer the question, then write search terms identifying ONE specific record within '
        'that measurement. Prefer a relevant subject with repeatable value beyond the mean. '
        'Record order is random. If just one source, no contrast is needed. If the requested '
        'observation is unsupported, decline it. English terms only, 1-18 words with an exact '
        'name or ticker. KEEP repeats the old subject. STOP declines. NEW plus a free search '
        'query suggests a new source for later checks.')


def feedback(z,v,a,b,mode):
    # The pair is chosen from the current forecast before a search. Emphasize similar historical
    # forecasts using only their old probabilities, not their revealed outcomes.
    out=[]
    for stage in (FIRST,SECOND):
        pos=np.flatnonzero(v['step']==stage)
        assert len(pos)>0
        p=z['p'][:,v['index'][pos]].mean(0)
        w=p[:,b]*(1.-p[:,b]+p[:,a])
        w=(w+TOL)/(w.sum()+TOL*len(w))
        g=v[mode+'_brier'][pos];net=v[mode+'_net'][pos]
        if mode==TWO:
            g=g-v[UNIFORM+'_brier'][pos];net=net-v[UNIFORM+'_net'][pos]
        out.append(np.stack([SCALE*(w@g),net.sum(0)],axis=-1))
    return np.stack(out,axis=1)


@lru_cache(80)
def lessons(t,s,a,b):
    z=combine(t);terms,v=memory(t,s)
    dates=np.flatnonzero(v['step']!=THIRD)
    last=np.max(z['end'][v['index'][dates]])
    assert last<np.min(z['times'][v['index'][v['step']==THIRD]])
    assert np.isin(v['step'][dates],[FIRST,SECOND]).all()
    receipts=terms['terms']
    common=feedback(z,v,a,b,UNIFORM)
    excess=feedback(z,v,a,b,TWO)
    fields={};names={}
    for k in terms['quantities']:
        group=[r for r in receipts if r['metric']==k]
        fields[k]=common[[r['id']for r in group]].mean(0)
        names[k]={r['unit']:excess[r['id']]for r in group}
    return fields,names


def options(r,f=NOTHING):
    t,s=r['t'],r['service']
    fields,names=lessons(t,s,r['a'],r['b'])
    m,o=handles(t,s)
    if f==NOTHING:return m,fields
    return {j:o[j]for j in names[f]},names[f]


def display_order(keys,salt,side):
    assert side in ORDERS
    u=sorted(keys,key=lambda j:digest([SEED,*salt,int(j)]))
    return u if side==ORDERS[0]else u[::-1]


def pretty(v):
    return '/'.join(f'{x:+.2f},{y:+.1f}'for x,y in v)


def card(r,kind,side,f=NOTHING):
    assert kind in LEVELS
    text,scores=options(r,f)
    salt=[r['t'],r['service'],r['slot'],f]
    order=display_order(text,salt,side)
    ring=display_order(text,salt+['control'],ORDERS[0])
    redirect=dict(zip(ring,ring[1:]+ring[:1]))
    shown=[]
    for j in order:
        k=redirect[j]if kind==MOVED else j
        suffix=''if kind==HIDDEN else ' ['+pretty(scores[k])+']'
        shown.append(text[j]+suffix)
    return '\n'.join(shown)


def best(scores,stop):
    def criteria(j):
        g,n=scores[j].T
        return (float(g.min()),float(g.mean()),float(n.sum()),-j)
    j=max(scores,key=criteria)
    return NOTHING if stop and criteria(j)[0]<=0. else j


def ranked(r,f=NOTHING,stop=True):
    k=best(options(r,f)[1],stop)
    if k<0 or f<0:return k
    return by_pair(r,f,k)


def by_pair(r,f,unit):
    terms=memory(r['t'],r['service'])[0]['terms']
    return next((v['id']for v in terms if v['metric']==f and v['unit']==unit),NOTHING)


def past(r):
    t,s=r['t'],r['service']
    if r['answer']<0:return 'no initial receipt'
    x=memory(t,s)[0]['terms'][r['answer']]
    return x['quantity']+' at '+handles(t,s)[1][x['unit']]


def lesson(r):
    return [*setup(r),'Your first draft: '+r['response'],'Archive matched: '+past(r),
           'Two earlier periods. Score pairs show forecast error saved (higher better), '
           'then net corrected cases. Separate periods use /. Blank means feedback withheld.']


def describe(r,kind,side):
    return '\n'.join([*lesson(r),'Gain using the report average versus no update.',
                      card(r,kind,side),METRIC])


def complete(r,kind,side,f,q):
    return '\n'.join([*lesson(r),'Revised investigation: '+q,
       'Actual measurement returned: '+handles(r['t'],r['service'])[0][f],
       'ADDITIONAL gain from this subject over the same report average.',
       card(r,kind,side,f),SUBJECT])


def parse(raw,choices=()):
    q=' '.join(raw.strip().strip('"\x60').split()).rstrip('.')
    if q.upper()=='KEEP':return PREVIOUS,''
    if q.upper()=='STOP':return 'stop',''
    if '|'in q:return 'invalid',''
    if q.upper().startswith('NEW '):
        why,extra=clean(q[4:])
        return (OUTSIDE,extra)if why=='ok'else ('invalid','')
    if q.casefold()in {name.casefold()for name in choices}:return 'ok',q
    return clean(q)


def resolve(r,q,vec,f=NOTHING):
    t,s=r['t'],r['service'];m,o=handles(t,s)
    terms=memory(t,s)[0]['terms']
    names={k['subject']for k in terms if k['metric']==f}
    why,a=parse(q,names)
    if why==PREVIOUS:
        if f<0:return why,r['topic'],r['metric']
        j=by_pair(r,f,terms[r['answer']]['unit'])if r['answer']>=0 else NOTHING
        return why,r['terms'],j
    if why!='ok':return why,a,NOTHING
    if f<0:return why,a,quantitative(t,s,a,vec)
    # Allow an exact listed short code even if the original format required two words.
    taken=[k['id']for k in terms if k['metric']==f and (
            k['subject'].casefold()==a.casefold()or o[k['unit']].casefold()==a.casefold())]
    if len(taken)==1:return why,a,taken[0]
    return why,a,institution(t,s,f,a,vec)


@lru_cache(2)
def first(w):
    return {(r['t'],r['slot']):r for r in seal(w)}


def signature_(w):
    return dict(main=config(w),initial=sha(folder(w)/'initial.json'),code=sha(Path(__file__)),
         interventions=list(LEVELS),order=list(ORDERS),schemes={k:list(v)for k,v in SCHEME.items()},
         controls=STATS,scale=SCALE,stage=[FIRST,SECOND])


def catalog(w):
    return {(t,i,side,k):describe(r,k,side)for (t,i),r in first(w).items()
                 for side in ORDERS for k in LEVELS}
