"""Checks of exception-aware searches against the same paid dates and receipts."""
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

TRIAL='stipulate'
PATH=ROOMLOG/TRIAL
LABEL='agent'


def design():
    yield LABEL,{}
    for v in FACETS:
        if v==TYPED:continue
        yield v,dict(v=v)
        yield 'equal_'+v,dict(v=v,same='dates')
        yield 'same_'+v,dict(v=v,same='exact')
    for v in (TYPED,AUTOMATIC):
        for mode in SPLIT:
            if mode==BASE:continue
            yield v+'_'+mode,dict(v=v,mode=mode)
            yield 'same_'+v+'_'+mode,dict(v=v,mode=mode,same='exact')
    for policy in CONDITIONS:
        if policy!=STYLE:yield 'pre_'+policy,dict(policy=policy)
    for post in ALLOW:
        if post!=QUEST:yield 'post_'+post,dict(post=post)
    for rule in METHODS:
        if rule!=METHOD:yield rule,dict(rule=rule)
    for when in ('past','hidden'):yield when,dict(when=when)
    for mode in ('affirm','combined','strict','inverted','trigger'):
        yield 'edit_'+mode,dict(ablate=mode)
    yield 'force_search',dict(pre='always',policy='all')
    yield 'force_read',dict(pre='always',policy='all',post='free')
    yield 'auto_force',dict(pre='always',policy='all',post='free',v=AUTOMATIC)
    yield 'always_available',dict(pre='always')
    yield 'without_auto',dict(source='routine')
    yield 'without_calendar',dict(source='complete')


def suite(t,s):
    out={v:absent(base(t,s,v))for v in ('routine','complete','calendar')}
    for v,d in design():
        assert v not in out
        match=d.pop('same',None)
        if match:d['same'if match=='exact'else'budget']=out[LABEL]
        out[v]=apply(t,s,**d)
        if match:
            a,b=[out[name]['request'][0]for name in (v,LABEL)]
            mask=a>=0
            assert np.array_equal(mask,b>=0)and np.array_equal(charges(t)[a],charges(t)[b])
            if match=='exact':assert np.array_equal(a,b)
    for k in ('pred','p'):
        for arm in ('hidden','post_none'):np.testing.assert_array_equal(out[arm][k],out['calendar'][k])
    return out


def cfg(s):
    return dict(alg=sha(Path(__file__)),policies=[[a,b]for a,b in design()],stage=s,seed=SEED,seeds=list(SEEDS),
       estimates=[sha(priced(q))for q in (*periods(s),s)],rules=sha(Path(value_counsel.__file__)),
       incumbent=sha(snapshot(CALENDAR,s)),policy=STYLE,source=BASIS,post=QUEST,method=METHOD)


def record(s):
    tic=monotonic();f=PATH/s/'history.json';token=sha(snapshot(TRIAL,s))
    if f.exists():
        r=read(f);assert r['source']==token and r['table']==sha(f.with_suffix('.csv'))
        return
    logs=[];overview=[]
    for t in TASKS:
        if t not in informative():continue
        raw=collection(t);offers=listed(t)[0];d=load_(t,s);z=base(t,s)
        frozen=result(TRIAL,t,s)
        for arm,config in design():
            v=config.get('v',TYPED);mode=config.get('mode',BASE);rule=config.get('rule',METHOD)
            memory=rewards(t,s,v,mode,rule)
            sample=pick(frozen,arm)
            labels=sample['request'][0];seen=sample['observed'][0]
            time=config.get('when','now');layer=config.get('ablate',mode)
            code=issued(t,s,v,layer,time)
            ix=d['old'if time=='past'else'ix']
            active=np.any(sample['step']>0.,axis=0)
            if arm in (LABEL,AUTOMATIC,'local','plain','wrong'):
                for j,a in enumerate(offers):
                    overview.append(dict(arm=arm,task=t,j=j,issuer=a['issuer'],claim=a['claim'],
                         selected=int((labels==j).sum()),gain=memory['g'][j],f=memory['f'][j],
                         ahead=memory['ahead'][j],past=memory['previous'][j],paid=memory['n'][j],
                         learned=fee(memory,STYLE)[j]))
            for i in np.flatnonzero(labels>=0):
                j=labels[i];claim=offers[j];row=raw[claim['j']]
                stamp=row['at'][ix[i]];ref=row['refs'][ix[i]];status=code[i,j]
                assert seen[i]==(status>=0)
                if seen[i]:assert 0<stamp<z['times'][i]and ref
                trace=claim['records'][FACETS.index(v)]
                logs.append(dict(arm=arm,task=t,i=i,id=z['ids'][i],j=j,writer=v,issued=stamp,clock=z['times'][i],
                     lookup=claim['issuer'],kind=claim['kind'],expense=claim['cost'],claim=claim['claim'],mode=mode,
                     receipt=ref,response=CODES[status]if status>=0 else 'missing',changed=int(active[i]),
                     for_terms=';'.join(trace['support']),against_terms=';'.join(trace['exceptions'])))
    details=table(f.with_name('learning.csv'),overview)
    rows=table(f.with_suffix('.csv'),logs)if logs else None
    publish(f,dict(source=token,learning=details,table=rows,seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);s=p.parse_args().stage
    freeze(TRIAL,s,cfg(s),suite,False);record(s)
    if s=='cal':review_calibration(TRIAL)
