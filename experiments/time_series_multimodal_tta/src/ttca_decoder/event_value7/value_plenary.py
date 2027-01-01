"""Matched acquisition and retention comparisons over joint search plans."""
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

from value_convene import (CONFIG,WRITER,TRAIN,DIRECT,FITTED,AUTO,WRITTEN,BUDGET,MAXPATH,STRICT,
        STYLES,SPECIAL,PATHS,BETA,parameters,schedule,proposals)
import value_convene

from value_assembly import (FOLDER,STYLE,RATES,COST,ROLES,PAY,PRIMARY,MINIMUM,READERS,SIDES,SCALE,settled,
    fit,clip,response,model,project,prediction,offer,choice,possible,describe,observe,evidence,fee,
    select,authorize,delta)
import value_assembly


TRIAL='plenary'
POST='direction'
READER='joint'
GATES=('direction','decision','consensus','open','support','challenge')
NORMAL='now'
AUTOSEL=('fresh','repeat','all','diverse')
GO='agent'
MARKET=FOLDER/TRIAL


def match_cost(rows,incoming,priority):
    """One different issuer per request, exactly the reference multiset of declared costs."""
    opts=[];used=set();current_=priority.copy()
    for cost in sorted((rows[i]['cost']for i in incoming),reverse=True):
        groups=defaultdict(list)
        for i,r in enumerate(rows):
            if r['issuer']not in used:groups[r['issuer']].append(i)
        indices=[j for ids in groups.values()for j in ids if rows[j]['cost']==cost]
        if not indices:
            # Exact matching can require a complete reassignment. Never silently relax it.
            return tuple(incoming)
        sel=indices[np.argmax(current_[indices])]
        opts.append(sel);used.add(rows[sel]['issuer'])
    return tuple(opts)


@lru_cache(4096)
def ordered(t,a,b,v):
    if not v.startswith('costed_'):return proposals(t,a,b,v)
    rank=v[len('costed_'):]
    value_=sort_value(support(t,a,b),rank)
    return match_cost(entries(t),proposals(t,a,b,WRITER),value_)


def price(t,ids):return sorted(entries(t)[i]['cost']for i in ids)


def method(t,s,z,v,a,b,rule,kind,pre):
    ids=ordered(t,a,b,v)
    buy=select(t,s,z,ids,a,b,rule,kind,pre)
    return ids,buy


def experiment(t,s,v=WRITER,rule=STYLE,kind=READER,pre=COST,post=POST,when=NORMAL,
               source=PRIMARY,dates=None,scale=SCALE,inspect=False):
    z=base(t,s,source);n=len(z['ix'])
    winner,rival=current(z)
    idx=np.full(n,-1,int);observed=np.zeros(n,bool);offered=np.zeros(n,bool)
    change=np.zeros_like(z['p'][0]);bills=[]
    for a,b in pairs(t):
        case=(winner==a)&(rival==b)
        ids,will=method(t,s,z,v,a,b,rule,kind,pre)
        if not ids:
            assert dates is None or not np.any(case&dates)
            continue
        eligible=case&will
        active=eligible if dates is None else case&dates
        apply=eligible&active
        if not active.any():continue
        code=a*z['p'].shape[-1]+b
        idx[active]=code;offered[active]=True
        d,ok=delta(t,s,ids,a,b,kind,post,when,scale)
        observed[active]=ok[active].any(1)
        change[apply]=d[apply]
        if inspect:bills.append(dict(code=code,ids=ids,ix=np.flatnonzero(active),seen=ok,
                     accepted=apply,when=when,a=a,b=b))
    if dates is not None:np.testing.assert_array_equal(idx>=0,dates)
    item=delivery(z,idx,offered,observed,change)
    return (item,bills)if inspect else item


def design():
    yield GO,{}
    for v in PATHS:
        if v==WRITER:continue
        yield v,dict(v=v)
    for name in RATES:
        if name!=STYLE:yield 'pre_'+name,dict(rule=name)
    for post in GATES:
        if post!=POST:yield 'post_'+post,dict(post=post)
    for kind in READERS:
        if kind!=READER:yield kind,dict(kind=kind)
    for v in ('past','none'):yield v,dict(when=v)
    for src in ('routine','complete'):yield 'on_'+src,dict(source=src)
    yield 'unconditional',dict(rule='always',post='open',pre='all')
    yield 'paid_all',dict(pre='all')
    yield 'paid_reach',dict(pre='reach')
    yield 'auto_paid_all',dict(pre='all',v='fresh')
    for name in ('fresh','repeat','all'):
        v='costed_'+name
        yield v,dict(v=v)
        yield 'equal_'+name,dict(v=v,match=True)
        yield 'use_'+name,dict(v=v,match=True,pre='all',rule='always',post='open')
    for name in ('issued','topic','identical'):
        yield 'equal_'+name,dict(v=name,match=True)
        yield 'use_'+name,dict(v=name,match=True,pre='all',rule='always',post='open')
    yield 'use_agent',dict(match=True,pre='all',rule='always',post='open')
    yield 'force_search',dict(pre='all',rule='always')
    yield 'auto_force',dict(v='fresh',pre='all',rule='always')
    yield 'auto_use',dict(v='fresh',pre='all',rule='always',post='open')


def generate(t,s,inspect=False):
    dates=None
    for arm,opts in design():
        match=opts.pop('match',False)
        if match:opts['dates']=dates
        item=experiment(t,s,**opts,inspect=inspect)
        if arm==GO:dates=(item[0]if inspect else item)['request'][0]>=0
        yield arm,item


def suite(t,s):
    outputs={v:absent(base(t,s,v))for v in ('routine','complete','calendar')}
    for k,v in generate(t,s):
        assert k not in outputs,k
        outputs[k]=v
    for k in ('p','pred'):np.testing.assert_array_equal(outputs['none'][k],outputs['calendar'][k])
    return outputs


def settings(s):
    return dict(code=sha(Path(__file__)),methods=[(k,d)for k,d in design()],base=sha(snapshot(CALENDAR,s)),
        source=sha(CONFIG),helper=sha(Path(value_assembly.__file__)),stage=s,
        formulas=[sha(quotes(q))for q in (*periods(s),s)],seed=SEED,seeds=list(SEEDS),
        parameters=dict(primary=GO,mode=WRITER,rule=STYLE,reading=READER,post=POST,pre=COST,
                        budget=BUDGET,incumbent=PRIMARY),topics=sha(RESOLVED))


def record(s):
    f=MARKET/s/'bills.json';src=sha(snapshot(TRIAL,s))
    if f.exists():
        d=read(f);assert d['inputs']==src and d['table']==sha(f.with_suffix('.csv'))
        return
    rows=[];totals=defaultdict(Counter);tic=monotonic()
    for t in TASKS:
        r=witnesses(t,s);items,bank_=bank(t)
        costs={}
        frozen=result(TRIAL,t,s)
        for v,(reconstructed,orders)in generate(t,s,True):
            item=pick(frozen,v)
            for k,x in reconstructed.items():np.testing.assert_array_equal(item[k],x)
            dated={}
            for block in orders:
                ids=block['ids'];a=block['a'];b=block['b']
                for i in block['ix']:
                    dated[i]=price(t,ids)
                    for k,j in enumerate(ids):
                        row=entries(t)[j];slot=row['j']
                        record_=r['old'if block['when']=='past'else'ix'][i]
                        time=bank_['at'][record_,slot];key_=bank_['receipt'][record_,slot]
                        ok=bool(block['seen'][i,k])
                        cut=state(t,s)['times'][i]
                        if ok:assert key_ and 0<time<cut
                        rows.append(dict(arm=v,task=t,id=r['ids'][i],i=i,cut=cut,issued=time,field=j,source=slot,
                          issuer=row['issuer'],contrast=key(a,b),rank=k,words=term(row),hash=key_,
                          paid=row['cost'],usable=int(ok),authorized=int(block['accepted'][i]),
                          changed=int(item['step'][:,i].max()>0)))
                        totals[v].update(fields=1,cost=row['cost'],usable=int(ok))
            costs[v]=dated
            if v.startswith(('equal_','use_')):assert costs[v]==costs[GO]
    publish(f,dict(inputs=src,table=table(f.with_suffix('.csv'),rows),totals=dict(totals),
                    utc=utc(),seconds=monotonic()-tic))
    print('paid',dict(totals.get(GO,{})))


def run(s):
    cfg=settings(s)
    # Preserve JSON structural equality, including composite method descriptions.
    cfg['methods']=[list(x)for x in cfg['methods']]
    freeze(TRIAL,s,cfg,suite,False)
    record(s)
    if s=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY)
    run(p.parse_args().stage)
