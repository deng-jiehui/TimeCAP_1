"""Retain, abstain or mutate after actually searching with earlier natural-language candidates."""
from value_pairindex import (SEED,SEEDS,TASKS,SPEC,np,sha,Path,read,publish,digest,ArgumentParser,table,
    utc,monotonic,lru_cache,Counter,defaultdict,save_npz,EARLY,TRAIN,CLOSE,PHASES,FITSTAGES,informative,
    state,OBSERVED,clean,DAY,query,signature,normalize,indices,ENOUGH,MAXIMUM,TOL,EPSILON,REGULARIZATION,
    UNIT,PENALTY,PRIOR,PRIMARY,CLOUD,ROUTES,base,metadata,HOME,TEXT,MEASURE,NOW,DELAYED,DELAYS,catalog,
    FRESH,EDIT,UNION,CLOCK,STALE,TOGETHER,NARROW,CANDIDATES,READERS,OUTPUT,library,stamp,sealed,
    returns,centered,past,LEARN,REQUEST,examples,key,sample,alternatives,preface,account,initial_queries,
    VECTOR,LIST,READY,IDLE,FACT,HIDE,FLIP,PLANS,SYSTEM,LIMIT,REVISION,vectors,verify,write,parse,receipt,
    embed,embeddings,context,order,query_results,effect,cutoff,directions,mechanical,total,specification,
    AUTO,ASK,DENSE,NEWEST,CONDITIONAL,POOL,pricing,correct,multiplier,passage,score,projection,coefficient,
    value,moved)
from value_pressupdate import UPDATED,BLIND,REVERSE,REVISIONS,CUE,REWRITE
import value_pairindex,value_pairlessons,value_pressupdate,value_purchases,value_seek,value_exemplars

FEEDBACK=LEARN/'rollouts.json'
LESSON=LEARN/'mutation.json'
MERGED=LEARN/'children.json'
WORDS=LEARN/'words.json'
FINAL=LEARN/'language.json'
SECOND='matched_reports_v2'
PARENT='parent'
SILENT='stop'
MUTATION=('Propose a new topic to fix a missed opportunity. Change the actual development, location, '
  'instrument, feature or period being investigated, not merely the phrasing. If a prior topic already '
  'solves the problem, repeat it verbatim. STOP when no topic is worth a search.')
PANEL=PLANS+REVISIONS


def tournament(rows):
    # Each proposed topic competed against the same prequential reader, automation and the zero-change policy.
    candidates=[SILENT]+list(rows)
    return max(candidates,key=lambda k:0. if k==SILENT else rows[k]['price'])


def experience(t):
    info=examples()[t]
    if not info:return {}
    fence,earlier,unused=cutoff(t)
    x=context(t,EARLY);b=context(t,TRAIN)
    assert max(x['d']['ends'])<min(b['d']['clocks'])and min(b['d']['clocks'][unused])>=fence
    observed={};school=initial_queries()[t]
    cached={v:sample(t,TRAIN,v)for v in CANDIDATES}
    for group,case in info.items():
        v,j=case['view'],case['category']
        auto=mechanical(b,directions(x,v,j))
        by_query={k:query_results(b,q,vectors())for k,q in school[group].items()}
        picked=auto|by_query
        data={k:total(effect(b,v,q),earlier)for k,q in picked.items()}
        parent=tournament({k:data[k]for k in PLANS})
        rival=tournament({k:data[k]for k in auto})
        best=tournament(data)
        # Show opportunities missed by the best surviving strategy, including no request.
        receipt_=picked.get(best,np.full(len(earlier),-1,int))
        new=alternatives(cached[v],earlier,j,receipt_)
        observed[group]=dict(view=v,category=j,account=data,previous=school[group],survivor=parent,
                    challenger=rival,winner=best,missed=new,until=fence,last=int(max(b['d']['ends'][earlier])))
    return observed


def config():
    from value_pairresume import original
    return dict(source=original(Path(__file__),FEEDBACK),seed=SEED,seeds=list(SEEDS),prior=sha(LIST),
         features=sha(receipt(VECTOR)),stages=[specification(k)for k in FITSTAGES],
         system=digest(SYSTEM),model=REVISION,tokens=LIMIT,top_p=1.,temperature=0.,
         dependencies=[sha(Path(m.__file__))for m in (value_pressupdate,value_seek,value_exemplars,
                value_purchases,value_pairindex,value_pairlessons)])


def train():
    tic=monotonic();cfg=config()
    if FEEDBACK.exists():assert read(FEEDBACK)['spec']==cfg;return
    memory={t:experience(t)for t in TASKS}
    summary=[dict(task=t,group=g,arm=k,**row,language=v['survivor'],selected=v['winner'],
         alternative=v['challenger'],missed=v['missed']['distinct'])for t,groups in memory.items()
             for g,v in groups.items()for k,row in v['account'].items()]
    publish(FEEDBACK,dict(spec=cfg,history=memory,report=table(FEEDBACK.with_suffix('.csv'),summary),
            utc=utc(),seconds=monotonic()-tic))
    print(utc(),dict(Counter(x['winner']for groups in memory.values()for x in groups.values())))


@lru_cache(1)
def memory():
    x=read(FEEDBACK)
    assert x['spec']==config()
    return x['history']


def describe(row,style):
    scores=row['account'];n=next(iter(scores.values()))['n']
    lines=['Results from '+str(n)+' settled dates. No search keeps the forecast unchanged and scores zero.']
    for i,k in enumerate(PLANS):
        item=row['previous'][k];stat=scores[k]
        lines.append('Proposal '+str(i+1)+': '+(item['query']if item['status']==READY else 'no query'))
        if style!=HIDE:
            m=1 if style==FACT else -1
            lines.append('Retrieved %d, loss reduction %+.3f points, net correct %+.2f.'%
              (stat['hits'],100*m*stat['gain'],m*stat['net']))
    if style==HIDE:lines.append('All performance feedback withheld.')
    else:
        peer=scores[row['challenger']]if row['challenger']!=SILENT else dict(gain=0.,net=0.)
        lines.append('Automatic alternative including no search, loss reduction %+.3f points, net correct %+.2f.'%
                 (100*m*peer['gain'],m*peer['net']))
    return lines


def instruction(t,row,style):
    assert row['last']<row['until']and all(x['end']<row['until']for x in row['missed']['examples'])
    lines=preface(t,row['category'],row['view'])+describe(row,style)
    return '\n'.join(lines+account(row['missed']['examples'],style)+[MUTATION,REQUEST])


def prompts():
    return {t:{g:{k:instruction(t,r,s)for k,s in zip(REVISIONS,PLANS)}for g,r in a.items()}
            for t,a in memory().items()}


def settings(kind):
    origin=config()
    if kind==CUE:origin=origin|dict(rewrite=sha(Path(__file__)))
    return origin|dict(kind=kind,feedback=sha(FEEDBACK),language=sha(MERGED)if kind==CUE else '',
                     prompts=digest(rephrase()if kind==CUE else prompts()))


def inspect():
    tic=monotonic();cfg=settings(UPDATED)|dict(batch=sha(LESSON))
    if MERGED.exists():assert read(MERGED)['spec']==cfg;return
    out=verify(LESSON,prompts(),settings(UPDATED));suite={};counts=Counter()
    for t,sets in out.items():
        suite[t]={}
        for g,arms in sets.items():
            earliest=initial_queries()[t][g];winner=memory()[t][g]['survivor']
            survivor=earliest.get(winner,dict(query='',status=IDLE,action=IDLE))
            update={k:parse(v)for k,v in arms.items()}
            counts.update((k,q['status'])for k,q in update.items())
            suite[t][g]=earliest|update|{PARENT:survivor}
    publish(MERGED,dict(spec=cfg,suite=suite,utc=utc(),seconds=monotonic()-tic))
    print(utc(),dict(counts))


@lru_cache(1)
def combined():
    d=read(MERGED);assert d['spec']==settings(UPDATED)|dict(batch=sha(LESSON))
    return d['suite']


def rephrase():
    run={t:{}for t in TASKS}
    for t,groups in combined().items():
        for g,choices in groups.items():
            for k,q in choices.items():
                if q['status']==READY:
                    run[t].setdefault(g,{})[k]='Question: '+SPEC[t]['question']+'\nTopic: '+q['query']+'\n'+REWRITE
    return run


def paraphrase(raw,base):
    if base['status']!=READY:return dict(base,action='skipped')
    parsed=parse(raw,base)
    # This substep cannot change the search decision.
    if parsed['status']!=READY:return dict(base,action='fallback_'+parsed['status'])
    return parsed


def accept():
    tic=monotonic();cfg=settings(CUE)|dict(batch=sha(WORDS))
    if FINAL.exists():assert read(FINAL)['spec']==cfg;return
    out=verify(WORDS,rephrase(),settings(CUE));suite={};report=[]
    for t,groups in combined().items():
        suite[t]={}
        for g,choices in groups.items():
            rows={k+CUE:paraphrase(out[t].get(g,{}).get(k,''),q)for k,q in choices.items()}
            suite[t][g]=choices|rows
            report.extend(dict(task=t,key=g,arm=k,**v)for k,v in suite[t][g].items())
    publish(FINAL,dict(spec=cfg,suite=suite,table=table(FINAL.with_suffix('.csv'),report),
        utc=utc(),seconds=monotonic()-tic))
    print(utc(),dict(Counter(r['action']for r in report if r['arm'].endswith(CUE))))


@lru_cache(1)
def plan():
    d=read(FINAL)
    assert d['spec']==settings(CUE)|dict(batch=sha(WORDS))and d['table']==sha(FINAL.with_suffix('.csv'))
    return d['suite']


@lru_cache(1)
def lexicon():return embeddings(SECOND,FINAL,plan())


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('train','revise','merge','words','accept','embed'))
    p.add_argument('--physical',type=int,choices=(0,1));a=p.parse_args()
    if a.step=='train':train()
    elif a.step in ('revise','words'):
        assert a.physical in (0,1)
        if a.step=='revise':write(LESSON,settings(UPDATED),prompts(),a.physical)
        else:write(WORDS,settings(CUE),rephrase(),a.physical)
    elif a.step=='merge':inspect()
    elif a.step=='accept':accept()
    else:embed(SECOND,FINAL,plan(),a.physical)
