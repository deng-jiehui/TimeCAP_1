"""Teach search from settled returns relative to doing nothing and to querying the original question."""
from value_presswriter import (DEST,HEAD,BODY,TASKS,SEED,SEEDS,sha,Path,read,digest,utc,np,ArgumentParser,
     monotonic,publish,Counter,lru_cache,table,SPEC,clean,query,signature,TRAIN,EARLY,EPSILON,TOL,
     FACT,HIDE,FLIP,PLANS,PLAN,VECTORS,CASES,READY,IDLE,REQUEST,SYSTEM,LIMIT,REVISION,verify,write,
     proposals,remembered,parse,preface,advice,receipt,embed,embeddings)
from value_contrastfeedback import (context,past,actions,learn,gain,reward,take,order,ASK,LEARN,NEG,NEWEST,POOL,
     returns,slot,FITSTAGES,COHORTS,START,TRAIN_WIDTH)
import value_presswriter,value_contrastfeedback,value_seek

OBSERVED=DEST/'experience.json'
LESSON=DEST/'revision.json'
COMBINED=DEST/'two_rounds.json'
WORDS=DEST/'rewrite.json'
SEALED=DEST/'final.json'
UPDATED='revised'
BLIND='ungraded'
REVERSE='backward'
REVISIONS=(UPDATED,BLIND,REVERSE)
STYLES=PLANS+REVISIONS
CUE='_words'
VECTOR='publication_followup'
SWAP=(ASK,LEARN,NEWEST)
REWRITE=('Rewrite the search topic as a focused archive keyword query of three to ten words. Keep the '
    'topic and target unchanged. Prefer the words used in actual news or bulletins. Only return the '
    'search terms. No dates, instructions, predictions or quotations.')
EDIT=('Use these later examples and past search performance to reconsider the topic. The question, search '
    'budget and publication type stay fixed. Reply KEEP to retain the previous choice, STOP for no search, '
    'or change to a more useful topic.')


def retrieve(b,row,lib):
    if row['status']!=READY:return np.full(len(b['ix']),-1,int)
    return order(b,b['v']@lib[signature(query(row['query']))])


def training_signal(b,view,x,auto,mask):
    # Same dates and same response model, including abstentions, missing and ineffectual results.
    g,n=gain(b,view);center=reward(b,view)
    def outcome(idx):
        return dict(loss=float(take(g,idx)[mask].sum()),net=float(take(n,idx)[mask].sum()),
              contrast=float(take(center,idx)[mask].sum()),found=int(((idx>=0)&mask).sum()))
    return dict(issued=int(mask.sum()),available=int((mask&(b['count']>0)).sum()),
          multi=int((mask&(b['count']>1)).sum()),different=int(((x>=0)&(auto>=0)&(x!=auto)&mask).sum()),
          policy=outcome(x),automatic=outcome(auto))


def actual(t,lib):
    report={}
    if not remembered()[t]:return report
    z,paid,_,fence=past(t)
    for k,r in remembered()[t].items():
        key=r['source'];view=r['reader']
        b=context(t,TRAIN,key);old=context(t,EARLY,key)
        ok=np.isin(b['ix'],paid)
        assert np.array_equal(paid,b['ix'][ok]) and np.all(z['end'][paid]<fence)and fence==int(r['recent']['until'])
        robot=actions(b,learn(old,view))[ASK]
        plan=proposals()[t][k][FACT]
        x=retrieve(b,plan,lib)
        report[k]=dict(group=k,first=plan,feedback=training_signal(b,view,x,robot,ok),
                     last=int(max(z['end'][paid])),until=int(fence))
    return report


def condition():
    return dict(program=sha(Path(__file__)),system=digest(SYSTEM),seed=SEED,seeds=list(SEEDS),
         temperature=0.,top_p=1.,limit=LIMIT,revision=REVISION,ratio=[START,TRAIN_WIDTH],
         cases=sha(CASES),previous=sha(PLAN),vectors=sha(receipt(VECTORS)),
         code=[sha(Path(m.__file__))for m in (value_presswriter,value_contrastfeedback,value_seek)])


def train():
    tic=monotonic();cfg=condition()
    if OBSERVED.exists():assert read(OBSERVED)['spec']==cfg;return
    lib=embeddings(VECTORS,PLAN,proposals())
    saved={t:actual(t,lib)for t in TASKS}
    publish(OBSERVED,dict(spec=cfg,records=saved,utc=utc(),seconds=monotonic()-tic))
    rows=[q['feedback']for d in saved.values()for q in d.values()]
    print(utc(),len(rows),'topics',sum(q['multi']for q in rows),'opportunities',
          sum(q['different']for q in rows),'swaps',flush=True)


@lru_cache(1)
def experience():
    x=read(OBSERVED);assert x['spec']==condition()
    return x['records']


def explain(row,arm):
    resp=row['feedback'];q=row['first']
    lines=['Old choice: '+(q['query'] or 'STOP')+'.',
          'Earlier opportunities %d, several articles %d, different returns from a direct search %d.'%
          (resp['issued'],resp['multi'],resp['different'])]
    if arm==HIDE:return lines+['Forecast performance withheld.']
    lines.append('Settled totals, positive means improvement over no change. Only different articles can '
                 'improve selection within a date. Prefer STOP over harmful changes.')
    for label,who in [('Your choice','policy'),('Direct question','automatic')]:
        r=resp[who];m=1 if arm==FACT else -1
        lines.append('%s: found %d, probability error reduction %.4f, net correct %+.2f, '
          'within-date text gain %+.4f.'%(label,r['found'],m*r['loss'],m*r['net'],m*r['contrast']))
    return lines


def revision(t,k,r,mode):
    a=remembered()[t][k]
    assert r['last']<r['until'] and r['until']==a['recent']['until']
    lines=preface(t,a)+explain(r,mode)+advice(a['recent']['usable'],mode)
    return '\n'.join(lines+[EDIT,REQUEST.replace('Return just STOP','Return KEEP for no revision. Return STOP')])


def prompts():
    return {t:{k:{variant:revision(t,k,r,mode)for variant,mode in zip(REVISIONS,PLANS)}
        for k,r in groups.items()}for t,groups in experience().items()}


def settings(kind):
    return condition()|dict(kind=kind,history=sha(OBSERVED),
        original=sha(COMBINED)if kind==CUE else '',index=digest(rephrase()if kind==CUE else prompts()))


def inspect():
    tic=monotonic();cfg=settings(UPDATED)|dict(batch=sha(LESSON))
    if COMBINED.exists():assert read(COMBINED)['spec']==cfg;return
    out=verify(LESSON,prompts(),settings(UPDATED));suite={};counts=Counter()
    for t,sets in out.items():
        suite[t]={}
        for g,arms in sets.items():
            earliest=proposals()[t][g]
            update={k:parse(v,earliest[FACT])for k,v in arms.items()}
            counts.update((k,q['action'])for k,q in update.items())
            suite[t][g]=earliest|update
    publish(COMBINED,dict(spec=cfg,suite=suite,utc=utc(),seconds=monotonic()-tic))
    print(utc(),dict(counts))


@lru_cache(1)
def combined():
    d=read(COMBINED);assert d['spec']==settings(UPDATED)|dict(batch=sha(LESSON))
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
    if SEALED.exists():assert read(SEALED)['spec']==cfg;return
    out=verify(WORDS,rephrase(),settings(CUE));suite={};report=[]
    for t,groups in combined().items():
        suite[t]={}
        for g,choices in groups.items():
            rows={k+CUE:paraphrase(out[t].get(g,{}).get(k,''),q)for k,q in choices.items()}
            suite[t][g]=choices|rows
            report.extend(dict(task=t,key=g,arm=k,**v)for k,v in suite[t][g].items())
    publish(SEALED,dict(spec=cfg,suite=suite,table=table(SEALED.with_suffix('.csv'),report),
        utc=utc(),seconds=monotonic()-tic))
    print(utc(),dict(Counter(r['action']for r in report if r['arm'].endswith(CUE))))


@lru_cache(1)
def plan():
    d=read(SEALED)
    assert d['spec']==settings(CUE)|dict(batch=sha(WORDS))and d['table']==sha(SEALED.with_suffix('.csv'))
    return d['suite']


@lru_cache(1)
def vectors():return embeddings(VECTOR,SEALED,plan())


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
    else:embed(VECTOR,SEALED,plan(),a.physical)
