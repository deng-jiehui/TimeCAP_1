"""Separate cost-free training proposals from paid choices. Only fill cells without a complete proposal."""
from value_topicterms import (SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,lru_cache,
    ArgumentParser,Counter,defaultdict,digest,re,SPEC,TRAIN,EARLY,ROOT,POINT,WX,GROUP,CONTRACT,PAPER,
    COLUMNS,TYPES,LOCK,REVISION,SYSTEM,LIMIT,prior,combine,eligible,plan,output,fixed,FIELDS,
    TRUE,ABSENT,SHIFT,ARMS,MIN,TOL,ENOUGH,INITIAL,services,earlier,lookup,note,evidence,statements,
    mechanical,AREA,PLAN_,DRAFT,OPEN,ALL,NONCONTENT,PLAIN,proposals,preliminary,TOKEN,BLOCK,WORDS,SEAL,
    COUNT,columns,ledger,interpret,compile_,DESCRIPTION,frequency,service_text,prompt)
from value_topiccredit import goal
import value_topiccredit,value_topicterms

ROOT_=AREA/'explore'
CHALLENGE=ROOT_/'unattempted.json'
ALTERNATIVE=ROOT_/'topics.json'
TERMS=ROOT_/'terms.json'
ADDED=ROOT_/'supplements.json'
OLD='original'
NEW='explored'
NEWWORD='rephrase'
TRAINING=('You are designing candidate probes for a historical training simulation. Giving a proposal is free. '
    'The policy will later decide whether to use the probe at all based on measured loss. '
    'Propose one observable topic even if evidence may be weak. A topic must be directly searchable '
    'in the described archive. Respect the available times and quantities.')
WRITER=('This is a vocabulary exercise for a training experiment. A test of a proxy is allowed. '
        'No current values are known. Give the closest search terms available, even if the effect is weak. '
        'A separate policy can later discard this candidate. Do not give a prediction or action. ')


def idea(r):
    t,k=r['t'],r['service']
    allowed=services(t)if k==OPEN else (k,)
    v=proposals()[t][str(r['slot'])][r['arm']]
    if not v.endswith(goal(allowed)):raise ValueError('unexpected source instructions')
    return TRAINING+'\n'+v.removesuffix(goal(allowed))+goal(allowed).removesuffix(' You may say STOP.')


def queries():
    z={t:{}for t in TASKS}
    for r in ledger():
        # A drafted topic stays intact even if its writer declined it.
        d=z[r['t']].setdefault(str(r['slot']),{})
        if r['topic']:continue
        d[r['arm']]=idea(r)
    return z


def spec():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),source=sha(SEAL),plan=sha(PLAN_),
       limit=LIMIT,model=REVISION,temperature=0.,top_p=1.,
       code=[sha(Path(k.__file__))for k in (value_topiccredit,value_topicterms)])


def plan_():
    if not CHALLENGE.exists():
        tic=monotonic();q=queries()
        publish(CHALLENGE,dict(spec=spec(),requests=q,hash=digest(q),seconds=monotonic()-tic,utc=utc()))
    m=read(CHALLENGE)
    assert m['spec']==spec()and m['hash']==digest(m['requests'])
    return m['requests']


def topics(write=False,physical=None):
    job=plan_()
    return output(ALTERNATIVE,job,dict(plan=sha(CHALLENGE),config=spec()),write,physical)


def revise(r,d):
    if r['result']=='valid':return r|dict(source=OLD)
    if r['topic']:return r|dict(source=NEWWORD)
    k=r['service'];t=r['t']
    x=d[t][str(r['slot'])][r['arm']]
    stat,j,title=interpret(x,services(t)if k==OPEN else (k,))
    return r|dict(source=NEW,status=stat,topic=title,raw=x,kind=j)


@lru_cache(1)
def redraft():
    d=topics()
    return [revise(r,d)for r in ledger()]


def rewrite(r):
    tail='For no useful measurable terms output STOP.'
    text=prompt(r)
    assert text.endswith(tail)
    return WRITER+'\n'+text.removesuffix(tail)+'Give at least one term.'


def words(write=False,physical=None):
    plan={t:{} for t in TASKS}
    for r in redraft():
        d=plan[r['t']].setdefault(str(r['slot']),{})
        if r['source']!=OLD and r['topic']:d[r['arm']]=rewrite(r)
    return output(TERMS,plan,dict(plan=sha(CHALLENGE),topics=sha(ALTERNATIVE),config=spec()),
                  write,physical,True)


@lru_cache(1)
def added():
    cfg=spec()|dict(questions=sha(ALTERNATIVE),terms=sha(TERMS))
    if not ADDED.exists():
        tic=monotonic();data=words()
        records=[]
        for r in redraft():
            w=data[r['t']][str(r['slot'])].get(r['arm'],'')
            if r['source']==OLD:
                assert not w
                records.append(r)
            else:records.append(compile_(r,w))
        counts={k:dict(Counter(r['result']for r in records if r['arm']==k))for k in ALL}
        publish(ADDED,dict(spec=cfg,records=records,hash=digest(records),table=table(ADDED.with_suffix('.csv'),records),
                     rows=counts,utc=utc(),seconds=monotonic()-tic))
    u=read(ADDED)
    assert u['spec']==cfg and u['table']==sha(ADDED.with_suffix('.csv'))and u['hash']==digest(u['records'])
    return u['records']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('step',choices=('plan','idea','terms','seal'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.step=='plan':print(utc(),sum(len(r)for d in plan_().values()for r in d.values()))
    if a.step=='idea':topics(True,a.physical)
    if a.step=='terms':words(True,a.physical)
    if a.step=='seal':
        added()
        print(utc(),read(ADDED)['rows'])
