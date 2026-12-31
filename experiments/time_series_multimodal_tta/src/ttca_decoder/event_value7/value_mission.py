"""A free, one-request writer guided by the outcomes of earlier questions. All decisions precede retrieval."""
from value_mechanisms import (PERSIST,TARGET,premises,HOME,TASKS,SEED,SEEDS,SPEC,Path,OUT,SETUP,read,sha,
               digest,publish,np,ArgumentParser,Counter,Model,hardware,ready,flock,LOCK_EX,LOCK_NB,
               LIMIT,REVISION,SYSTEM,utc,monotonic,lru_cache,w,ExitStack)
from value_consequence import estimate,plan,location,memory
from value_extend import register
from value_writer import state,rows as writers
from value_index import queries
from value_data import data,targets
from replay_data import clean

NAME='mission'
BASELINE=('events','identity','permutation','unfiltered')
CAP=145


def advice(t,stage,mode='events'):
    if mode=='unfiltered':return memory(stage)[t]['events']['samples']
    z,items=estimate(t,stage,mode)
    vetted=premises(t)
    return plan(z,[r for r in items if r['name']in vetted and vetted[r['name']]['admit']])


def instruction(t,stage,ix,guide,prototype):
    origin=state(t,stage,ix)
    return (origin+'\nYou have one public archive search. In earlier settled cases the following measurement '
         'was considered as a potential correction. It may be irrelevant now. '
         'The old publication series was '+guide['topic'][:CAP]+'. '
         'A possible verification was "'+prototype+'". You have not observed a current release. '
         'Write a search for a specific fact missing from the present history. '
         'Use your own terms to narrow the issue, or explore a different mechanism if more appropriate. '
         'Use precise wording from public notices, include the entity and phenomenon. '
         'Do not predict, assume an observation or use hindsight. '
         'Return a single English search of 6 to 16 words without dates, commands, explanations or links. '
         'If no observation is worth the cost, return STOP.')


def static(t,r):
    if not r['source']:return ('stop','')
    return 'search',clean(SPEC[t]['question']+' '+r['topic'])


def proto(t,r):
    v=premises(t).get(r['source'])
    if v is None:return ('stop','')
    return v['status'],v['query']


def proposals(stage):
    guides={t:{m:{r['id']:r for r in advice(t,stage,m)}for m in BASELINE}for t in TASKS}
    out=[];queue={}
    for (t,i),past in zip(targets(stage),writers(stage,w.INIT),strict=True):
        uid=str(data(t)['ids'][i])
        assert uid==past['id']
        group={m:byid[uid]for m,byid in guides[t].items()}
        hint=group['events']
        inherited=(past['status'],past['query'])
        label=static(t,hint) if hint['source']else inherited
        memory_=proto(t,hint)if hint['source']else inherited
        method=''
        if hint['source']:
            text=instruction(t,stage,i,hint,memory_[1])
            method=Model.key(text,0)
            assert queue.setdefault(method,(text,0))==(text,0)
        args=dict(template=label,prototype=memory_)
        for arm in ('identity','permutation','unfiltered'):
            info=group[arm]
            args[arm]=proto(t,info)if info['source']else inherited
        out.append(dict(id=uid,task=t,group=group,inherited=inherited,args=args,key=method))
    return out,queue


def dest(stage):return HOME/stage/'writer.json'


def contract(stage):
    return dict(decisions=sha(location(stage)),relevance=sha(TARGET),original=digest(list(queries(stage))),
              code=sha(Path(__file__)),generation=dict(temperature=0,top_p=1.,revision=REVISION,
              seed=SEED,limit=LIMIT,system=digest(SYSTEM)),stage=stage)


def run(stage,physical):
    tick=monotonic()
    f=dest(stage)
    cfg=contract(stage)
    if ready(f,cfg):return
    assert not (OUT/'frozen.json').exists()
    rows,queue=proposals(stage)
    print(utc(),stage,'new prompts',len(queue))
    for t in TASKS:
        g=[v['group']['events']for v in rows if v['task']==t]
        print(t,'ask',sum(x['request']for x in g),'purpose',Counter(x['source']for x in g))
    if physical is None:return
    with ExitStack()as stack:
        PERSIST.mkdir(parents=True,exist_ok=True)
        handle=stack.enter_context((PERSIST/'writer.lock').open('a+'))
        flock(handle,LOCK_EX|LOCK_NB)
        if ready(f,cfg):return
        answers={};device={}
        if queue:
            # Physical 0/1 are exposed as logical 2/3. Check both physical UUID and visible card.
            hardware(physical)
            model=Model(PERSIST/'writer.sqlite',physical)
            stack.callback(model.close)
            device=model.device
            answers=dict(model.run(stage+' deliberate',list(queue.values())))
            assert set(answers)==set(queue)
        for r in rows:
            key=r['key']
            r['answer']=answers[key]if key else ''
            choice=w.decode(r['answer'])if key else r['inherited']
            r['args']['compose']=choice
            # Interventions on wording at fixed topic and the same number of tool calls.
            r['args']['expand']=('search',clean(r['args']['prototype'][1]+' '+choice[1]))if choice[0]=='search' and key else choice
        order=list(rows[0]['args'])
        assert all(list(v['args'])==order for v in rows)
        publish(f,dict(spec=cfg,rows=rows,order=order,digest=digest(rows),count=len(queue),device=device,
                 utc=utc(),seconds=monotonic()-tick))
        print(utc(),stage,Counter(r['args']['compose'][0]for r in rows))


@lru_cache(None)
def archive(stage):
    d=read(dest(stage))
    assert d['spec']==contract(stage) and d['digest']==digest(d['rows'])
    return d


def seal(stage):
    d=archive(stage)
    register(stage,NAME,dict(writer=sha(dest(stage))),((r['id'],{k:tuple(r['args'][k])
                            for k in d['order']})for r in d['rows']))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    p.add_argument('step',choices=('write','register'))
    p.add_argument('--physical',type=int,choices=(0,1))
    args=p.parse_args()
    if args.step=='write':run(args.stage,args.physical)
    else:seal(args.stage)
