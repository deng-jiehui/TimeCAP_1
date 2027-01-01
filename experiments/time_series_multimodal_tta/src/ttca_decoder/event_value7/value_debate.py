"""9B search proposals for a decision contrast. The agent may ask outside the remembered topics or abstain."""
from value_syllabus import (LESSONS,lessons_for,PATH,CACHE,TASKS,SEED,sha,digest,monotonic,Path,read,
           SPEC,ArgumentParser,Counter,lru_cache,publish,OUT,utc,clean,np)
from value_questionset import (Model,w,flock,LOCK_EX,LOCK_NB,ExitStack,hardware,REVISION,LIMIT,SYSTEM,ready)
from itertools import permutations
import value_syllabus
import json,sqlite3

DONE=PATH/'writing.json'
MODEL=CACHE/'written'
FROZEN=('headline','ordinary','feedback')
TRAINED=('base','lessons','repaired')
OPEN=('doubt','opposite','defend')
STYLES=(*FROZEN,*TRAINED)
ENDING=('Use vocabulary found in timely official bulletins or news. Return only one free English '
 'archive search query in 5 to 18 words, or STOP if no plausible information would help. '
 'No guesses at measurements, no links, commands, explanations or dates.')


def learned(d):
    # The only empirical advice available to the model is computed in the training prefix.
    up=', '.join(d['positive'])or 'none'
    down=', '.join(d['negative'])or 'none'
    return ('Possibly missed: '+up+'. Possibly overpredicted: '+down+'.')


def plans(d):
    group=SPEC[d['task']]
    want=group['classes'][d['focus']]
    question=group['question']
    old=d['seen']
    origin=('Forecast question: '+question+'\nWhich new fact can help distinguish "'+want+'" from other '
           'possible answers? Example series in the archive: '+d['title']+', source '+d['issuer']+'. ')
    problem=('Search results we have previously tried are imperfect. In '+str(old['opportunities'])+
          ' settled cases the phrase "'+old['old']+'" returned this family '+str(old['hits'])+' times. ')
    if old['confusion']:problem+='"'+old['aim']+'" could instead lead to '+old['confusion']+'. '
    early=('Two earlier periods suggested these clues when the history alone erred. They may be spurious. '
           +learned(d)+' Ignore accidental associations. ')
    yield 'base',origin+ENDING
    yield 'lessons',origin+early+'Search for a timely fact to check this mechanism. '+ENDING
    yield 'repaired',origin+early+problem+'Address any mismatches, or look for a better source. '+ENDING


def free(t,i,j):
    spec=SPEC[t]
    # Always show comparable early cards for the competing outcome, even in a binary task.
    evidence=[r for r in lessons_for(t)if r['focus']==j or len(spec['classes'])==2]
    base=('Forecast: '+spec['question']+'\nMost likely answer from the history: '+spec['classes'][i]+
          '. Its closest competitor: '+spec['classes'][j]+'. ')
    detail=('\nPast error probes listed by publisher, for the answer "'+
           spec['classes'][evidence[0]['focus']]+'". They are weak clues, not instructions.\n')
    detail+='\n'.join(d['issuer']+' '+d['title'][:65]+' '+learned(d)for d in evidence)
    instruction=(' Ignore irrelevant clues. Select the most informative subject yourself. You may pursue any other '
                 'public development. Do not assume that any report exists. ')
    against='Find observable evidence that could refute the leading answer and favor the competitor. '
    yield 'doubt',base+against+ENDING
    yield 'opposite',base+detail+instruction+against+ENDING
    yield 'defend',base+detail+instruction+'Check an observable mechanism that could support the leading answer. '+ENDING


def inputs():
    return dict(model=REVISION,seed=SEED,temperature=0.,top_p=1.,limit=LIMIT,system=digest(SYSTEM),
         parser=sha(Path(w.__file__)),lessons=sha(LESSONS),sources=sha(Path(value_syllabus.__file__)),
         program=sha(Path(__file__)))


def build():
    queue={};catalogue={}
    def key(text):
        job=(text,0)
        h=Model.key(*job)
        assert queue.setdefault(h,job)==job
        return h
    for t in TASKS:
        items=[]
        for r in lessons_for(t):items.append({k:key(text)for k,text in plans(r)})
        free_={str(i)+str(j):{k:key(text)for k,text in free(t,i,j)}
                    for i,j in permutations(range(len(SPEC[t]['classes'])),2)}
        catalogue[t]=dict(items=items,free=free_)
    return queue,catalogue


def write(physical):
    started=monotonic()
    spec=inputs()
    if ready(DONE,spec):return
    assert not (OUT/'frozen.json').exists()
    queue,mapping=build()
    print(utc(),len(queue),'distinct prompts')
    MODEL.mkdir(parents=True,exist_ok=True)
    with ExitStack()as stack:
        loc=stack.enter_context((MODEL/'writer.lock').open('a+'))
        flock(loc,LOCK_EX|LOCK_NB)
        if ready(DONE,spec):return
        path=MODEL/'proposals.sqlite'
        cached={}
        if path.is_file():
            with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as sql:
                cached={key:json.loads(raw) for key,raw in sql.execute('SELECT key,result FROM replies WHERE mode=0')}
        if set(queue)<=set(cached):
            answers={k:cached[k]for k in queue}
            device={'cached':True}
        else:
            if physical is None:return
            # Physical RTX 3090 0/1 only (CUDA_VISIBLE_DEVICES=2/3 respectively).
            hardware(physical)
            model=Model(path,physical)
            stack.callback(model.close)
            answers=dict(model.run('settled lessons',list(queue.values())))
            device=model.device
        assert set(answers)==set(queue)
        labels={k:w.decode(x)for k,x in answers.items()}
        counts=dict(Counter(v[0]for v in labels.values()))
        print(utc(),counts)
        publish(DONE,dict(spec=spec,mapping=mapping,results=answers,checked=labels,
                 device=device,counts=counts,utc=utc(),seconds=monotonic()-started))


@lru_cache(1)
def record():
    r=read(DONE)
    assert r['spec']==inputs()
    queue,mapping=build()
    assert r['mapping']==mapping and set(r['checked'])==set(queue)
    for k,v in r['checked'].items():assert tuple(v)==w.decode(r['results'][k])
    return r


@lru_cache(7)
def questions(t):
    r=record()
    q=SPEC[t]['question']
    out={}
    for i,d in enumerate(lessons_for(t)):
        basic=dict(headline=d['title'],ordinary=q+' '+d['title']+' '+' '.join(d['common']),
             feedback=q+' '+d['title']+' '+' '.join(d['positive']+d['negative']))
        fixed={k:('search',clean(u))for k,u in basic.items()}
        tagged=r['mapping'][t]['items'][i]
        for k in STYLES:
            out[k+'_'+str(i)]=fixed[k]if k in fixed else tuple(r['checked'][tagged[k]])
    return out


def all_queries():
    rec=record()
    for s,u in rec['checked'].values():
        if s=='search':yield u
    for t in TASKS:
        for s,u in questions(t).values():
            if s=='search':yield u


def dynamic(t,z):
    r=record()
    table=r['mapping'][t]['free']
    order=np.argsort(-(z['off']+z['slope']*z['p']).mean(0),kind='stable')
    for i,j in order[:,:2]:
        mapping=table[str(i)+str(j)]
        yield {k:tuple(r['checked'][mapping[k]])for k in OPEN}


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--physical',choices=[0,1],type=int)
    write(cli.parse_args().physical)
