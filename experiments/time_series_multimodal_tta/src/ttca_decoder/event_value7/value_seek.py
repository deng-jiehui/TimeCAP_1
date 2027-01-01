"""Evolve a search brief from observed forecast errors. Free proposals may decline or depart from every brief."""
from value_tracks import (AREA,TASKS,SEED,STAGES,OUT,Path,sha,digest,np,Counter,defaultdict,read,utc,publish,
             monotonic,ArgumentParser,lru_cache,SPEC,stamp as learn,scores)
from value_sequences import VAULT
from value_debate import (Model,w,hardware,SYSTEM,REVISION,LIMIT,flock,LOCK_EX,LOCK_NB,ExitStack,
                           sqlite3,json,permutations,clean)
from value_data import SEEDS
import value_tracks

ARCHIVE=VAULT/'requests'
CACHE=ARCHIVE/'prompts.sqlite'
TIME_ONLY={'age at cutoff minutes','release age days'}
FAMILIES=('catalogue','technical','specific','write','informed')
VETO=' If a connection is not plausible or the relevant fact cannot be retrieved in time, return STOP.'
FINISH=(' Reply only with a single free English archive search query, roughly 6 to 18 words. Include concrete '
        'terms, identifiers, location or interval where useful. Do not invent any current measurement, date, or result.')


def topic_key(r):return (r['group'],r['title'],r['lead'])


def best(item):
    return next((r for r in item['rules']if r['field']not in TIME_ONLY),None)


@lru_cache(42)
def topics(t,s,kind='settled'):
    # No item counts or example from the upcoming period. All selection and language come from history.
    old=scores(s)[kind][t]
    assert old['until']<old['cut']
    choices=[]
    for item in old['subjects']:
        r=best(item)
        if not r:continue
        choices.append(dict(group=item['group'],title=item['title'],focus=r['outcome'],lead=item['lead'],
            observation=r['field'],interval=r['window'],direction=int(np.sign(r['slope'])),
            n=r['n'],confidence=r['global'],fit=r['support'],source=r['history']))
    return choices


def clue(t,brief):
    c=SPEC[t]['classes'][brief['focus']]
    side='larger'if brief['direction']==1 else 'smaller'
    return (brief['group'].split(' | ')[-1]+' — '+brief['title']+'. Check '+brief['observation']+
           ' ('+brief['interval']+'). In settled evidence, '+side+' readings than expected suggested "'+c+
           '". This can be spurious.')


def plan(t,item):
    problem=SPEC[t]['question']
    hint=item['title']
    look='Forecast problem: '+problem+'\nThere is a historical archive entry called "'+hint+'". '
    aim=('Generate an effective query about this topic, using words you expect from its publisher. '
         'You have just one request. Do not predict the answer.')
    return dict(write=look+aim+VETO+FINISH,
            informed=look+'After comparing past forecasts with outcomes: '+clue(t,item)+' '+aim+VETO+FINISH)


def broad(t,briefs,i,j):
    names=SPEC[t]['classes']
    begin=('Forecast: '+SPEC[t]['question']+'\nPresent lead: "'+names[i]+'". Alternative: "'+names[j]+
           '". Pick the most useful news or public development to look up before forecasting. '
           'Your findings must be available before the forecast. ')
    items=sorted(briefs,key=lambda x:-x['fit'])
    memory='\n'.join(clue(t,r)for r in items)
    directive=('Look for a mechanism that might overturn the lead or rule out a mistake. You may ask about '
             'any subject, including ones never seen here. You need not use the suggestions.')
    return dict(unrestricted=begin+directive+VETO+FINISH,
             trained=begin+'\nClues from settled forecast mistakes:\n'+memory+'\n'+directive+VETO+FINISH)


def inventory(t,s):
    items=topics(t,s)
    condition={str(i):plan(t,d)for i,d in enumerate(items)}
    groups=permutations(range(len(SPEC[t]['classes'])),2)
    for i,j in groups:condition[str(i)+'v'+str(j)]=broad(t,items,i,j)
    return condition


def letters(d):
    subject=d['title']
    issuer=d['group'].split(' | ')[-1]
    return dict(catalogue=subject,technical=issuer+' '+subject,
          specific=issuer+' '+subject+' '+d['observation']+' '+d['interval'])


def stamp(s):return AREA/s/'proposals.json'


def config(s):
    return dict(code=sha(Path(__file__)),task=s,source=sha(learn(s)),revision=REVISION,seed=SEED,
          system=digest(SYSTEM),tokens=LIMIT,temperature=0.,top_p=1.,decoder=sha(Path(w.__file__)),
          generator=sha(Path(value_tracks.__file__)))


def request(index):
    jobs={}
    def queue(text):
        k=Model.key(text,0)
        assert jobs.setdefault(k,(text,0))==(text,0)
        return k
    mapping={t:{idx:{v:queue(q)for v,q in work.items()}for idx,work in selections.items()}
                for t,selections in index.items()}
    return jobs,mapping


def write(dest,spec,index,physical):
    start=monotonic()
    work,keys=request(index)
    if dest.is_file():
        assert read(dest)['spec']==spec and read(dest)['mapping']==keys
        return
    assert not (OUT/'frozen.json').exists()
    print(utc(),dest.name,len(work),'distinct prompts')
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    with ExitStack()as stack:
        writer=stack.enter_context((ARCHIVE/'active.lock').open('a+'))
        flock(writer,LOCK_EX|LOCK_NB)
        done={}
        if CACHE.exists():
            with sqlite3.connect(f'file:{CACHE}?mode=ro',uri=True)as old:
                done={key:json.loads(reply)for key,reply in old.execute('SELECT key,result FROM replies WHERE mode=0')
                        if key in work}
        device={'cached':True}
        if len(done)<len(work):
            if physical is None:return
            # Physical 0/1 correspond to logical 2/3. The child verifies the RTX 3090 model and UUID.
            hardware(physical)
            engine=Model(CACHE,physical)
            stack.callback(engine.close)
            done=dict(engine.run('request',list(work.values())))
            device=engine.device
        assert set(done)==set(work)
        clean_={k:w.decode(text)for k,text in done.items()}
        counts=dict(Counter(x[0]for x in clean_.values()))
        print(utc(),counts)
        publish(dest,dict(spec=spec,mapping=keys,results=done,checked=clean_,identity=digest(clean_),
              device=device,counts=counts,saved_utc=utc(),seconds=monotonic()-start))


@lru_cache(3)
def decoded(s):
    content=read(stamp(s))
    jobs,mapping=request({t:inventory(t,s)for t in TASKS})
    assert content['spec']==config(s)and content['mapping']==mapping and set(jobs)==set(content['checked'])
    assert digest(content['checked'])==content['identity']
    for k,raw in content['results'].items():assert tuple(content['checked'][k])==w.decode(raw)
    return {t:{j:{tag:tuple(content['checked'][k])for tag,k in d.items()}for j,d in items.items()}
            for t,items in mapping.items()}


def submit(s,physical):
    write(stamp(s),config(s),{t:inventory(t,s)for t in TASKS},physical)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    p.add_argument('--physical',type=int,choices=(0,1))
    args=p.parse_args()
    submit(args.stage,args.physical)
