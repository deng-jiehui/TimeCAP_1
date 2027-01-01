"""Ask what observation could distinguish a particular set of answers. No present index or label is visible."""
from value_twins import (directory,load,TASKS,limit,before,batch,Path,sha,read,digest,SEED,SEEDS,FOLDER,OUT,BASE,
      PARTS,monotonic,publish,Counter,utc,ArgumentParser,SPEC,lru_cache,defaultdict,COMPLETE)
from value_data import CACHE,SETUP
from contextlib import ExitStack
from value_writer import w,hardware,Model,flock,LOCK_EX,LOCK_NB,LIMIT,REVISION,SYSTEM,ready
from replay_data import clean
import value_twins
import re

AREA=FOLDER/'contests'
LOCKED=AREA/'first.json'
DIR=CACHE/'contest'
WRITES=('ask','probe')
INFER=('direct','reversed')
TAG=INFER+WRITES
LIMITED=28


def alternatives(names):
    if len(names)==2:return (1,)
    return tuple(range(len(names)))


def fieldnames(rows):
    """Describe the prior schema without selected values, current availability or temporal labels."""
    omit=r'(?: average \d+-\d+| max(?:imum)?| min(?:imum)?| stated| mean| last| first| change| avg| stdev| mentions)$'
    names=Counter()
    for d in rows:
        names.update(set(re.sub(omit,'',k)for k in d['fields']))
    return ', '.join(sorted(names,key=lambda k:(-names[k],k))[:LIMITED])[:640]


def cards(t):
    book=directory()['facts']
    z=batch(t,'fit')
    at=limit(t,'fit')
    for kind,cases in sorted(load(t,'fit').items()):
        early=[(i,ref)for i,ref in cases if z['end'][i]<at]
        if len({i for i,key in early})<value_twins.MIN:continue
        ds=[book[ref]for i,ref in early]
        assert max(d['time']for d in ds)<at
        names=Counter((d['title'],d['issuer'])for d in ds)
        title,issuer=sorted(names,key=lambda k:(-names[k],k))[0]
        # Remove dated suffixes, even when the source has only one publication.
        title=re.sub(r',? week ending \d{4}-\d\d-\d\d','',title)
        title=re.sub(r'\b\d{4}-\d\d-\d\d\b','',title)
        yield dict(task=t,kind=kind,title=clean(title),issuer=issuer,
              fields=fieldnames(ds),cut=int(at),until=max(int(z['end'][i])for i,key in early),
              history=digest([key for i,key in early]))


def contrast(d):
    yes=SPEC[d['task']]['classes'][d['focus']]
    no=' or '.join(v for i,v in enumerate(SPEC[d['task']]['classes'])if i!=d['focus'])
    return '“'+yes+'” versus “'+no+'”'


def prompt(d):
    origin=('Forecast: '+SPEC[d['task']]['question']+'\nDecision to check: '+contrast(d)+'.\n'
         'One family of publications seen in a past archive: '+d['title']+'. Publisher: '+d['issuer']+
         '. Examples of fields: '+d['fields']+'.\n')
    direct='A measurement could distinguish these groups, even if it cannot resolve every outcome.'
    proxy='Wrong context, weak or remote link. Unlikely to distinguish these groups.'
    for good,bad in ((direct,proxy),(proxy,direct)):
        yield origin+('Judge the prediction mechanism at this horizon without assuming any historical correlation. '
          'Allow for both direction and magnitude. A. '+good+' B. '+bad+' Choose A or B only.'),2
    ending=(' Return only one English search phrase of 5 to 18 words. No value guesses, dates, '
           'commands, quotes, links or explanations. If implausible, return STOP.')
    yield origin+('Write an archive search for a contemporaneous measurement that would distinguish these outcomes. '
                  'Use specific terms from the actual publication to obtain the right passage.'+ending),0
    yield origin+('You need independent evidence before changing a prediction. Formulate a search in your own words '
                 'for the precise observable that would test the distinction. Include the named entity or place and '
                 'the phenomenon. You can follow a more informative line of inquiry.'+ending),0


def plan():
    records=[];requests={}
    for t in TASKS:
        for card in cards(t):
            for focus in alternatives(SPEC[t]['classes']):
                d=dict(card,focus=focus)
                keys={}
                for k,job in zip(TAG,prompt(d),strict=True):
                    key=Model.key(*job)
                    assert requests.setdefault(key,job)==job
                    keys[k]=key
                records.append(dict(d,keys=keys))
    return records,requests


def settings():
    return dict(seed=SEED,temperature=0.,top_p=1.,n=LIMIT,model=REVISION,system=digest(SYSTEM),
         proposals=sha(Path(__file__)),upstream=sha(Path(value_twins.__file__)),claims=sha(COMPLETE),
         forecast=sha(SETUP),decoder=sha(Path(w.__file__)))


def run(physical):
    tic=monotonic()
    spec=settings()
    if ready(LOCKED,spec):return
    assert not (OUT/'frozen.json').exists()
    rows,queue=plan()
    print(utc(),'antecedent cards',len(rows),'prompts',len(queue))
    if physical is None:return
    DIR.mkdir(parents=True,exist_ok=True)
    with ExitStack()as stack:
        lock=stack.enter_context((DIR/'generate.lock').open('a+'))
        flock(lock,LOCK_EX|LOCK_NB)
        if ready(LOCKED,spec):return
        # Only physical RTX 3090 0/1 via logical device 2/3 on ustc. Verify the card before loading weights.
        hardware(physical)
        model=Model(DIR/'prompts.sqlite',physical)
        stack.callback(model.close)
        response={}
        for n in (2,0):
            tasks=[job for job in queue.values()if job[1]==n]
            response.update(model.run('prior topics '+str(n),tasks))
        assert set(response)==set(queue)
        for d in rows:
            scored={k:response[h]for k,h in d['keys'].items()}
            agreement=float(min(scored['direct'][0],scored['reversed'][1]))
            d.update(scores=scored,score=agreement,admit=agreement>.5,
               queries={k:w.decode(scored[k])for k in WRITES})
        counts=Counter(q[0]for d in rows for q in d['queries'].values())
        for t in TASKS:
            print(t,[(d['kind'],d['focus'])for d in rows if d['task']==t and d['admit']])
        publish(LOCKED,dict(spec=spec,rows=rows,device=model.device,seconds=monotonic()-tic,
                  digest=digest(rows),counts=dict(counts),utc=utc()))


@lru_cache(7)
def candidates(t):
    result=read(LOCKED)
    assert result['spec']==settings() and result['digest']==digest(result['rows'])
    chosen=[d for d in result['rows']if d['task']==t]
    assert all(d['until']<d['cut']==limit(t,'fit') for d in chosen)
    return chosen


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--physical',type=int,choices=(0,1))
    run(p.parse_args().physical)
