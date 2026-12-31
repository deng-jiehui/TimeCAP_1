"""Subject relevance and query prototypes inferred by 9B without access to rewards or present documents."""
from value_consequence import (HOME,TASKS,SEED,SEEDS,SPEC,Path,OUT,SETUP,read,sha,digest,publish,np,
      ArgumentParser,Counter,ledger,library,utc,monotonic,lru_cache,history,limit,require)
from value_data import CACHE
from value_writer import w
from replay_data import Model,hardware,ready,flock,LOCK_EX,LOCK_NB,LIMIT,REVISION,SYSTEM
from contextlib import ExitStack
import value_consequence

PERSIST=CACHE/'relation'
TARGET=HOME/'mechanisms.json'


def frozen():
    return dict(code=sha(Path(__file__)),source=sha(SETUP),instrument=sha(Path(value_consequence.__file__)),
        verified=require(),model=REVISION,system=digest(SYSTEM),tokens=LIMIT,temperature=0.,top_p=1.,seed=SEED)


def prompts(question,description):
    relevance=('A. There is a specific direct mechanism or a measurement of the same phenomenon, '
             'with potential to inform this target at the stated horizon.')
    irrelevant=('B. Different subject or place, a generic link or a remote correlation only. '
               'Do not use it to predict this target.')
    origin=('Question: '+question+'\nOne previously seen publication series: '+description+'.\n')
    for a,b in ((relevance,irrelevant),('A'+irrelevant[1:],'B'+relevance[1:])):
        yield origin+'Even if an apparent historical correlation exists, is the series conceptually relevant? '+a+' '+b+' Return only A or B.',2
    yield origin+('Write the most precise single search query for an observation in this series that would '
             'test a plausible answer to the question. Include the publication or place and the exact measurable '
             'phenomenon. Use ordinary search words. No date, numeric value, explanation, or outcome. '
             'If the connection is implausible, write STOP.'),0


def plan():
    rows=[];queue={}
    for t in TASKS:
        for src in sorted(ledger(t,'fit')):
            r=history(t,'cal',src)
            if r is None:continue
            u=library()['facts'][r['doc'][-1]]
            assert u['when']<r['end'][-1]<limit(t,'cal')
            # No numeric observations or realized reward are part of this prompt.
            field=', '.join(sorted(u['fields'])[:12])
            s=' '.join((u['name'],u['issuer'],field))
            ids=[]
            for text,n in prompts(SPEC[t]['question'],s):
                key=Model.key(text,n)
                ids.append(key)
                assert queue.setdefault(key,(text,n))==(text,n)
            rows.append(dict(task=t,source=src,description=s,title=u['name'],until=int(r['end'][-1]),keys=ids))
    return rows,queue


def results(rows,answers):
    for r in rows:
        one,two,term=(answers[k]for k in r['keys'])
        assert abs(sum(one)-1.)<1.e-5 and abs(sum(two)-1.)<1.e-5
        status,query=w.decode(term)
        # Require agreement under reversal of the two answer labels.
        r.update(positive=float(one[0]),reverse=float(two[1]),admit=one[0]>.5 and two[1]>.5,
                 status=status,query=query,generated=term)
    return rows


def run(physical):
    tick=monotonic()
    cfg=frozen()
    if ready(TARGET,cfg):return
    assert not (OUT/'frozen.json').exists()
    rows,queue=plan()
    print(utc(),len(queue),'unlabeled antecedent prompts')
    if physical is None:return
    PERSIST.mkdir(parents=True,exist_ok=True)
    with ExitStack()as stack:
        lock=stack.enter_context((PERSIST/'prompts.lock').open('a+'))
        flock(lock,LOCK_EX|LOCK_NB)
        if ready(TARGET,cfg):return
        # Physical 0/1 must be exposed as logical 2/3 respectively before model loading.
        hardware(physical)
        model=Model(PERSIST/'premises.sqlite',physical)
        stack.callback(model.close)
        responses={}
        for mode in [2,0]:
            tasks=[v for k,v in queue.items()if v[1]==mode]
            responses.update(model.run('relevance '+str(mode),tasks))
        assert set(queue)==set(responses)
        rows=results(rows,responses)
        for t in TASKS:print(t,[r['source']for r in rows if r['task']==t and r['admit']])
        publish(TARGET,dict(spec=cfg,rows=rows,digest=digest(rows),gpu=model.device,
                     counts=dict(Counter(r['status']for r in rows)),utc=utc(),seconds=monotonic()-tick))


@lru_cache(None)
def premises(t):
    book=read(TARGET)
    assert frozen()==book['spec']and digest(book['rows'])==book['digest']
    return {r['source']:r for r in book['rows']if r['task']==t}


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--physical',type=int,choices=(0,1))
    run(parser.parse_args().physical)
