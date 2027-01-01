"""Compare a language model's mechanism check with the statistical screen that proposed the questions."""
from value_findings import (SEED,SEEDS,TASKS,DEPLOY,BASE,Path,sha,decode,canonical,fpath,read,table,Counter,
    digest,publish,monotonic,utc,ArgumentParser,SPEC,np,NUMERIC,LEXICAL,PLANNED,VIEWS,lru_cache,OUT)
from value_predicates import rules
from value_seek import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,clean,
          write,request,w,VETO,FINISH)
from value_data import CACHE
import value_findings,value_seek

ROOT=BASE/'editor'
PROMPTS=CACHE/'schedules/verification'
COUNT=16
ORIENTATIONS=('ordinary','reverse')
GENERATION=('open','diagnosed')


def nominate(defs,model):
    best=[]
    for kind in VIEWS:
        candidates=[i for i,r in enumerate(defs)if r[0]==kind and model['strength'][i]>0.]
        candidates.sort(key=lambda i:-model['strength'][i])
        distinct=set()
        for i in candidates:
            code=tuple(defs[i][:4])
            if code in distinct:continue
            distinct.add(code)
            best.append(i)
            if len(distinct)>=COUNT:break
    return best


@lru_cache(14)
def proposals(t,s):
    defs=rules(t)
    learned=decode(t,s,'screened')
    selected=nominate(defs,learned)
    found=[]
    for j in selected:
        shift=learned['raw'][j]
        names=SPEC[t]['classes']
        plus,minus=names[np.argmax(shift)],names[np.argmin(shift)]
        found.append(dict(j=j,event=canonical(defs[j]),pro=plus,con=minus,
                count=int(learned['amount'][j]),score=float(learned['strength'][j])))
    return found


def examine(t,item,order):
    claims=['There is a direct mechanism with this direction.',
             'There is a mechanism but the direction is opposite.']
    if order=='reverse':claims.reverse()
    return ('Problem: '+SPEC[t]['question']+'\nA search policy proposes checking this condition: '+
       clean(item['event'])+'. It would raise the odds of "'+item['pro']+'" relative to "'+item['con']+
       '". Evaluate the mechanism independently. It came from mining many historical patterns. '
       'The effect must be plausible for this exact horizon and target. The condition can be true or false. '
       'An incidental phrase, wrong market, unrelated region, or arbitrary keyword is not enough. '
       'Consider what the bulletin really measures. Classify this proposed relationship. '
       'A: '+claims[0]+' B: '+claims[1]+' C: No clear link or direction, do not use. '
       'Give one letter, A, B or C.')


def classification(s):
    kind={};queue={}
    for t in TASKS:
        kind[t]={}
        for row in proposals(t,s):
            labels=[]
            for o in ORIENTATIONS:
                prompt=examine(t,row,o)
                code=Model.key(prompt,3)
                assert queue.setdefault(code,(prompt,3))==(prompt,3)
                labels.append(code)
            kind[t][str(row['j'])]=labels
    return queue,kind


def config(s):
    return dict(program=sha(Path(__file__)),parent=sha(Path(value_findings.__file__)),stage=s,
        scores=[sha(fpath(t,s))for t in TASKS],seed=SEED,count=COUNT,version=REVISION,system=SYSTEM,
        temperature=0.,top_p=1.,limit=LIMIT)


def file(s):return ROOT/s/'examine.json'


def questions(s):return ROOT/s/'rewrite.json'


def judge(s,physical):
    start=monotonic()
    cfg=config(s);note=file(s)
    work,index=classification(s)
    if note.exists():
        assert read(note)['spec']==cfg and read(note)['map']==index
        return
    assert not (OUT/'frozen.json').exists()
    PROMPTS.mkdir(exist_ok=True,parents=True)
    with ExitStack()as stack:
        lock=stack.enter_context((PROMPTS/'read.lock').open('a+'))
        flock(lock,LOCK_EX|LOCK_NB)
        # On ustc physical 0 or 1 is logical 2 or 3. Check 3090 type and UUID before allocation.
        hardware(physical)
        engine=Model(PROMPTS/'claims.sqlite',physical)
        stack.callback(engine.close)
        results=dict(engine.run('mechanism',list(work.values())))
        assert set(results)==set(work)
        publish(note,dict(spec=cfg,results=results,map=index,model=engine.device,identity=digest(results),
                         utc=utc(),seconds=monotonic()-start))
    print(utc(),len(results),'mechanism judgments')


@lru_cache(3)
def judgments(s):
    note=read(file(s))
    work,index=classification(s)
    assert note['spec']==config(s)and note['map']==index and set(note['results'])==set(work)
    assert digest(note['results'])==note['identity']
    data={}
    for t,items in index.items():
        data[t]={}
        for idx,(a,b)in items.items():
            p,q=np.array(note['results'][a]),np.array(note['results'][b])[[1,0,2]]
            assert p.shape==q.shape==(3,) and np.allclose([p.sum(),q.sum()],1.)
            avg=.5*(p+q)
            data[t][int(idx)]=dict(mutual=bool(p.argmax()==q.argmax()==0),accept=bool(avg.argmax()==0),
                          judged=avg.tolist(),one=p.tolist(),other=q.tolist())
    return data


def revise(t,s):
    examples=proposals(t,s)
    scores=judgments(s)[t]
    jobs={}
    for row in examples:
        j=row['j']
        if not scores[j]['accept']:continue
        problem='Forecasting problem: '+SPEC[t]['question']+'\nA searchable observation: '+clean(row['event'])+'. '
        memory=('This condition occurred '+str(row['count'])+' times in the historical rollouts. '
             'The observed association suggests "'+row['pro']+'" over "'+row['con']+'". ')
        task=('Write a query to independently check the event. Use the publisher and its terminology when useful. '
             'Rely on the archive to check publication dates and exact numerical conditions. ')
        jobs[str(j)]={'open':problem+task+VETO+FINISH,'diagnosed':problem+memory+task+VETO+FINISH}
    return jobs


def recipe(s):
    return dict(spec=config(s),checks=sha(file(s)),model=sha(Path(value_seek.__file__)))


def submit(s,physical):
    write(questions(s),recipe(s),{t:revise(t,s)for t in TASKS},physical)


@lru_cache(3)
def edited(s):
    d=read(questions(s))
    work,index=request({t:revise(t,s)for t in TASKS})
    assert d['spec']==recipe(s) and d['mapping']==index and set(d['checked'])==set(work)
    assert digest(d['checked'])==d['identity']
    for k,r in d['results'].items():assert w.decode(r)==tuple(d['checked'][k])
    return {t:{int(i):{tag:tuple(d['checked'][k])for tag,k in r.items()}for i,r in rows.items()}
             for t,rows in index.items()}


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    p.add_argument('mode',choices=('judge','query'))
    p.add_argument('--physical',type=int,required=True,choices=(0,1))
    arg=p.parse_args()
    (judge if arg.mode=='judge'else submit)(arg.stage,arg.physical)
