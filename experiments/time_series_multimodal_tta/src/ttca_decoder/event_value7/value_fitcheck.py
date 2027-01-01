"""Test whether a candidate can answer what was actually asked. Only the title, never the report."""
from value_manual import (TASKS,ATTR,SEED,SEEDS,SPEC,PHASES,Path,read,digest,sha,ROOT,np,Counter,
        ArgumentParser,monotonic,utc,practices,state,current,responses,answers,cfg,table,publish,lru_cache,
        aliases,compare,stamp)
from value_data import CACHE,OUT
from value_rehearse import regular
from value_seek import REVISION,SYSTEM,LIMIT,Model,hardware,flock,LOCK_EX,LOCK_NB,ExitStack
from contextlib import closing
import json,sqlite3,value_seek,value_manual

PERSIST=CACHE/'relevance'
MODES=('target',*ATTR)


def check_text(t,phrase,title):
    if phrase is None:
        return ('Is this public item a plausible extra predictor for the question, independent of routine data? '
             'Question: '+SPEC[t]['question']+'\nAlready used: '+', '.join(regular(t))+'.\nItem: '+title),[
             'Relevant, nonredundant lead.','Tangential or already available.','Unrelated.']
    return ('Check a search result. Does this archived publication actually supply the requested kind of data? '
          'Do not treat a different instrument, location, or observation method as a match just because it is '
          'correlated. Reporting at a station in the specified city counts as local. '
          'Never assume the presence of fields not indicated in the description.\nSearch: '+phrase+
          '\nRecord: '+title),['Match.','Related but different evidence.','Unrelated.']


def prompts(problem,labels):
    # Put each answer in each position once. Undo the permutation before making any decision.
    assert len(labels)==3
    for k in range(len(labels)):
        options=labels[k:]+labels[:k]
        yield problem+'\n'+' '.join(a+'. '+b for a,b in zip('ABC',options))+' Reply only A, B, or C.'


def index(s):
    todo={};matrix={}
    def queue(t,phrase,title):
        h=[]
        for q in prompts(*check_text(t,phrase,title)):
            k=Model.key(q,3)
            assert todo.setdefault(k,(q,3))==(q,3)
            h.append(k)
        return h
    for t in TASKS:
        titles=aliases(t,s)
        matrix[t]=dict(catalogue={str(i):queue(t,None,title)for i,title in titles.items()},checks={})
        records=matrix[t]['checks']
        for mode in ATTR:
            result=compare(t,s)[mode]
            for text,j in zip(result['text'],result['index'],strict=True):
                if j<0:continue
                h=digest([str(text),int(j)])
                if h not in records:
                    records[h]=dict(query=str(text),index=int(j),answers=queue(t,text,titles[j]))
    return todo,matrix


def path(s):return ROOT/s/'compatibility.json'


def parameters(s):
    return dict(model=REVISION,seed=SEED,temperature=0.,top_p=1.,tokens=LIMIT,system=digest(SYSTEM),
          source=sha(stamp(s)),reader=sha(Path(value_seek.__file__)),retrieval=sha(Path(value_manual.__file__)),
          code=sha(Path(__file__)))


def run(path_,cfg_,jobs,details,physical=None):
    t0=monotonic()
    if path_.is_file():
        r=read(path_)
        assert r['spec']==cfg_ and r['details']==details and set(jobs)==set(r['results'])
        return
    assert not (OUT/'frozen.json').exists()
    PERSIST.mkdir(parents=True,exist_ok=True)
    db=PERSIST/'prior.sqlite'
    with ExitStack()as stack:
        guard=stack.enter_context((PERSIST/'writing.lock').open('a+'))
        flock(guard,LOCK_NB|LOCK_EX)
        old={}
        if db.is_file():
            with closing(sqlite3.connect(f'file:{db}?mode=ro',uri=True))as conn:
                old={k:json.loads(v)for k,v in conn.execute('select key,result from replies where mode=3')if k in jobs}
        device={'cached':True}
        print(utc(),'proposals',len(jobs),'new',len(jobs)-len(old))
        if len(old)!=len(jobs):
            if physical is None:return
            # Ustc maps physical RTX 3090 0->2 and 1->3. Loader checks the visible UUID before reading weights.
            hardware(physical)
            reader=Model(db,physical);stack.callback(reader.close)
            old=dict(reader.run('match',list(jobs.values())))
            device=reader.device
        assert set(old)==set(jobs)
        publish(path_,dict(spec=cfg_,details=details,results=old,checksum=digest(old),device=device,
                  utc=utc(),seconds=monotonic()-t0))


def average(answers):
    scores=np.stack([np.roll(p,k)for k,p in enumerate(answers)])
    np.testing.assert_allclose(scores.sum(1),1.,atol=1.e-5)
    p=scores.mean(0)
    return dict(yes=bool(p.argmax()==0),strict=bool(np.all(scores.argmax(1)==0)),p=float(p[0]),
                unrelated=bool(p.argmax()==2))


@lru_cache(2)
def results(s):
    r=read(path(s))
    jobs,matrix=index(s)
    assert r['spec']==parameters(s)and r['details']==matrix and r['checksum']==digest(r['results'])
    assert set(jobs)==set(r['results'])
    def avg(keys):return average([r['results'][k]for k in keys])
    return {t:dict(links={int(i):avg(keys)for i,keys in doc['catalogue'].items()},
               checks={k:avg(row['answers'])for k,row in doc['checks'].items()})for t,doc in matrix.items()}


def coverage(t,s,mode):
    f=results(s)[t]
    rows=compare(t,s)[mode]
    default={'yes':False,'strict':False,'p':0.,'unrelated':True}
    for text,j in zip(rows['text'],rows['index'],strict=True):
        if j<0:yield default
        else:yield f['checks'][digest([str(text),int(j)])]


def audit(s):
    record=[]
    for t in TASKS:
        for mode in ATTR:
            tests=list(coverage(t,s,mode))
            rows=compare(t,s)[mode]
            pairs={}
            for m,text,j in zip(tests,rows['text'],rows['index'],strict=True):
                pairs.setdefault((text,j),[]).append(m)
            for (txt,j),events in pairs.items():
                title=aliases(t,s).get(j,'')
                record.append(dict(task=t,method=mode,request=str(txt),article=title,n=len(events),**events[0]))
            print(t,mode,len(tests),sum(v['yes']for v in tests),sum(v['strict']for v in tests))
    dest=path(s).with_suffix('.csv')
    if not dest.exists():table(dest,record)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PHASES)
    p.add_argument('--physical',choices=[0,1],type=int)
    a=p.parse_args()
    run(path(a.stage),parameters(a.stage),*index(a.stage),a.physical)
    if path(a.stage).exists():audit(a.stage)
