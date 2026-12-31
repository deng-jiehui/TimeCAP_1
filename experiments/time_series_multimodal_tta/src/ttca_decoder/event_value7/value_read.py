"""One shared report interpreter. Read each distinct prompt exactly once across search policies."""
from value_data import (OUT,CACHE,PARTS,read,sha,publish,digest,utc,Path,old,np,SEED,monotonic,
                        ArgumentParser,lru_cache,Counter)
from value_archive import archive,admit
from value_retrieve import output,records
from replay_data import (Model,hardware,ready,flock,LOCK_EX,LOCK_NB,LIMIT,REVISION,SYSTEM)
import replay_read as reader
from replay_read import add_neutral,question,change,TEXT,TITLE

EVIDENCE=OUT/'evidence'
PREVIOUS=[old.OUT/'evidence'/(k+'.json')for k in old.PARTS]+[old.OUT/'generation/reading.json']


def path(stage):return EVIDENCE/(stage+'.json')


def spec(stage,lookup=None):
    return dict(lookup=sha(lookup or output(stage)),reader=sha(Path(reader.__file__)),model=REVISION,
                script=sha(Path(__file__)),seed=SEED,system=digest(SYSTEM),max_tokens=LIMIT,
                temperature=0,top_p=1,choices='classes and insufficient',
                header='availability, issuer, headline only',previous=[sha(p)for p in PREVIOUS])


def past(existing=()):
    seen={};differences=[]
    for p in [*PREVIOUS,*existing]:
        payload=read(p)
        for h,x in payload['raw'].items():
            prior=seen.setdefault(h,x)
            if prior!=x:differences.append(float(np.max(abs(np.asarray(x)-prior))))
    return seen,dict(duplicates_differ=len(differences),largest=max(differences,default=0.))


def requests(stage,items):
    db=archive()
    jobs={}
    mapping=[]
    for entry in items:
        uid=entry['id']
        r=db['views'][uid]
        assert r['part']==stage
        keys={}
        for label,d in entry['hits'].items():
            keys[label]={}
            if not d['article']:continue
            doc=db['docs'][d['article']]
            assert d['article'] in r['items'] and admit(r,doc)
            for field in (TEXT,TITLE):
                job=question(r,doc,d['passage'],field)
                k=Model.key(*job)
                assert jobs.setdefault(k,job)==job
                keys[label][field]=k
        mapping.append(dict(id=uid,keys=keys))
    return jobs,mapping


def read_all(stage,physical,inspect,dest,contract,items,extra=()):
    if ready(dest,contract):
        print('verified',dest.name)
        return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    prior,audit=past(extra)
    jobs,mapping=requests(stage,items)
    previous={h:prior[h]for h in jobs if h in prior}
    todo=[x for h,x in jobs.items() if h not in previous]
    print(utc(),stage,len(mapping),'rows',len(jobs),'unique',len(previous),'cached',len(todo),'missing')
    if inspect:return
    device=None
    result=[]
    if todo:
        assert physical in (0,1)
        # Physical 0/1 map to logical 2/3. Model verifies the visible device name and UUID.
        hardware(physical)
        llm=Model(CACHE/('read_'+stage+'.sqlite'),physical)
        try:
            device=llm.device
            add_neutral(llm)
            result=llm.run(stage+' read',todo)
        finally:
            llm.close()
    assert [k for k,_ in result]==[Model.key(*j) for j in todo]
    raw={**previous,**dict(result)}
    assert set(raw)==set(jobs)
    for k,x in raw.items():
        assert len(x)==jobs[k][1] and np.isfinite(x).all() and min(x)>=0 and abs(sum(x)-1.)<1.e-9
    publish(dest,dict(spec=contract,rows=mapping,raw=raw,digest=digest([mapping,raw]),audit=audit,
          utc=utc(),seconds=monotonic()-start,n=len(mapping),reused=len(previous),new=len(todo),gpu=device))
    print(utc(),stage,'complete',len(raw),audit)


@lru_cache(None)
def evidence(stage):
    p=path(stage)
    assert ready(p,spec(stage))
    a=read(p)
    assert a['digest']==digest([a['rows'],a['raw']])
    return a


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PARTS)
    p.add_argument('--physical',type=int,choices=(0,1))
    p.add_argument('--inspect',action='store_true')
    opt=p.parse_args()
    with (CACHE/('read_'+opt.stage+'.lock')).open('a+') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        read_all(opt.stage,opt.physical,opt.inspect,path(opt.stage),spec(opt.stage),records(opt.stage))
