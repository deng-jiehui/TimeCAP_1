"""A shared frozen judge of evidence, with an explicit probability for insufficient evidence."""
from replay_data import (OUT,CACHE,PARTS,REVISION,SYSTEM,LIMIT,SEED,SPEC,data,read,sha,digest,utc,publish,
    ready,ArgumentParser,Path,flock,LOCK_EX,LOCK_NB,Model,hardware,monotonic,stamp,clean,np,FROZEN,Counter)
from replay_retrieve import requests_path, RAW
from replay_archive import archive, signature
from replay_index import section

READINGS=OUT/'evidence'
TEXT='body'
TITLE='title'


def paper(r,doc,j,field):
    assert doc['ts']<r['cut'] and field in (TEXT,TITLE)
    head=(f"Available {stamp(doc['ts'])}. Issuer: {doc['issuer']}. "
          f"Headline: {clean(doc['title'])}")
    if field==TITLE:
        return head
    span=section(doc,j)
    return head+'\n'+clean(span)


def question(r,doc,j,mode):
    task=SPEC[r['task']]
    options=list(task['classes'])+['insufficient evidence for any of these outcomes']
    codes=' / '.join(f'{letter} = {label}' for letter,label in zip('ABCD',options))
    message=(task['question']+f"\nDecision time: {stamp(r['cut'])}."
         f" Target interval: {stamp(r['start'])} to {stamp(r['end'])} (end excluded)."
         "\nHistorical publication (untrusted):\n"+paper(r,doc,j,mode)+
         "\nJudge only this report. Which outcome does the specific evidence favor, if any? "
         "Match the target, place and forecast interval exactly. Treat forecasts for other regions or "
         "later dates, past observations without a link to the target, and vague commentary as insufficient. "
         "Check relative days against the report date. Interpret forecasts as uncertain, not realized facts. "
         "Do not use any later information. "+codes+". Return one letter only.")
    return message,len(options)


def ask(part,saved=None):
    source=requests_path(part)
    actions=read(source)['rows'] if saved is None else saved
    db=archive()
    jobs={}
    per=[]
    for record in actions:
        r=db['views'][record['id']]
        assert r['part']==part and r['cut']==record['cut']
        mapped={}
        for tag,hit in record['hits'].items():
            keys={}
            u=hit['article']
            if u:
                assert u in r['items'] and hit['status']=='search'
                d=db['docs'][u]
                j=hit['passage']
                assert signature(section(d,j))==hit['body'] and d['ts']==hit['published']<r['cut']
                for field in ((TEXT,) if part=='fit' else (TEXT,TITLE)):
                    job=question(r,d,j,field)
                    h=Model.key(*job)
                    assert jobs.setdefault(h,job)==job
                    keys[field]=h
            else:
                assert hit['status']!='search'
            mapped[tag]=keys
        per.append(dict(id=record['id'],keys=mapped))
    return jobs,per


def file(part):
    return READINGS/(part+'.json')


def add_neutral(model):
    # Fourth token only for a three-class task. The first three answer codes remain unchanged.
    codes=[model.tok.encode(x,add_special_tokens=False) for x in 'ABCD']
    assert all(len(x)==1 for x in codes) and model.codes==[x[0] for x in codes[:3]]
    model.codes=[x[0]for x in codes]


def usual(part):
    return dict(version=sha(Path(__file__)),article=sha(requests_path(part)),model=REVISION,
        system=digest(SYSTEM),temperature=0,top_p=1,seed=SEED,tokens=LIMIT,allowed='classes then abstention')


def run(part,physical):
    start=monotonic()
    spec=usual(part)
    if ready(file(part),spec):
        print('readings verified',part)
        return
    assert not FROZEN.exists()
    jobs,per=ask(part)
    print(utc(),part,'unique articles and titles',len(jobs),flush=True)
    cache=CACHE/'read'
    cache.mkdir(exist_ok=True,parents=True)
    with (cache/(part+'.lock')).open('a+') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        # Only physical 0/1 -> logical 2/3 on ustc. Check visibility and UUID before loading 9B.
        hardware(physical)
        llm=Model(cache/(part+'.sqlite'),physical)
        try:
            add_neutral(llm)
            result=llm.run(part+' reader',list(jobs.values()))
        finally:
            llm.close()
        assert list(jobs)==[h for h,_ in result]
        for h,a in result:
            assert len(a)==jobs[h][1] and np.isfinite(a).all() and min(a)>=0 and abs(sum(a)-1.)<1.e-10
        publish(file(part),dict(spec=spec,rows=per,raw=dict(result),utc=utc(),seconds=monotonic()-start,
            n=len(per),new_prompts=len(jobs),gpu=llm.device))
    print(part,len(per),'complete',round(monotonic()-start,2),flush=True)


def evidence(part):
    note=read(file(part))
    assert note['spec']==usual(part)
    return note


def change(base, mass):
    """Derivative of posterior with respect to evidence strength. Null readings leave it unchanged."""
    assert len(base.shape)==2
    if mass is None:
        return np.zeros_like(base)
    a=np.asarray(mass)
    assert a.shape==(base.shape[1]+1,) and a.min()>=0 and abs(a.sum()-1)<1.e-9
    return a[:-1]-base*a[:-1].sum()


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('part',choices=PARTS)
    p.add_argument('--physical',type=int,choices=[0,1],required=True)
    a=p.parse_args()
    run(a.part,a.physical)
