"""Only read new prompt hashes for generated searches. Same eligibility, scoring, reader and prior."""
from replay_data import (CACHE,OUT,SEEDS,Path,Model,hardware,ready,sha,read,utc,publish,digest,np,monotonic,
    ArgumentParser,Counter,flock,LOCK_EX,LOCK_NB,data,each,TASKS,save_npz,table)
from write_direct import (S,EXTRA,QUERIES,EXTRA_FREEZE,ADDED,plan,merge)
from replay_archive import archive
from replay_index import BOOK,META,documents,query,check_vectors,ingest
from replay_retrieve import Retriever
from replay_read import (ask,TEXT,TITLE,evidence,file,add_neutral,change)
from replay_predict import decision,combine,strengths,STRENGTH,earlier,key

PATH=EXTRA/'hits.json'
RESPONSES=EXTRA/'reading.json'
MARK=META/'direct.json'
SOURCE=sha(Path(__file__))


def prompts():
    for row in read(QUERIES)['rows']:
        for item in row['questions']:
            if item['status']=='search':
                yield query(item['query'])


def retrieval():
    start=monotonic()
    cfg=dict(plan=plan(),groups=sha(QUERIES),index=sha(MARK),passages=sha(BOOK),code=SOURCE)
    if ready(PATH,cfg):
        return
    assert not EXTRA_FREEZE.exists()
    db=archive()
    vectors=check_vectors(documents(),BOOK)
    v=check_vectors(prompts(),MARK)
    for field in v.keys()&vectors.keys():
        np.testing.assert_array_equal(v[field],vectors[field])
    vectors.update(v)
    engine=Retriever(db['docs'],vectors)
    records=[]
    rows=read(QUERIES)['rows']
    for j,((t,i),row) in enumerate(zip(each(S),rows,strict=True)):
        r=db['views'][row['id']]
        assert r['part']==S and (t,i)==(r['task'],r['i'])
        args={str(b):(a['status'],a['query']) for b,a in enumerate(row['questions'])}
        assert len(args)==len(SEEDS)
        hits=engine.find(r,args)
        records.append(dict(id=row['id'],i=i,task=t,cut=r['cut'],hits=hits))
        if j%100==0:
            print(utc(),'direct lookups',j+1,'/',len(rows),flush=True)
    publish(PATH,dict(spec=cfg,rows=records,seconds=monotonic()-start,utc=utc()))


def judge(physical):
    start=monotonic()
    cfg=dict(search=sha(PATH),main=sha(file(S)),plan=plan(),code=SOURCE)
    if ready(RESPONSES,cfg):
        return
    assert not EXTRA_FREEZE.exists()
    lookup=read(PATH)
    assert lookup['spec']['index']==sha(MARK) and lookup['spec']['groups']==sha(QUERIES)
    jobs,rows=ask(S,lookup['rows'])
    cache=evidence(S)['raw']
    add=[v for h,v in jobs.items() if h not in cache]
    print(utc(),'direct unique',len(jobs),'reused',len(jobs)-len(add),'new',len(add),flush=True)
    raw={h:cache[h]for h in jobs if h in cache}
    gpu=None
    if add:
        # ustc physical RTX 3090 0/1 -> logical 2/3. Both the launcher and the shared model guard check the mapping.
        hardware(physical)
        llm=Model(CACHE/'direct'/'extra.sqlite',physical)
        try:
            add_neutral(llm)
            gpu=llm.device
            raw.update(llm.run('direct new evidence',add))
        finally:
            llm.close()
    assert set(raw)==set(jobs)
    for h,v in raw.items():
        assert len(v)==jobs[h][1] and abs(sum(v)-1.)<1.e-10 and min(v)>=0
    publish(RESPONSES,dict(spec=cfg,raw=raw,rows=rows,new=len(add),reused=len(jobs)-len(add),
             gpu=gpu,seconds=monotonic()-start,utc=utc()))


def freeze():
    start=monotonic()
    cfg=dict(program=SOURCE,plan=plan(),strength=sha(STRENGTH),reading=sha(RESPONSES),search=sha(PATH))
    if ready(EXTRA_FREEZE,cfg):
        return
    controlled=strengths()
    result=read(RESPONSES)
    assert result['spec']['search']==sha(PATH) and result['spec']['main']==sha(file(S))
    queries=read(QUERIES)['rows']
    hits=read(PATH)['rows']
    by_id={r['id']: (a,r,q) for a,r,q in zip(queries,hits,result['rows'],strict=True)}
    assert len(by_id)==1067
    files={}
    log=[]
    for t in TASKS:
        z=data(t,S)
        base=z['p']
        alpha=controlled[key(earlier(t,S,'calibrate'))]['alpha']['shared']
        strength=[alpha,alpha,.25]
        d=np.zeros((len(ADDED),*base.shape))
        meta={name:np.full(d.shape[:-1],'',dtype='<U64')for name in ('article','hash','request','status','key')}
        for i,uid in enumerate(z['ids']):
            action,r,mapping=by_id[uid]
            assert uid==action['id']==r['id']==mapping['id']
            for b,q in enumerate(action['questions']):
                g=str(b)
                h=r['hits'][g]
                assert q['cut']==z['times'][i]==r['cut'] and h['published']<q['cut']
                for a,field in enumerate([TEXT,TITLE,TEXT]):
                    code=mapping['keys'][g].get(field)
                    assert bool(code)==bool(h['article'])
                    meta['status'][a,b,i]=h['status']
                    meta['request'][a,b,i]='generate'
                    if code:
                        d[a,b,i]=change(base[:,i],result['raw'][code])[b]
                        meta['key'][a,b,i]=code
                        meta['article'][a,b,i]=h['article']
                        meta['hash'][a,b,i]=h['body']
        p=combine(base,d,strength)
        pred=decision(z,p)
        assert not np.any((p-base)[meta['article']==''])
        for j,arm in enumerate(ADDED):
            cnt=Counter(meta['status'][j].ravel())
            log.append(dict(task=t,arm=arm,alpha=strength[j],assigned=int(pred[j].size),reads=cnt['search'],
                       invalid=cnt['invalid'],stops=cnt['stop'],empty=cnt['empty'],missing=0,
                       unchanged=int((p[j]==base).all(-1).sum()),changed=int((pred[j]!=z['pred']).sum())))
        files[t]=save_npz(EXTRA/'forecasts'/(t+'.npz'),arms=ADDED,seeds=SEEDS,weights=strength,
            p=p,pred=pred,ids=z['ids'],times=z['times'],end=z['end'],dates=z['dates'],**meta)
    h=table(EXTRA/'audit.csv',log)
    publish(EXTRA_FREEZE,dict(spec=cfg,files=files,audit=h,utc=utc(),seconds=monotonic()-start,test=False))
    print('direct generation frozen',sha(EXTRA_FREEZE),flush=True)


if __name__=='__main__':
    c=ArgumentParser()
    c.add_argument('action',choices=['embed','search','read','freeze'])
    c.add_argument('--physical',type=int,choices=[0,1])
    a=c.parse_args()
    with (EXTRA/'execution.lock').open('a+') as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        if a.action in ('embed','read'):
            assert a.physical in (0,1)
        if a.action=='embed':
            merge()
            ingest('direct',prompts(),a.physical,sha(QUERIES))
        elif a.action=='search':
            retrieval()
        elif a.action=='read':
            judge(a.physical)
        else:
            freeze()
