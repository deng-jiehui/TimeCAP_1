"""Replay all precommitted queries on one archive. A hit for a different question is not visible to the policy."""
from value_pairsearch import (BASE,PLAN,PARTS,TASKS,OUT,CACHE,Path,sha,read,digest,publish,table,SEED,
         np,monotonic,utc,Counter,defaultdict,lru_cache,ArgumentParser,closing,sqlite3,DB,patch,
         Retriever,Vectors,initial,lifetime,storage,vi,leads as pending,earlier,records as old_records,
         responses as old_answers,list_of as old_list,reader,flock,LOCK_EX,LOCK_NB,SHARED)
from value_register import ROOT,INDEX,MARK,database,supplement,additions,validate,settings
from value_opening import source_free,before,BASE as PRIOR
from value_delivery import STEPS
from value_challenge import channels
from value_dense import section,signature
import value_pairsearch as upstream
import value_register

MAIN='controls'
LAB=ROOT/'replay'
ADDITIONAL=('facts_free','facts_suggestion','constraint_auto','mission_expand','mission_permutation',
            'mission_identity','mission_unfiltered')
CACHE_KEY=sha(Path(__file__))


def protocols(stage):
    return (BASE,) if stage=='fit'else (BASE,*STEPS)


def agents(stage):
    return channels(stage) if stage=='fit'else channels(stage)+ADDITIONAL


def root(stage,policy=MAIN):return LAB/stage/policy


def listing(stage,policy=MAIN):return root(stage,policy)/'results.json'


def readings(stage,policy=MAIN):return root(stage,policy)/'answers.json'


def report(stage,policy=MAIN):return root(stage,policy)/'complete.json'


@lru_cache(12)
def queries(stage,policy=MAIN):
    if policy!=MAIN:
        assert policy not in protocols(stage)
        return list(pending(stage,policy))
    issues=[]
    names=agents(stage)
    for parts in zip(*(pending(stage,k)for k in protocols(stage)),strict=True):
        uid=parts[0][0]
        args={}
        for name,(u,collection)in zip(protocols(stage),parts,strict=True):
            assert uid==u
            prefix=''if name==BASE else name+'_'
            args.update({prefix+k:v for k,v in collection.items()})
        issues.append((uid,{k:args[k]for k in names}))
    return issues


def prior(stage,policy):
    """Previously scored passages, used only as a cache where the entire retrieval pool is unchanged."""
    if policy==MAIN:
        for key in protocols(stage):yield pending(stage,key),old_records(stage,key)
    else:yield queries(stage,MAIN),records(stage,MAIN)


def contract(stage,policy):
    keys=protocols(stage) if policy==MAIN else (policy,)
    assert read(INDEX)['spec']['training']==settings()
    old=[sha(old_list(stage,k)) for k in keys] if policy==MAIN else [sha(listing(stage))]
    return dict(answers=[earlier(stage,k) for k in keys],reuse=old,inputs=digest(queries(stage,policy)),
           store=sha(MARK),embedding=sha(INDEX),program=CACHE_KEY,seed=SEED,limits=PLAN,
           parents=[sha(Path(m.__file__))for m in (upstream,value_register)])


def verify(db,r,row,args):
    assert row['id']==r['id']and row['queries']==digest(args) and set(args)==set(row['hits'])
    for k,x in row['hits'].items():
        op,q=args[k]
        assert (op=='search')==bool(q)
        if not x['article']:
            assert op!='search'or not r['items']
            assert x['status']==('empty'if op=='search'else op)
            continue
        assert op==x['status']=='search'and x['article'] in r['items']
        doc=db['docs'][x['article']]
        assert validate(r,doc) and 0<=x['passage']<len(doc['ranges'])
        assert x['published']==doc['ts']and signature(section(doc,x['passage']))==x['body']


def search(stage,policy):
    tic=monotonic()
    f=listing(stage,policy)
    cfg=contract(stage,policy)
    if f.exists():
        result=read(f)
        assert result['spec']==cfg and digest(result['rows'])==result['digest']
        return
    assert not (OUT/'frozen.json').exists()
    with storage():vi.check_vectors(additions(),INDEX)
    db=database()
    extra=supplement()['items']
    cache=defaultdict(dict)
    for offers,documents in prior(stage,policy):
        for (uid,args),entry in zip(offers,documents,strict=True):
            assert uid==entry['id']and entry['queries']==digest(args)
            if policy==MAIN and extra[uid]:continue
            for key,value in args.items():cache[uid][value]=entry['hits'][key]
    rows=[];summary=defaultdict(Counter)
    reused=total=0
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        engine=Retriever(db['docs'],Vectors(sql))
        for uid,offer in queries(stage,policy):
            r=db['views'][uid]
            assert r['part']==stage
            same=cache.get(uid,{})
            missing={v:k for k,v in offer.items()if v not in same}
            total+=len(set(offer.values()))
            reused+=len(set(offer.values()))-len(missing)
            got=engine.find(r,{k:v for v,k in missing.items()})if missing else {}
            shared={**same,**{v:got[k]for v,k in missing.items()}}
            hits={k:shared[v]for k,v in offer.items()}
            row=dict(id=uid,queries=digest(offer),hits=hits)
            verify(db,r,row,offer)
            rows.append(row)
            for name,res in hits.items():
                source=db['docs'][res['article']]['stream']if res['article']else res['status']
                summary[r['task'],name][source]+=1
            if len(rows)%500==0:print(utc(),stage,policy,len(rows),reused,'of',total,'reused')
    stats=[dict(task=t,arm=a,source=s,n=n)for(t,a),c in summary.items()for s,n in sorted(c.items())]
    publish(f,dict(spec=cfg,rows=rows,digest=digest(rows),reused=reused,n=total,utc=utc(),
              coverage=table(f.with_suffix('.csv'),stats),seconds=monotonic()-tic))
    print(utc(),stage,policy,len(rows),'rows',reused,'of',total,'reused')


def records(stage,policy):
    f=read(listing(stage,policy))
    assert f['spec']==contract(stage,policy)and digest(f['rows'])==f['digest']
    return f['rows']


def consume(stage,policy,physical):
    prior_files=[old_answers(stage,k)for k in protocols(stage)]
    if policy!=MAIN:prior_files.append(readings(stage))
    jobs=records(stage,policy)
    spec=dict(source=reader.spec(stage,listing(stage,policy)),cached=[sha(m)for m in prior_files],code=CACHE_KEY)
    with (CACHE/('read_'+stage+'.lock')).open('a+')as lock,patch.multiple(reader,archive=database,admit=validate):
        flock(lock,LOCK_EX|LOCK_NB)
        reader.read_all(stage,physical,physical is None,readings(stage,policy),spec,jobs,prior_files)


def collect(stage,policy):
    with patch.multiple(upstream,folder=root,leads=queries,records=records,verify_match=verify,
                      database=database,permitted=validate):
        upstream.expose(stage,policy)


@lru_cache(24)
def merged(t,stage,policy=MAIN):
    with patch.object(upstream,'folder',root):
        v,names=upstream.panel(t,stage,policy)
    assert read(report(stage,policy))['spec']['answers']==sha(readings(stage,policy))
    assert read(readings(stage,policy))['spec']['code']==CACHE_KEY
    at=before(t,stage)
    z=source_free(t,stage,PRIOR)
    np.testing.assert_array_equal(v['ids'][at:],z['ids'])
    fields={k:a[at:]for k,a in v.items()if k not in SHARED}
    return dict(**fields,**z),names


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PARTS)
    p.add_argument('action',choices=('retrieve','read','collect'))
    p.add_argument('--policy',default=MAIN)
    p.add_argument('--physical',choices=(0,1),type=int)
    a=p.parse_args()
    if a.action=='retrieve':search(a.stage,a.policy)
    elif a.action=='read':consume(a.stage,a.policy,a.physical)
    else:collect(a.stage,a.policy)
