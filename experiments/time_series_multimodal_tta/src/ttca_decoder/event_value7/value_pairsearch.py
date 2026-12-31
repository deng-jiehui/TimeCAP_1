"""Search across all dated articles and observation cards. The engine only consumes query text."""
from value_publications import (PUBLIC,MARK,INDEX,NUMBER,OUT,CACHE,PARTS,Path,np,utc,monotonic,SEED,
          sha,read,publish,digest,permitted,database,contract as versions,Counter,defaultdict,
          table,lru_cache,ArgumentParser,vector_inputs,storage,vi)
from value_frontier import (panel as original,BASE,DB,Vectors,view,Retriever,initial,lifetime,
          reader,verify,leads,extension,flock,LOCK_EX,LOCK_NB,evidence,cards,patch,closing,sqlite3,
          SHARED,TASKS,assemble,check_arrays,value_panel,batch,save_npz)
from value_dense import contract as earlier
from value_data import SEEDS
import value_publications,value_frontier

CHANNEL='release'
PLAN=dict(queries=1,points=1,maximum_characters=1500,age='since previous distinct issue or valid notice')


def folder(stage,policy):return PUBLIC/'deliveries'/stage/policy


def list_of(stage,policy):return folder(stage,policy)/'results.json'


def responses(stage,policy):return folder(stage,policy)/'answers.json'


def manifest(stage,policy):return folder(stage,policy)/'complete.json'


def design(stage,policy):
    assert read(INDEX)['spec']['training']==versions()
    return dict(proposal=earlier(stage,policy),code=sha(Path(__file__)),embeddings=sha(INDEX),
          archive=sha(MARK),cohort=sha(Path(value_frontier.__file__)),limits=PLAN)


def verify_match(views,r,item,args):
    verify(r,views['docs'],item,args)
    for match in item['hits'].values():
        if match['article']:
            doc=views['docs'][match['article']]
            assert permitted(r,doc)
            assert len(doc['ranges'])>match['passage']>=0


def run(stage,policy):
    start=monotonic()
    name=list_of(stage,policy)
    spec=design(stage,policy)
    if name.exists():
        assert read(name)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    with storage():vi.check_vectors(vector_inputs(),INDEX)
    db=database()
    totals=defaultdict(Counter);saved=[]
    # No LLM query, even a trusted one, may add a document or choose another action's candidates.
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        search=Retriever(db['docs'],Vectors(sql))
        reuse=None
        if policy!=BASE:
            reuse={u:{q:entry['hits'][k] for k,q in args.items()}for (u,args),entry in
                   zip(leads(stage,BASE),records(stage,BASE),strict=True)}
        for i,(uid,args) in enumerate(leads(stage,policy)):
            r=db['views'][uid]
            assert r['part']==stage
            known={} if reuse is None else dict(reuse[uid])
            missing={v:k for k,v in args.items()if v not in known}
            if missing:
                result=search.find(r,{k:v for v,k in missing.items()})
                known.update({v:result[k]for v,k in missing.items()})
            hits={k:known[v]for k,v in args.items()}
            entry=dict(id=uid,queries=digest(args),hits=hits)
            verify_match(db,r,entry,args)
            saved.append(entry)
            for k,m in hits.items():
                source=db['docs'][m['article']]['stream']if m['article']else m['status']
                totals[r['task'],k][source]+=1
            if (i+1)%512==0:print(utc(),stage,policy,i+1,round(monotonic()-start,1))
    count=[dict(task=t,query=k,source=u,n=n)for (t,k),a in totals.items()for u,n in sorted(a.items())]
    publish(name,dict(spec=spec,rows=saved,digest=digest(saved),report=table(name.with_suffix('.csv'),count),
                      seconds=monotonic()-start,utc=utc()))
    print(utc(),stage,policy,len(saved),round(monotonic()-start,1))


def records(stage,policy):
    content=read(list_of(stage,policy))
    assert content['spec']==design(stage,policy) and content['digest']==digest(content['rows'])
    return content['rows']


def consume(stage,policy,physical,additional):
    prior=[reader.path(stage),evidence(stage,BASE),cards(stage,BASE)]
    if stage!='fit':
        prior.extend(evidence(stage,k)for k in ('joint','experience','constraint','facts'))
        prior.append(extension.reading(stage,'joint'))
    if policy!=BASE:prior.append(responses(stage,BASE))
    prior.extend(responses(stage,p) for p in additional)
    jobs=records(stage,policy)
    spec=dict(source=reader.spec(stage,list_of(stage,policy)),cached=[sha(m)for m in prior],
           code=sha(Path(__file__)))
    with (CACHE/('read_'+stage+'.lock')).open('a+')as lock,patch.multiple(reader,archive=database,admit=permitted):
        flock(lock,LOCK_EX|LOCK_NB)
        reader.read_all(stage,physical,physical is None,responses(stage,policy),spec,jobs,prior)


def expose(stage,policy):
    start=monotonic()
    name=manifest(stage,policy)
    spec=dict(code=sha(Path(__file__)),hits=sha(list_of(stage,policy)),answers=sha(responses(stage,policy)))
    if name.exists():
        assert read(name)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    ev=read(responses(stage,policy))
    assert ev['digest']==digest([ev['rows'],ev['raw']]) and ev['spec']['source']['lookup']==spec['hits']
    archive=database()
    frame=iter(zip(leads(stage,policy),records(stage,policy),ev['rows'],strict=True))
    labels=None;results={}
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql:
        for t in TASKS:
            z=batch(t,stage)
            blocks=[]
            for uid in z['ids']:
                (v,args),res,details=next(frame)
                assert uid==v==details['id']==res['id']
                if labels is None:labels=list(args)
                assert labels==list(args)
                r=archive['views'][uid]
                verify_match(archive,r,res,args)
                with patch.object(value_panel,'PROMPTS',labels):
                    a=assemble(r,args,res['hits'],ev,details['keys'],archive['docs'],sql)
                channel=[archive['docs'][k].get('channel','') if k else ''for k in a['doc']]
                blocks.append(dict(a,channel=channel))
            values={k:np.asarray([b[k]for b in blocks])for k in blocks[0]}
            values.update({k:z[k]for k in SHARED})
            check_arrays(values)
            results[t]=save_npz(name.parent/(t+'.npz'),**values)
    assert next(frame,None)is None
    publish(name,dict(spec=spec,arms=labels,files=results,seconds=monotonic()-start,utc=utc()))


@lru_cache(80)
def panel(t,stage,policy=BASE):
    m=manifest(stage,policy);meta=read(m)
    f=m.parent/(t+'.npz')
    assert meta['files'][t]==sha(f) and meta['spec']['code']==sha(Path(__file__))
    with np.load(f,allow_pickle=False)as x:z=dict(x)
    check_arrays(z)
    return z,meta['arms']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=PARTS)
    p.add_argument('task',choices=('retrieve','read','collect'))
    p.add_argument('--policy',default=BASE)
    p.add_argument('--prior',nargs='*',default=[])
    p.add_argument('--physical',choices=(0,1),type=int)
    a=p.parse_args()
    if a.task=='retrieve':run(a.stage,a.policy)
    elif a.task=='read':consume(a.stage,a.policy,a.physical,a.prior)
    else:expose(a.stage,a.policy)
