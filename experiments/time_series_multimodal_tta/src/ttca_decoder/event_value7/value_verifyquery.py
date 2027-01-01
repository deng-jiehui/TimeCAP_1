"""Index the agent's follow-up requests after observing the first answer. Return one certified passage."""
from value_confirmation import (SEED,SEEDS,TASKS,BASE,OUT,Path,sha,read,publish,table,digest,Counter,np,
    monotonic,utc,lru_cache,ArgumentParser,DEPLOY,SPEC,topics,description,baseline,generated,learned,
    lookup,PROPOSALS,opinions,receipt,leaders)
from value_locate import (META,storage,vi,query,Retriever,DB,Vectors,expanded,
     sqlite3,closing,initial,lifetime,patch,check,validate,store,historical,offers_new,signature,section,
     load,slot,additional,PAYLOAD,token as prior,menu,decoded,leaders as leading)
import value_confirmation,value_locate

ROOT=BASE/'followup'


def materials(s):
    for proposals in lookup(s).values():
        for row in proposals.values():
            for tag,(status,text)in row.items():
                if status=='search':yield query(text)


def tag(s):return 'second_issue_'+s


def embedding(s):return META/(tag(s)+'.json')


def spec(s):
    return dict(parent=sha(generated(s)),code=sha(Path(__file__)),seed=SEED,policy=sha(receipt(s)),
              decision=sha(Path(value_confirmation.__file__)),stage=s,seeds=list(SEEDS))


def embed(s,physical):
    assert physical in (0,1)
    # Physical 0/1 require logical 2/3 on ustc. The embedding service checks UUID and 3090 type.
    with storage():vi.ingest(tag(s),materials(s),physical,spec(s))


def file(t,s):return ROOT/s/(t+'.json')


def config(t,s):
    return dict(parent=sha(prior(t,s)),query=sha(embedding(s)),language=spec(s),task=t,
          service=sha(Path(value_locate.__file__)))


def ask(t,s,db,engine):
    z,b,r,first,signal,active=baseline(t,s)
    commands=lookup(s)[t]
    assert sorted(commands)==np.flatnonzero(active).tolist()
    n=len(active);m=len(PROPOSALS)
    new=dict(doc=np.full((n,m),'','U100'),passage=np.full((n,m),'','U64'),time=np.zeros((n,m),int),
             status=np.full((n,m),'stop','U16'))
    keys={v:j for j,v in enumerate(b['order'])}
    pairs=leading(z);count=0
    for i,args in commands.items():
        a,c=pairs[i]
        prior_=menu(t,s)|decoded(s)[t][str(a)+'v'+str(c)]
        old={q:dict(article=b['doc'][i,keys[k]],body=b['passage'][i,keys[k]],
            published=b['time'][i,keys[k]],status=b['status'][i,keys[k]])for k,q in prior_.items()}
        reverse={q:k for k,q in args.items()if q not in old}
        work={v:k for k,v in reverse.items()}
        r_=db['views'][z['ids'][i]]
        if work:
            hits=engine.find(r_,work)
            validate(r_,db,hits,work)
            old.update({q:hits[k]for q,k in reverse.items()})
        count+=sum(st=='search'for st,_ in reverse)
        for j,tag in enumerate(PROPOSALS):
            h=old[args[tag]]
            for key,col in [('doc','article'),('time','published'),('passage','body'),('status','status')]:
                new[key][i,j]=h[col]
                assert new[key][i,j]==h[col]
    access,extra=additional(t,s,z,r,new,db)
    info=dict(task=t,stage=s,active=int(active.sum()),new=int(count),new_bodies=len(extra.get('key',[])),
            hits=int((new['doc']!='').sum()))
    return dict(ids=z['ids'],index=access,**new,**{'extra_'+k:v for k,v in extra.items()}),info


def collect(s):
    check()
    with storage():vi.check_vectors(materials(s),embedding(s))
    db=expanded()
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        engine=Retriever(db['docs'],Vectors(sql))
        for t in TASKS:
            f=file(t,s);p=f.with_suffix('.npz')
            cfg=config(t,s)
            if not f.exists():
                tic=monotonic()
                assert not (OUT/'frozen.json').exists()
                data,info=ask(t,s,db,engine)
                publish(f,dict(spec=cfg,observations=info,output=store(p,data),seconds=monotonic()-tic,utc=utc()))
            log=read(f)
            assert log['spec']==cfg and log['output']==sha(p)
            print(utc(),log['observations'])


@lru_cache(14)
def readback(t,s):
    f=file(t,s);p=f.with_suffix('.npz');log=read(f)
    assert log['spec']==config(t,s)and log['output']==sha(p)
    z,b,r,first,signal,active=baseline(t,s)
    with np.load(p,allow_pickle=False)as src:new=dict(src)
    np.testing.assert_array_equal(new['ids'],z['ids'])
    rows={k:np.concatenate([r[k],new['extra_'+k]])if 'extra_'+k in new else r[k]for k in PAYLOAD}
    access=np.column_stack([b['access'],new['index']])
    status=np.column_stack([b['status'],new['status']])
    data={k:j for j,k in enumerate([*b['order'],*PROPOSALS])}
    assert (new['time']<z['times'][:,None]).all()
    present=new['index']>=0
    np.testing.assert_array_equal(present,new['doc']!='')
    np.testing.assert_array_equal(rows['body'][new['index'][present]],new['passage'][present])
    return z,rows,first,signal,active,access,status,data


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    p.add_argument('job',choices=('embed','lookup'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.job=='embed':embed(a.stage,a.physical)
    else:collect(a.stage)
