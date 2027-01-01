"""Build the exploration set for learning question wording. No access to the calibration or tail outcomes."""
from value_widen import (DB,INDEX,ROOT,PARTS,TASKS,Path,read,publish,sha,digest,queries,initial,lifetime,
      storage,vi,Retriever,Vectors,patch,sqlite3,closing,verify,table,OUT,np,monotonic,utc,lru_cache,
      Counter,defaultdict,ArgumentParser,arrays,META,save_npz,SETUP,SEED,store,proposed,book,descriptions,
      panel,report,config,existing,additions,agents)
from value_last import before,batch,limit
from value_data import SEEDS,training,SPEC
from value_dense import section,signature
import value_widen

BASE=ROOT/'open'
OLD=BASE/'historical'
FIRST='fit'
DONE=OLD/'ground.json'
ALL=('early',*PARTS)


def opening(t):
    z=batch(t,FIRST)
    n=before(t,FIRST)
    return {key:(z[key][:,:n] if key in ('off','slope','p','pred') else z[key][:n])
      for key in ('p','pred','off','slope','times','end','ids','dates','start','ix')}


def recipe():
    return dict(seed=SEED,model=sha(Path(value_widen.__file__)),inputs=config(FIRST),
                program=sha(Path(__file__)),split='historical prefix, offline proposals only')


def raw_lookup(t,db,engine):
    z=opening(t)
    extra=additions()['items']
    common=dict(queries(FIRST))
    known=existing(FIRST)
    rows=[]
    names=list(proposed(t))+list(agents(FIRST))
    n=paid=0
    for uid,cut in zip(z['ids'],z['times'],strict=True):
        args={**proposed(t),**common[uid]}
        assert list(args)==names
        seen={}if extra[uid]else {v:known[uid][k]for k,v in common[uid].items()}
        missing={v:k for k,v in args.items()if v not in seen}
        r=db['views'][uid]
        assert r['task']==t and r['cut']==cut and r['part']==FIRST
        check={k:q for q,k in missing.items()}
        hits=engine.find(r,check)
        verify(db,r,dict(id=uid,queries=digest(check),hits=hits),check)
        delivered={**seen,**{v:hits[k]for v,k in missing.items()}}
        rows.append({k:delivered[v]for k,v in args.items()})
        n+=sum(op=='search'for op,term in set(args.values()))
        paid+=sum(op=='search'for op,term in missing)
    return arrays(names,rows,z['ids']),dict(task=t,origins=len(rows),actions=len(names),
                              opportunities=n,paid=paid,reuse=n-paid)


def run():
    start=monotonic()
    spec=recipe()
    if DONE.exists():
        assert read(DONE)['spec']==spec
        for t in TASKS:ground(t)
        return
    assert not (OUT/'frozen.json').exists()
    db=book()
    saved={};counts=[]
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as sql,patch.object(initial,'file_at',lifetime):
        engine=Retriever(db['docs'],Vectors(sql))
        for t in TASKS:
            dest=OLD/(t+'.npz')
            note=dest.with_suffix('.json')
            if note.exists():
                rec=read(note)
                assert rec['spec']==spec and rec['sha']==sha(dest)
                details=rec['counts']
            else:
                data,details=raw_lookup(t,db,engine)
                checksum=store(dest,data)
                publish(note,dict(spec=spec,sha=checksum,counts=details))
            saved[t]=sha(dest);counts.append(details)
            print(t,details['origins'],details['paid'],details['reuse'],round(monotonic()-start,1))
    assert sum(d['origins']for d in counts)==1650
    publish(DONE,dict(spec=spec,tasks=saved,usage=table(OLD/'uses.csv',counts),utc=utc(),seconds=monotonic()-start))


@lru_cache(7)
def ground(t):
    ref=read(DONE)
    p=OLD/(t+'.npz')
    assert ref['spec']==recipe() and ref['tasks'][t]==sha(p)
    z=opening(t)
    defs=descriptions(t,FIRST)
    with np.load(p,allow_pickle=False)as b:
        assert list(b['arms'])==[d['arm']for d in defs]
        np.testing.assert_array_equal(b['ids'],z['ids'])
        assert (b['published']<z['times'][:,None]).all()
        a=dict(doc=b['article'],passage=b['body'],time=b['published'],status=b['status'])
    return z,a,defs


def raw(t,stage):
    if stage=='early':return ground(t)
    return panel(t,stage)


def parent(stage):
    return DONE if stage=='early'else report(stage)


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
