"""Immutable extension of the dated full-text catalogue with provenance-checked temporal bulletins."""
from value_sequences import (SEED,TASKS,AREA,OUT,VIEW,read,sha,digest,np,Path,parse,signature,book,
            document,ArgumentParser,Counter,verify,utc,strips,lru_cache,monotonic)
from value_textpool import (header,vector_text,storage,vi,META,DB,closing,query,sqlite3,Vectors,Retriever,
           initial,lifetime,patch,ALL,offers,store,questions,SPEC,section,publish,table,PARTS,SEEDS)
import value_sequences,value_textpool

TAG='chronological_bulletins'
VECTOR=META/(TAG+'.json')


def texts():
    for d in strips()[0].values():
        yield vector_text(d,0)
        yield header(d)


def embedding():
    return dict(code=sha(Path(__file__)),collection=sha(VIEW),program=sha(Path(value_sequences.__file__)),
          seed=SEED,model=vi.EMB.name,limit=vi.LIMIT)


@lru_cache(1)
def expanded():
    parent=book()
    docs,refs=strips()
    assert not set(docs)&set(parent['docs'])
    views={}
    for uid,r in parent['views'].items():
        fresh=refs.get(uid,[])
        assert len(fresh)==len(set(fresh))
        for k in fresh:assert verify(r,docs[k])
        view=r['items']+fresh
        assert len({(docs[k]if k in docs else parent['docs'][k])['content']for k in view})==len(view)
        views[uid]=dict(r,items=view)
    return dict(views=views,docs=parent['docs']|docs)


def build(physical):
    start=monotonic()
    if physical is None:
        db=expanded()
        print(utc(),len(db['docs']),len(db['views']),len(set(texts())),round(monotonic()-start,2))
        return
    # Physical 0 on ustc maps to logical 2 and physical 1 to 3. Shared loader checks RTX 3090 and UUID.
    with storage():vi.ingest(TAG,texts(),physical,embedding())


def check():
    assert read(VECTOR)['spec']['training']==embedding()
    with storage():vi.check_vectors(texts(),VECTOR)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--physical',type=int,choices=(0,1))
    build(p.parse_args().physical)
