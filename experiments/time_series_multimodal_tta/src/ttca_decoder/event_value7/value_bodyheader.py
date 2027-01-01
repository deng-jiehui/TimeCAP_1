"""Body-removal interventions with the same visible release time, publisher and header."""
from value_bodyorders import (HOME,SEED,SEEDS,TRAIN,CLOSE,PRIMARY,PHASES,Path,read,sha,digest,
     ArgumentParser,lru_cache,TASKS,informative,np,SECOND,final,LEDGER,note as orders)
from value_meaningbank import (load,lookup,signature,clean,heading,META,vi,storage,state,DIM)
from value_meaningterms import checked,manifest
from value_bodyresponse import fit,prior,model,evaluate_keys
from replay_data import stamp
import value_bodyresponse,value_meaningbank

PREFIX='semantic_headers_'


def format_(ts,source,title):
    return clean('Available by '+stamp(ts)+'. Released by '+str(source)+'. Title: '+str(title))


@lru_cache(3)
def headers(s):
    d=load(s);rows={}
    for t in TASKS:
        if t not in informative():continue
        plan,g=checked(SECOND,t,s)
        assert plan==final()[t]
        j=g['result']
        locs=lookup(d,np.unique(j[j>=0]))
        for ix in locs:
            i=int(d['owner'][ix])
            if i not in rows:rows[i]=format_(int(d['time'][ix]),d['publisher'][ix],heading(i))
    return rows


def spec(s):
    return dict(script=sha(Path(__file__)),algorithm=sha(Path(value_bodyresponse.__file__)),plan=sha(LEDGER),
         index=sha(Path(value_meaningbank.__file__)),retrieval=sha(manifest(SECOND,s)),
         reserved=sha(orders(s))if s!=TRAIN else '',phase=s,seed=SEED,seeds=list(SEEDS))


def note(s):return META/(PREFIX+s+'.json')


def install(s,physical):
    cfg=spec(s)
    # Common loader checks the physical RTX 3090 UUID, logical device 2 for 0 and 3 for 1.
    with storage():vi.ingest(PREFIX+s,headers(s).values(),physical,cfg)


@lru_cache(3)
def headerbank(s):
    f=note(s);assert read(f)['spec']['training']==spec(s)
    with storage():vectors=vi.check_vectors(headers(s).values(),f)
    index={k:j for j,k in enumerate(vectors)}
    owner={k:index[signature(v)]for k,v in headers(s).items()}
    x=np.stack(list(vectors.values())) if vectors else np.zeros((0,DIM))
    return x,owner


def response(s,fragments):
    x,owner=headerbank(s)
    d=load(s)
    slots=np.full(fragments.shape,-1,int)
    ok=fragments>=0
    docs=d['owner'][lookup(d,fragments[ok])]
    slots[ok]=[owner[k]for k in docs]
    np.testing.assert_array_equal(ok,slots>=0)
    return slots,x


@lru_cache(7)
def learned(t):
    rows,d=checked(SECOND,t,TRAIN)
    j,x=response(TRAIN,d['result'])
    z,ix,y=prior(t)
    return fit(z,ix,y,rows,j,x)


def test(t,s,fragments):
    slots,x=response(s,fragments)
    p=state(t,s)['p'].mean(0)
    return dict(header=evaluate_keys(model(t),p,slots,x),
                trained_header=evaluate_keys(learned(t),p,slots,x))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=(TRAIN,*PHASES))
    p.add_argument('--physical',type=int,choices=(0,1),required=True)
    args=p.parse_args();install(args.phase,args.physical)
