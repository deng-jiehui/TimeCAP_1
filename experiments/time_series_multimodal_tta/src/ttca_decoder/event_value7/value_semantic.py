"""A strong automated control gets the same settled outcomes, semantic vectors and direct article addresses."""
from value_relay import (SEED,SEEDS,TASKS,ROOT,OUT,Path,sha,read,publish,table,monotonic,utc,ArgumentParser,
      lru_cache,digest,Counter,np,DEPLOY,SPEC,topics,description,archive,settings,opinions)
from value_reroute import (TRIAL as PRIOR,mark,result,pick,load,token,context,plan,execute,
                         freeze,review_calibration,policy)
from value_locate import closing,sqlite3,DB,Vectors,signature,query,embedded
import value_reroute,value_locate

TRIAL='semantic'
TARGET=ROOT/'semantic'
METHODS=('automated','semantic_only','title_product','similarity_first','statistical','demand','direct_probability')


@lru_cache(14)
def semantic(t,s):
    choices=topics(t,s)
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as fh:
        v=Vectors(fh)
        def vector(text):
            a=v[signature(query(text))]
            assert abs(1.-np.linalg.norm(a))<.01
            return a
        u=vector(SPEC[t]['question'])
        sim=np.array([float(u@vector(description(d)))for d in choices])
        title=np.array([float(u@vector(d['title']))for d in choices])
    return sim,title


def prices(t,s):
    size=policy(t,s,'auto')
    direct=np.array([p['mean'][0]for p in opinions(s)[t]])
    a,b=semantic(t,s)
    return dict(automated=size*np.maximum(0.,a),title_product=size*np.maximum(0.,b),
                semantic_only=a,similarity_first=a*(size>0.),statistical=size,
                demand=size*(a>=np.median(a)),direct_probability=size*direct)


def suite(t,s):
    frozen=result(PRIOR,t,s)
    ctx=context(t,s);z=ctx['z']
    out={k:pick(frozen,k)for k in ('routine','agent','auto','agent_subject')}
    costs=prices(t,s)
    info=[]
    for key in METHODS:
        values=costs[key]
        scores=np.broadcast_to(values,(len(z['ids']),len(values)))
        ctx['scores'][key]=scores
        choose=plan(t,s,z,scores)
        billing=pick(frozen,'agent')['request'][0]>=0
        out[key]=execute(ctx,key,choose)
        out[key+'_budget']=execute(ctx,key,(choose[0],billing))
        out[key+'_headline']=execute(ctx,key,choose,'headline')
        out[key+'_free']=execute(ctx,key,choose,'subject')
        same={field:bool(np.array_equal(out[key][field],out['agent'][field]))for field in out[key]}
        info.append(dict(task=t,method=key,no_obligation=int(sum(choose[1])),
            subject=description(topics(t,s)[np.argmax(values)])if np.max(values)>0. else '',
            **{'equal_'+k:v for k,v in same.items()}))
    record=TARGET/s/(t+'.json')
    if record.is_file():assert read(record)['traces']==info
    else:publish(record,dict(traces=info,source=sha(mark(PRIOR,s)),code=sha(Path(__file__))))
    return out


def config(s):
    return dict(control=sha(mark(PRIOR,s)),vectors=sha(embedded(s)),rules=sha(archive(s)),
                programs=[sha(Path(m.__file__))for m in (value_reroute,value_locate)],
                code=sha(Path(__file__)),seed=SEED,methods=list(METHODS))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    s=p.parse_args().stage
    freeze(TRIAL,s,config(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
