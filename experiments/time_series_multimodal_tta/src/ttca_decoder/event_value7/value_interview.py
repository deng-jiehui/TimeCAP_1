"""Matched request experiment with current or counterfactual articles. No scoring of the training tail."""
from value_analogcheck import (TASKS,SEED,SEEDS,SPEC,OUT,ROOT,np,data,Path,read,sha,MARK,load,utc,monotonic,
           publish,table,digest,ArgumentParser,lru_cache,defaultdict,state,openings,reviewed,flag,posterior,
           moved,change,prices,note,OPERATIONS)
from value_branchquery import (description,DB,closing,sqlite3,Vectors,signature,query)
from value_index import PROMPTS,BASIC,TOPICS,queries,writer,META,tag
from value_trials import freeze,strict,absent,review_calibration
from value_revelation import reach
import value_analogcheck,value_branchquery,value_index,value_revelation

TRIAL='interview'
SEL=('target','history','initial','different','values')
KINDS=('joint','probability','classification','any')


@lru_cache(3)
def proposals(s):return dict(queries(s))


@lru_cache(21)
def rankings(t,s):
    z,bank=openings(t,s)
    base=load(t);orders=proposals(s)
    result={}
    if not bank:return {}
    ids=np.array(sorted(bank),dtype=int)
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as conn:
        vectors=Vectors(conn)
        @lru_cache(8192)
        def vector(text):
            v=vectors[signature(query(text))]
            assert abs(np.linalg.norm(v)-1.)<.01
            return v
        names=np.stack([vector(description(t,base['records'][j]))for j in ids])
        for k in SEL:
            if k=='values':q=np.ones((len(z['ix']),len(ids)))
            else:
                lines=[orders[uid][k]for uid in z['ids']]
                q=np.zeros((len(lines),len(ids)))
                valid=np.array([line[0]=='search' for line in lines])
                if valid.any():
                    q[valid]=np.stack([vector(text)for status,text in lines if status=='search'])@names.T
            result[k]=(ids,q)
    return result


def plan(t,s,k,style='joint',how='current',all_times=False):
    ids,score=rankings(t,s)[k]
    z,g=openings(t,s)
    values=prices(t,s,how,style)
    v=np.array([values.get(j,0.)for j in ids])
    ranks=score*v
    act=ids[ranks.argmax(1)]
    propose=score.max(1)>0
    buy=propose&(ranks.max(1)>0)
    if not all_times:buy&=reach(z)
    return act,propose,buy


def issue(z,g,proposal,method,masked=False):
    act,propose,buy=proposal
    request=np.where(buy,act,-1)
    visible=np.zeros_like(propose)
    step=np.zeros_like(z['p'])
    for j in np.unique(request[buy]):
        decision=(request==j)&g[j]['available']
        visible|=decision
        if not masked:
            step[:,decision]=change(g[j],method)[:,decision]
    p=moved(z['p'],step)
    def rep(arr):return np.broadcast_to(arr,z['pred'].shape).copy()
    result=dict(asked=rep(propose),request=rep(request),p=p,pred=posterior(z,p),
        observed=rep(visible),step=np.max(abs(p-z['p']),axis=-1))
    strict(z,result)
    return result


def suite(t,s):
    z,bank=openings(t,s)
    out={'routine':absent(z)}
    for style in KINDS:
        for k in SEL:
            name=style+'_'+k
            out[name]=(issue(z,bank,plan(t,s,k,style),'current') if bank else absent(z))
    for k in SEL:
        for how in OPERATIONS[1:]:
            tag=how+'_'+k
            train='current' if how=='nearest'else how
            out[tag]=(issue(z,bank,plan(t,s,k,how=train),how) if bank else absent(z))
    out['masked']=issue(z,bank,plan(t,s,'initial'),'current',True) if bank else absent(z)
    out['all']=issue(z,bank,plan(t,s,'initial',all_times=True),'current') if bank else absent(z)
    return out


def settings(s):
    return dict(inputs=[sha(flag(s)),sha(note(s))],
        modules=[sha(Path(m.__file__))for m in (value_analogcheck,value_branchquery,value_revelation,value_index)],
        program=sha(Path(__file__)),proposals=[sha(writer.file(s,k))for k in TOPICS],
        predefined=sha(META/(tag(s,'docs')+'.json')),seed=SEED,seeds=list(SEEDS),max_queries=1)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=['cal','review'])
    opt=p.parse_args()
    freeze(TRIAL,opt.stage,settings(opt.stage),suite,restrict=False)
    if opt.stage=='cal':review_calibration(TRIAL)
