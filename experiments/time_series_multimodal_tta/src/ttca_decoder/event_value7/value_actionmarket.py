"""Offer a free refusal and dynamically generated dated requests. Inputs and realized rewards stay separate."""
from value_marginledger import (LOCK,SPACE,STUDY,SEED,SEEDS,TASKS,sha,Path,read,publish,table,digest,
       READY,RETRY,WORDS,CLOSE,prior,read_query,resolve,elapsed,enabled,headings,names,history,
       combine,choose,load,possible,utc,np,ArgumentParser,Counter,monotonic,lru_cache,TRAIN,ingredient,amounts,
       evaluate_actions,price,details,offer,LOG,write_file,ABOUT,PRIMARY,PRIOR,CLOUD)
from value_replymargin import replay,select
from value_replytopic import cases,folders,FINAL
from value_marginledger import FIELDS
import value_marginledger,value_replytopic,value_replymargin,value_replymatch

DESK=SPACE/'learning_r8_lr2e4_bs2_tok48_s2022-26'
MARKET=DESK/'offers'/'complete.json'
STAGES=(TRAIN,CLOSE)
DIMS=('t','s','i','id','time','j','request','content','mode','count','checked','through')
PROPOSAL='dynamic'
HISTORIC='previous'
DRAFT='previous_question'


def configuration():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),estimators=sha(LOG),old=sha(STUDY),
            through=sha(LOCK),questions=[sha(folders(k,FINAL))for k in STAGES],archive=sha(ABOUT),
            stages=list(STAGES),parents=[sha(Path(v.__file__))for v in
               (value_marginledger,value_replytopic,value_replymargin,value_replymatch)])


def offers(t,s):
    # Match all historical main choices exactly. Reconstruct the unrecorded *other* quoted prices as well.
    if s==CLOSE:
        z=prior(t,s);h=load(t);last=int(combine(t)['end'].max())
        for i in np.flatnonzero(h['opportunity']):
            yield i,h['effects'][i],h['previous'][i],last
        return
    assert s==TRAIN
    z,x=elapsed(t)
    gates={r['i']:r for r in history(t)}
    prev=ingredient(t,0);alpha=amounts(prev)
    alt=possible(z)
    d=evaluate_actions(z,x,alpha)
    for older,now in replay(z):
        past=select(x,older)
        r=price(select(d,older),z['p'][:,now].mean(0),past['p'])
        for j,i in enumerate(now):
            entry=gates[int(i)]
            assert bool(entry['exposed'])==alt[i]and entry['through']==max(z['end'][older])
            if not alt[i]:continue
            u=details(z,i,past,alpha,z['y'][older])
            k=int(choose(u[None,:,0])[0])
            assert entry['item']==k and (k<0 or abs(u[k,0]-entry['quote'])<1.e-10)
            yield i,u,r[j],entry['through']


def scope(quoted,previous,agent):
    items={}
    def add(j,k):
        if j>=0:items.setdefault(int(j),[]).append(k)
    for j in np.flatnonzero(quoted>0.):add(j,PROPOSAL)
    if np.any(previous>0.):add(previous.argmax(),HISTORIC)
    add(agent,DRAFT)
    return {j:','.join(items[j])for j in sorted(items)}


def plans(t,s):
    z=prior(t,s)
    topics=read_query(s)[t]
    context=cases(s)[t]
    labels=headings(t);groups=names(t);docs=offer()[t]
    rows=[]
    for i,quotes,earlier,through in offers(t,s):
        u=topics[str(i)];r=context[str(i)]
        assert r['id']==z['ids'][i]and through<int(z['times'][i])
        agent,p=resolve(t,u[RETRY],u[RETRY+WORDS])
        terms=scope(quotes[:,0],earlier,agent)
        for j,mode in terms.items():
            g=groups[j]
            cells={k:float(v)for k,v in zip(FIELDS,quotes[j],strict=True)}
            rows.append(dict(t=t,s=s,i=int(i),id=r['id'],time=int(z['times'][i]),j=j,request=labels[j],
                 content=docs[g['source']]['description'],mode=mode,count=len(terms),verified=agent,
                 query=u[RETRY]['query'],checked=float(earlier[j]),through=int(through),**cells))
    return rows


def feedback(t,rows):
    z,x=elapsed(t)
    scale=amounts(ingredient(t,0))
    d=evaluate_actions(z,x,scale)
    mat=[]
    for r in rows:
        assert r['s']==TRAIN
        i,j=r['i'],r['j']
        assert r['id']==z['ids'][i]
        mat.append(dict(id=r['id'],field=j,through=int(z['end'][i]),query=r['request'],
            **{k:float(v[i,j])for k,v in d.items()}))
    return mat


def artifact(t,s):return MARKET.parent/s/(t+'.json')


def run():
    tic=monotonic()
    if MARKET.exists():check();return
    cfg=configuration();files={};allrows=[];outcomes=[]
    for s in STAGES:
        files[s]={}
        for t in TASKS:
            if not enabled(t):continue
            f=artifact(t,s)
            if not f.exists():
                r=plans(t,s)
                publish(f,dict(spec=cfg,rows=r,hash=digest(r)))
            m=read(f)
            assert m['spec']==cfg and m['hash']==digest(m['rows'])
            files[s][t]=sha(f)
            jobs=m['rows'];allrows+=jobs
            if s==TRAIN:outcomes+=feedback(t,jobs)
            print(utc(),s,t,len(jobs),len(set(r['i']for r in jobs)),
                 sum(r['benefit']>0 for r in jobs),max((r['count']for r in jobs),default=0),flush=True)
    publish(MARKET,dict(spec=cfg,files=files,orders=table(MARKET.with_suffix('.csv'),allrows),
             feedback=table(MARKET.parent/'rewards.csv',outcomes),seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def check():
    m=read(MARKET)
    assert m['spec']==configuration()and m['orders']==sha(MARKET.with_suffix('.csv'))
    assert m['feedback']==sha(MARKET.parent/'rewards.csv')
    return m


@lru_cache(2)
def catalog(s):
    a=check()
    jobs=[]
    for t in TASKS:
        if t not in a['files'][s]:continue
        f=artifact(t,s);r=read(f)
        assert sha(f)==a['files'][s][t]and digest(r['rows'])==r['hash']
        jobs+=r['rows']
    return jobs


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
