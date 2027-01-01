"""Can a ranking trained on older, simultaneous reports transfer to unseen publication dates?"""
from value_articlecontrast import (HOME,HEAD,BODY,WHEN,WORDS,VIEWS,FITSTAGES,EARLY,TRAIN,CLOSE,SEEDS,
   TASKS,SEED,SETUP,sha,Path,publish,read,np,utc,monotonic,table,digest,lru_cache,ArgumentParser,
   Counter,defaultdict,informative,EPSILON,ENOUGH,TOL,normalize,folder,frame,material,channels,
   sealed,decode,returns,centered,START,TRAIN_WIDTH)
from value_meaningterms import SPEC,query,signature
from value_dailyoffers import bank
from value_searchrevision import past
from value_titleclock import versions,calendar,catalog,text,clean
from value_meaningbank import load
import value_articlecontrast,value_dailyoffers,value_searchrevision

DEST=HOME/'feedback'
FROZEN=DEST/'source.json'
EXAMPLES=3
SAMPLE_WORDS=28
READ=(HEAD,BODY)
NEWEST='recent'
ASK='literal'
LEARN='matched'
NEG='reversed'
POOL='bundle'
MEAN='uniform'
RANKS=(NEWEST,ASK,LEARN,NEG)
COHORTS=('initial','update')


@lru_cache(14)
def dataset(t,s):return sealed(t,s)


@lru_cache(14)
def frame_(t,s):return frame(t,s)


def context(t,s,key):
    z,j,at,h=frame_(t,s)
    a=material(t,s)
    d=decode(dataset(t,s),key)
    idx=d['doc'];bounds=d['ptr'];count=np.diff(bounds)
    pos=np.repeat(np.arange(len(j)),count)
    assert np.array_equal(d['ix'],j) and np.array_equal(d['clock'],z['times'][j])
    assert np.all(a['issued'][idx]<d['clock'][pos])and np.all(a['kind'][idx]==key)
    v=normalize(a[BODY][idx].astype(float)+a[WORDS][idx])
    w=np.divide(1.,count,where=count>0,out=np.zeros(len(j)))
    return dict(task=t,s=s,key=key,z=z,ix=j,d=d,ptr=bounds,doc=idx,pos=pos,count=count,v=v,
        owner=a['owner'][idx],issued=a['issued'][idx],weight=w[pos],
        **({'y':h['y'][at]}if s in FITSTAGES else {}))


def gain(b,view):
    assert b['s'] in FITSTAGES
    return returns(b['z'],b['ix'][b['pos']],b['d'][view],b['y'][b['pos']])


def reward(b,view):
    # The publisher/time adjustment is only for the reader that receives those fields.
    g,n=gain(b,view)
    return centered(g-(gain(b,WHEN)[0]if view==HEAD else 0.),b['ptr'])


def gradient(x,loss,w):
    score=(loss*w)@x
    return normalize(score)if np.linalg.norm(score)>TOL else np.zeros(x.shape[1])


def learn(b,view,paid=None):
    mask=np.ones(len(b['ix']),bool)if paid is None else np.isin(b['ix'],paid)
    return gradient(b['v'],reward(b,view),b['weight']*mask[b['pos']])


def order(b,score):
    out=np.full(len(b['ix']),-1,int)
    assert score.shape==(len(b['doc']),)and np.isfinite(score).all()
    k=b['issued'];x=b['owner']
    for j,(a,c)in enumerate(zip(b['ptr'],b['ptr'][1:])):
        if c>a:out[j]=a+np.lexsort((x[a:c],-k[a:c],-score[a:c]))[0]
    return out


def actions(b,vec):
    q=bank()[signature(query(SPEC[b['task']]['question']))]
    return {k:order(b,b['v']@x)for k,x in zip(RANKS,(np.zeros_like(q),q,vec,-vec))}


def sums(b,values):
    return np.bincount(b['pos'],weights=b['weight']*values,minlength=len(b['ix']))


def take(x,ix):
    out=np.zeros(len(ix));m=ix>=0;out[m]=x[ix[m]]
    return out


def observed(b,view,vec):
    g,n=gain(b,view);r=reward(b,view);ids=actions(b,vec)
    p,q=returns(b['z'],b['ix'],b['d'][view+'_set'],b['y'])
    out={POOL:(p,q,None),MEAN:(sums(b,g),sums(b,n),None)}
    for k,x in ids.items():out[k]=(take(g,x),take(n,x),take(r,x))
    return out,ids


def summary(b,view,vec,paid):
    entries,ids=observed(b,view,vec)
    same=np.isin(b['ix'],paid)
    # A horizon not settled at the revision boundary does not enter either diagnostic slice.
    z,ix,y,fence=past(b['task'])
    for name,mask in zip(COHORTS,(same,z['times'][b['ix']]>=fence)):
        for method,(g,n,r)in entries.items():
            yield dict(task=b['task'],source=b['key'],reader=view,method=method,part=name,
                 n=int(mask.sum()),offered=int(((b['count']>0)&mask).sum()),
                 multiple=int(((b['count']>1)&mask).sum()),brier=float(g[mask].sum()),
                 net=float(n[mask].sum()),contrast=None if r is None else float(r[mask].sum()),
                 changed=None if r is None else int(((ids[method]!=ids[ASK])&mask).sum()))


def pairs(ptr,x,allowed):
    # Choose the most textually different items on each date before inspecting the reward.
    for i,(a,b)in enumerate(zip(ptr,ptr[1:])):
        if b-a<2 or not allowed[i]:continue
        # Greedy two sweeps keep memory linear on heavily reported days.
        q=x[a:b]
        j=int(np.argmin(q@q[0]));k=int(np.argmin(q@q[j]))
        if j!=k and np.linalg.norm(q[j]-q[k])>TOL:yield i,a+min(j,k),a+max(j,k)


def partition(b,view,allowed):
    r=reward(b,view);g,_=gain(b,view)
    choices=list(pairs(b['ptr'],b['v'],allowed))
    # Fixed ordering by article id. Only the relative ADVICE, not order or examples, changes by arm.
    samples=[]
    for sector in np.array_split(np.arange(len(choices)),EXAMPLES):
        if len(sector):
            i,a,c=max((choices[j]for j in sector),key=lambda p:abs(r[p[1]]-r[p[2]]))
            if abs(r[a]-r[c])>TOL:samples.append((i,a,c,float(r[a]-r[c]),float(g[a]),float(g[c])))
    return choices,samples


def snippet(b,i,k):
    t,s=b['task'],b['s'];ptr,loc=calendar(t,s);raw=load(s)
    q=b['ix'][i];ids=loc[ptr[q]:ptr[q+1]]
    ids=ids[raw['owner'][ids]==b['owner'][k]]
    assert len(ids)>0 and np.all(raw['time'][ids]==b['issued'][k])
    title=catalog(s)['tasks'][t]['rows'][b['doc'][k]]['head']
    label=versions(s)[title][WORDS]
    passage=clean(text(raw['j'][ids[0]]))
    return dict(head=' '.join(label.split()[:SAMPLE_WORDS]),lead=' '.join(passage.split()[:SAMPLE_WORDS]),
        owner=int(b['owner'][k]),issued=int(b['issued'][k]),fragment=int(raw['j'][ids[0]]))


def feedback(b,view,paid,fence):
    ok=np.isin(b['ix'],paid)
    assert np.all(b['z']['end'][b['ix'][ok]]<fence)
    cases,top=partition(b,view,ok);result=[]
    for i,a,c,m,x,y in top:
        result.append(dict(earlier=int(b['z']['times'][b['ix'][i]]),end=int(b['z']['end'][b['ix'][i]]),
             a=snippet(b,i,a),b=snippet(b,i,c),advantage=m,first=x,second=y))
    return dict(count=len(cases),present=int((ok&(b['count']>0)).sum()),until=int(fence),examples=result)


def spec():
    return dict(program=sha(Path(__file__)),archive=[sha(folder(s))for s in FITSTAGES],seed=SEED,
        seeds=list(SEEDS),per_era=EXAMPLES,max_words=SAMPLE_WORDS,precondition=sha(SETUP),
        modules=[sha(Path(m.__file__))for m in (value_articlecontrast,value_dailyoffers,value_searchrevision)])


def slot(source,view):return str(source)+'_'+view


def calculate(t):
    session={};records=[]
    if t not in informative():return session,records
    z,paid,_,fence=past(t)
    for key in channels(t):
        a=context(t,EARLY,key);b=context(t,TRAIN,key)
        before=int(min(z['times']))
        for view in READ:
            v=learn(a,view)
            records.extend(summary(b,view,v,paid))
            prior=feedback(a,view,a['ix'],before)
            later=feedback(b,view,paid,fence)
            session[slot(key,view)]=dict(source=str(key),reader=view,old=prior,new=later,signal=float(np.linalg.norm(v)))
    return session,records


@lru_cache(1)
def feedback_table():
    data=read(FROZEN)
    assert data['spec']==spec()and data['sheet']==sha(FROZEN.with_suffix('.csv'))
    return data['entries']


def run():
    tic=monotonic();h=spec()
    if FROZEN.exists():feedback_table();return
    sessions={};rows=[]
    for t in TASKS:
        sessions[t],report=calculate(t);rows.extend(report)
        print(utc(),t,len(report),round(monotonic()-tic,2),flush=True)
    publish(FROZEN,dict(spec=h,sheet=table(FROZEN.with_suffix('.csv'),rows),entries=sessions,
         utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':
    p=ArgumentParser();p.parse_args();run()
