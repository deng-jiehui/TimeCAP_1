"""Can a reader find the evidence named *before* submitting a query in its one returned passage?"""
from value_data import (OUT,TASKS,SEEDS,SPEC,read,sha,publish,digest,np,Path,table,utc,
                        monotonic,Counter,ArgumentParser,training,defaultdict)
from value_goal import proposals,result,words
from value_unique import schedule,numeric,innovation,revision
from value_facttrial import WRITTEN,DIRECT,ROUTES,prior
from value_views import unified,BASE,mark
from value_contrast import condition
from value_panel import posterior
from value_trials import absent,freeze,review_calibration,strict
from value_check import metrics
from value_triggers import experience,topics

HERE=OUT/'catalogue/fulfilled'


def confirm(t,stage,proposal,stream,text):
    """Exact independent evidence only for measurements. Phrase overlap is a retrieval proxy."""
    if not proposal:return None,False,False
    _,k,request,kind,_=proposal
    match=k==stream
    if kind=='phrase':
        context=experience(stage)[t]['history'][k]
        labels={q for q,w in context['terms'] if q in request and w>0}
        return None,match,match and bool(labels&topics(text))
    assert kind=='measurement'
    model=next(d for d in schedule(stage)[t]['observed']['best']
          if d['source']==k and request.endswith(' '.join(d['key'].split()[1:-1])))
    val=numeric(text).get(model['key'])
    return ((model,val) if val is not None and match else None),match,match and val is not None


def declared(t,stage,z,names,j):
    targets=proposals(stage)
    stats=Counter()
    delta=np.zeros_like(z['p'].mean(0))
    visited=set()
    for i,uid in enumerate(z['ids']):
        r=targets[uid]
        if not r['candidates']:continue
        suggestion=r['candidates'][0]
        kind=suggestion[3]
        stats[kind]+=1
        stream=z['stream'][i,j]
        payload=z['passage'][i,j]
        resolved,same,found=confirm(t,stage,suggestion,stream,payload)
        stats[kind+'_topic']+=int(same)
        stats[kind+'_present']+=int(found)
        if resolved is None:continue
        witness=z['issuer'][i,j],int(z['time'][i,j])
        assert witness[1]<z['times'][i]
        if witness in visited:continue
        visited.add(witness)
        m,x=resolved
        delta[i]=innovation(z['p'][:,i].mean(0)[None],np.array([x]),m['complete'])[0]
        stats['used']+=1
    return stats,delta


def move(z,j,d,tau,mask,stale=False):
    got=mask&(z['doc'][:,j]!='')
    ix=np.full_like(z['pred'],j)
    observed=np.broadcast_to(got,ix.shape)
    signaled=got&np.any(d!=0,axis=-1)
    if stale:
        prev=np.searchsorted(z['times'],z['times'],side='left')-1
        d=np.where((prev>=0)[:,None],d[np.maximum(prev,0)],0.)
    use=np.broadcast_to(signaled&np.any(d!=0,axis=-1),ix.shape)
    q=condition(z['p'],revision(z['p'],d,tau),use.astype(float))
    a=posterior(z,q)
    item=dict(p=q,pred=a,asked=np.broadcast_to(mask,ix.shape),observed=observed,
              request=np.where(mask,ix,-1),step=np.where(use,tau,0.))
    strict(z,item)
    return item


def get(t,stage,z,names):
    send=np.array([proposals(stage)[uid]['status']=='search' for uid in z['ids']])
    support=np.array([any(v[3]=='measurement'for v in proposals(stage)[uid]['candidates'][:1])for uid in z['ids']])
    for name in ROUTES:
        j=names.index(name)
        cost,q=declared(t,stage,z,names,j)
        mask=send&support&(z['wording'][:,j]!='')
        yield name,j,mask,q,cost


def collect(t,stage):
    z,names=unified(t,stage,('facts',))
    columns=list(get(t,stage,z,names))
    arms={}
    for power,label in ((1.,'raw_'),(1.5,'sharp_')):
        base=prior(z,power)
        arms[label+'base']=absent(base)
        for name,j,mask,d,_ in columns:
            arms[label+name]=move(base,j,d,1.,mask)
            if name in (WRITTEN,DIRECT):
                arms[label+name+'_stale']=move(base,j,d,1.,mask,True)
    return arms


def audit(stage,spec):
    tic=monotonic()
    dest=HERE/stage/'audit.json'
    if dest.exists():
        assert read(dest)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    counts=[];summary=defaultdict(Counter)
    keys='measurement measurement_topic measurement_present used phrase phrase_topic phrase_present'.split()
    for t in TASKS:
        z,names=unified(t,stage,('facts',))
        for name,j,mask,d,c in get(t,stage,z,names):
            counts.append(dict(task=t,query=name,**{k:c[k]for k in keys}))
            summary[name].update(c)
    for name,c in summary.items():print(name,*(c[k]for k in keys))
    publish(dest,dict(spec=spec,counts=table(dest.with_suffix('.csv'),counts),totals=summary,
                        seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    stage=p.parse_args().stage
    spec=dict(prompts=sha(result(stage)),code=sha(Path(__file__)),seed=list(SEEDS),
              reads=[sha(mark(stage,k))for k in (BASE,'facts')],target='first only')
    audit(stage,spec)
    freeze('named',stage,spec,collect,restrict=False)
    if stage=='cal':review_calibration('named')
