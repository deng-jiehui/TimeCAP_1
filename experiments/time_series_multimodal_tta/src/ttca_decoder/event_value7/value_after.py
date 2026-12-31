"""Estimate the value of changing the prior after reading the one returned report, including a zero step."""
from value_consequence import (TASKS,SEED,SEEDS,SPEC,SETUP,HOME,np,Path,
         features,history,similarity,credits,confidence,SIZES,OUT,condition,revision,posterior,
         lru_cache,utc,monotonic,publish,table,sha,read,digest,Counter,EPS,WEIGHT,ACTIONS,
         source_free,BASE,ledger,limit,strict,training,brier,defaultdict,ArgumentParser,manifest,flag)
from value_mission import advice,premises,location,TARGET,archive,dest,NAME
from value_opening import views,action,choose,absent,merge,grounded,basis,DEFAULT
from value_dispatch import library
from value_check import metrics
from value_trials import freeze,review_calibration
from value_literal import require
import value_consequence
import value_mission

DIRECTORY=HOME/'audit'
METHODS=('accept','retain','relevance','local','conditional','fraction','additional')
SPLITS=('cal','review')
STRENGTH=.5
BAND=2.


@lru_cache(256)
def sample(t,stage,key):
    a=history(t,stage,key)
    if a is None:return None
    assert a['end'].max()<limit(t,stage)
    return a


def matched(t,stage,z,guide):
    """Simulate exact title resolution at the given clock. No outcome or score is available to this lookup."""
    documents=np.full((len(z['ids']),1),'',dtype='U72')
    passages=np.full_like(documents,'')
    book=library()
    for i,r in enumerate(guide):
        assert str(z['ids'][i])==r['id']and z['times'][i]==r['when']
        doc=book['index'][r['id']].get(r['source'])
        if doc is None:continue
        item=book['facts'][doc]
        assert item['source']==r['source']and item['when']<r['when']
        documents[i,0]=doc
        passages[i,0]=item['text']
        assert documents[i,0]==doc and passages[i,0]==item['text']
    wording=np.asarray([r['topic']for r in guide])[:,None]
    pulled=dict(z,doc=documents,wording=wording)
    return pulled,grounded(t,stage,documents,passages)


def same_state(z,idx):
    return {k:z[k][:,idx]for k in ('p','pred','off','slope')}


def gates(a,state,signal,kind):
    """Example-level pre/post features share a clock. Outcomes come only from the older sample."""
    x,_,_=value_consequence.responses(a,kind)
    rewards=credits(a,kind)
    history_w=similarity(state,features(a))
    similarity_w=similarity(signal,x,BAND)
    w=history_w*similarity_w
    paid=confidence(w,rewards['direct'])
    excess=confidence(w,rewards['value'])
    accept=np.full(len(state),STRENGTH)
    local=np.where(confidence(history_w,rewards['direct'])>0,STRENGTH,0.)
    authorized=np.where(paid>0.,STRENGTH,0.)
    incremental=np.where((excess>0.)&(paid>0.),STRENGTH,0.)
    rates=np.asarray(SIZES)
    benefit=[]
    for rate in rates:
        q=condition(a['p'],x,rate)
        u=(brier(a['p'],a['y'])-brier(q,a['y'])).mean(0)
        benefit.append(confidence(w,u))
    schedule=rates[np.argmax(np.stack(benefit),axis=0)]
    return dict(accept=accept,retain=np.zeros_like(accept),relevance=accept.copy(),
           local=local,conditional=authorized,fraction=schedule,additional=incremental)


def answer(t,stage,z,facts,col,schedule=None,kind='innovation',variant='current'):
    """A single intervention at a single publication. Other candidates' values are never read."""
    x=np.arange(len(z['ids']))
    scheduled=np.ones_like(x,bool)if schedule is None else np.array(schedule,bool)
    asked,issued,received=choose(z,col,scheduled)
    assert (issued==issued[[0]]).all()
    j=issued[0].clip(min=0)
    delivered=received[0]&facts['matched'][x,j]
    tags=np.where(delivered,facts['source'][x,j],'')
    p=z['p']
    d=np.zeros_like(p[0])
    cost={k:np.zeros(len(x))for k in METHODS}
    why=np.full(len(x),'no measurement',dtype=object)
    why[~scheduled]='not asked'
    why[scheduled&(issued[0]<0)]='no request'
    why[(issued[0]>=0)&~received[0]]='no result'
    kinds=np.broadcast_to(np.asarray(kind),len(x))
    eligible=premises(t)
    for source in sorted(set(tags)-{''}):
        a=sample(t,stage,source)
        valid=bool(eligible.get(source,{}).get('admit'))
        if a is None:
            why[tags==source]='no precedent'
            continue
        for how in set(kinds[tags==source]):
            subset=np.flatnonzero((tags==source)&(kinds==how))
            if how not in ACTIONS:continue
            why[subset]='eligible'if valid else 'relevance'
            if variant=='prior':
                seen=facts['prior'][subset,j[subset]]
                why[subset[~seen]]='no earlier receipt'
                subset=subset[seen]
            if not len(subset):continue
            if variant=='expected':
                delta=facts['expected'][subset,j[subset]]if how=='direction'else np.zeros_like(d[subset])
            else:
                assert variant in ('current','prior')
                delta=facts[how][subset,j[subset],int(variant=='prior')]
            signal=revision(p[:,subset],delta,1.)
            d[subset]=signal
            local=gates(a,features(same_state(z,subset)),signal,how)
            for m,rate in local.items():
                if valid or m=='accept':
                    cost[m][subset]=np.where(np.any(signal!=0.,axis=1),rate,0.)
    out={}
    for method,r in cost.items():
        rate=np.broadcast_to(r,p.shape[:-1])
        q=condition(p,d,rate)
        trial=dict(p=q,pred=posterior(z,q),asked=asked,request=issued,observed=received,step=rate)
        strict(z,trial)
        out[method]=trial
    return out,dict(matched=delivered,reasons=why,topic=tags)


def diagnosis(stage='cal'):
    assert stage=='cal'
    path=DIRECTORY/'resolved.json'
    start=monotonic()
    cfg=dict(code=sha(Path(__file__)),agent=sha(Path(value_mission.__file__)),admission=sha(TARGET),
       history=sha(location(stage)),release=sha(flag(stage)),calibration=stage,premise=require())
    if path.exists():
        assert read(path)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    results=defaultdict(list)
    tasks=[]
    for t in TASKS:
        z=source_free(t,stage,BASE)
        y=training(t)[z['ix']]
        raw=metrics(z,y,z['pred'],z['p'])
        for branch in ('events','identity','unfiltered','permutation'):
            guide=advice(t,stage,branch)
            current,claims=matched(t,stage,z,guide)
            outcomes=[g['request']for g in guide]
            for skip in (True,False):
                for kind in (*ACTIONS,'policy'):
                    for version in ('current','prior','expected')if branch=='events' and skip else ('current',):
                        decision=[g['mechanism']for g in guide]if kind=='policy'else kind
                        arms,meta=answer(t,stage,current,claims,0,outcomes if skip else None,decision,version)
                        for gate,item in arms.items():
                            stat=metrics(z,y,item['pred'],item['p'])
                            key=branch,skip,kind,version,gate
                            active=item['pred']!=z['pred']
                            row=dict(task=t,branch=branch,skip=skip,kind=kind,version=version,gate=gate,**stat,
                                   diff=stat['macro_f1']-raw['macro_f1'],brier_gain=raw['brier']-stat['brier'],
                                   raw=raw['macro_f1'],n=len(y),attempt=int(item['asked'][0].sum()),
                                   observed=int(item['observed'][0].sum()),changed=int(active.sum()),
                                   fixed=int((active&(item['pred']==y)).sum()),harmed=int((active&(z['pred']==y)).sum()),
                                   accepted=int((item['step'][0]>0).sum()))
                            tasks.append(row)
                            results[key].append(row)
    summary=[]
    for (branch,skip,k,v,mode),rows in results.items():
        assert len(rows)==len(TASKS)
        r=dict(branch=branch,skip=skip,kind=k,version=v,gate=mode)
        for x in ('macro_f1','auroc','brier','brier_gain','diff'):r[x]=np.mean([z[x]for z in rows])
        for x in ('attempt','accepted','fixed','harmed','changed','observed'):r[x]=sum(z[x]for z in rows)
        summary.append(r)
    summary.sort(key=lambda r:(-r['macro_f1'],-r['auroc']))
    for k in (*ACTIONS,'policy'):
        valid=[r for r in summary if r['branch']=='events'and r['skip']and r['kind']==k and r['version']=='current']
        print(k,[(r['gate'],round(100*r['diff'],3),r['fixed'],r['harmed'])for r in valid])
    files={name:table(path.parent/(name+'.csv'),rows)for name,rows in [('resolved',summary),('resolved_tasks',tasks)]}
    publish(path,dict(spec=cfg,files=files,utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':diagnosis()
