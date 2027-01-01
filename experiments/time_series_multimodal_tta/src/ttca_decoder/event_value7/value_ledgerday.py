"""Separate predictable changes in outcome recording from actual event forecasting.

Learn the realization class from matured history. Do not hard-code a task, a calendar keyword,
a direction, or a zero-return rule. All treatments can access the same prepublished dates.
"""
from value_expansion import (IDEAS,ROOT,STAMP,informative,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,
       ArgumentParser,monotonic,utc,data,digest,DAY,HOUR,lru_cache,Counter,defaultdict,SETUP,CACHE,
       save_npz,fixed,SPEC,training,vote,stats,state,previous,history,controls,posterior,limit,clean,signature,
       moved,reach,BOUND,absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,library,
       STATION,ARTICLE,VIEW,MIN,periods,current,FOLLOW,BILLS,prior,previous_indices,CONTRACT,frequency,
       re,legacy,write,request,REVISION,SYSTEM,LIMIT,verify,CONNECTIONS,SERVICE,ALMANAC,shelf,response,schedule,
       MARKET,REGULAR,aligned,NAMES,VERSIONS,proposals,symbols,reports)
from value_antecedent import groups,feedback,examples,series
from value_expansion import facts,short
import value_expansion,value_antecedent
from value_laboratory import entries,key,raw_,DEST,DRAWS
import value_laboratory,value_almanac

TRIAL='ledgerday'
DAYLOG=ROOT/'days'
AUTO='calendar'
SOURCE='complete'
YEARS=r'\b(?:19|20)\d{2}\b'


def keywords(s):
    return set(re.findall('[a-z]{3,}',s.lower()))-{'for','the','and','officially','or'}


def grounds(text,tag):
    if re.search(YEARS,text):return False
    k=keywords(tag);w=keywords(text)
    return len(k&w)>=min(2,len(k)) and (len(k&w)/max(1,len(k))>=.5 or tag.lower()in text.lower())


def include(t,v,tag,c):
    if v==AUTO:return True
    opinion=raw_()[t].get(key('calendar',c))
    return bool(opinion and grounds(opinion[v],tag))


@lru_cache(7)
def panel(t):
    u=data(t)
    x=np.full((len(u['ids']),len(SERVICE)),np.nan)
    sent=np.zeros(x.shape,np.int64)
    for i in range(len(x)):
        if u['source'][i]=='support':continue
        for k,r in shelf(u,i).items():
            j=SERVICE.index(k)
            x[i,j]=float(response(u,i,r));sent[i,j]=r['first']
            assert 0<sent[i,j]<u['times'][i]
    return x,sent


@lru_cache(14)
def reliability(t,s):
    # Demand a resolved example in every earlier phase and unanimity across phases.
    if t not in informative():return []
    x=panel(t)[0];n=len(SERVICE);k=len(SPEC[t]['classes'])
    history_=[];y=training(t);end=limit(t,s)
    for q in previous(s):
        a=state(t,q);seen=a['ix'][a['end']<end]
        assert data(t)['end'][seen].max()<end
        history_.append((x[seen]==1.).T@np.eye(k)[y[seen]])
    counts=np.array(history_)
    out=[]
    for j in range(n):
        event=counts[:,j];prior_=event.sum(0)
        if not (event.sum(1)>0.).all() or np.count_nonzero(prior_)!=1:continue
        out.append(dict(j=j,topic=SERVICE[j],n=int(prior_.sum()),valid=int(prior_.argmax()),by_phase=event.tolist()))
    return sorted(out,key=lambda q:(-q['n'],q['j']))


@lru_cache(42)
def baseline(t,s,which=SOURCE):
    return prior(t,s,which)


def ask(t,s,v=AUTO,when='needed',which=SOURCE,channel='target'):
    z=baseline(t,s,which)
    offered=[row for row in reliability(t,s)if include(t,v,row['topic'],row['valid'])]
    if not offered:return absent(z)
    r=offered[0];c=r['valid'];j=r['j'];n=r['n']
    act=(z['pred']!=c).any(0)if when=='needed'else np.ones(len(z['ix']),bool)
    ix=z['ix']
    if channel=='previous':
        h,_=history(t,s);ix=previous_indices(h,z)
    observed=panel(t)[0][ix,j]
    seen=act&np.isfinite(observed)
    confirmed=seen&(observed==1.)&(channel!='hidden')
    # One prior pseudocount; confidence cannot reach one through this update.
    shifted=(z['p']+np.eye(z['p'].shape[-1])[c]*n)/(n+1.)
    p=np.where(confirmed[None,:,None],shifted,z['p'])
    def rep(x):return np.broadcast_to(x,z['pred'].shape).copy()
    item=dict(p=p,pred=posterior(z,p),step=np.max(abs(p-z['p']),axis=-1),
          request=rep(np.where(act,j,-1)),asked=rep(act),observed=rep(seen))
    strict(z,item);return item


def suite(t,s):
    p=dict(routine=absent(baseline(t,s,'routine')),complete=absent(baseline(t,s)))
    p.update({v:ask(t,s,v)for v in (*DRAWS,AUTO)})
    p.update(previous=ask(t,s,channel='previous'),hidden=ask(t,s,channel='hidden'),always=ask(t,s,when='always'),
         minimal=ask(t,s,which='routine'))
    return p


def settings(s):
    return dict(code=sha(Path(__file__)),base=sha(snapshot(FOLLOW,s)),calendar=sha(ALMANAC),eligibility=sha(STAMP),
       agents=sha(DEST),seed=SEED,seeds=list(SEEDS),cut={t:int(limit(t,s))for t in TASKS},
       books={t:reliability(t,s)for t in TASKS},
       imports=[sha(Path(v.__file__))for v in (value_laboratory,value_almanac)])


def log(s):
    f=DAYLOG/s/'subscriptions.json'
    if f.exists():assert read(f)['source']==sha(snapshot(TRIAL,s));return
    rows=[]
    for t in TASKS:
        z=state(t,s);u=data(t);labels=reliability(t,s);responses=result(TRIAL,t,s)
        for method in [AUTO,*DRAWS]:
            a=pick(responses,method)
            for i in np.flatnonzero(a['request'][0]>=0):
                j=int(a['request'][0,i]);ix=z['ix'][i]
                k=SERVICE[j];edition=shelf(u,ix).get(k)
                rows.append(dict(task=t,id=z['ids'][i],i=i,method=method,tag=k,cut=z['times'][i],
                     issue=edition['first']if edition else 0,hash=edition['sha']if edition else '',
                     source=edition['url']if edition else '',event=panel(t)[0][ix,j],
                     altered=int(a['step'][:,i].max()>0)))
    publish(f,dict(source=sha(snapshot(TRIAL,s)),table=table(f.with_suffix('.csv'),rows)if rows else None,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=('cal','review'));s=p.parse_args().stage
    freeze(TRIAL,s,settings(s),suite,False);log(s)
    if s=='cal':review_calibration(TRIAL)
