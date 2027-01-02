"""Query the same reports for an event and a confusable alternative. Score only mature feedback."""
from value_witnessask import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,price,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,
    ROOT,VAULT,BEFORE,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,EVENT_MIN,CLOSE_BY,DECLARED,aligned,note,model)
import value_witnessmodel,value_casebooks,value_casehistory,value_pairedask
from value_caseindex import query,statements,order
from value_casequestions import TOKEN
from itertools import combinations,permutations
import value_caseindex,value_casequestions,value_countertopic,value_incrementask
from value_witnessask import (DRAFT,IDEAS,WORDS,FIRST_MAP,MAX_SOURCES,SUBJECT,SOURCE,MATCH,TASK,SEARCH,
     ACTUAL,pair,context,terms,corpus,encode,index,first)
from value_actionloss import infer
from value_casereturn import trial_readings
from value_replyorder import evaluate_actions,price as ask_price
from value_purchases import weights,value
import value_witnessask,value_actionloss,value_casereturn,value_replyorder,value_purchases

SINGLE='first_event'
RIVAL='rival_event'
SOLO='one_issuer'
CLOCKS='nominal'
FLAT='untrained'
CONTROLS=(SINGLE,RIVAL,SOLO,CLOCKS,MISPAIRED,AVERAGE)
KEYS=(TRAINED,*CONTROLS)
TRAIL=ROOT/'older'
PROFILES=TRAIL/'examples.json'
ALL='all'
P_='proxy'
VISIBLE='acquired'


def program(issuers,i,j):
    # Keep the order for individual event, first issuer and feedback interventions.
    r=tuple(int(v)for v in issuers)
    assert len(r)and len(set(r))==len(r)and min(*r,int(i),int(j))>=0
    return (r,int(i),int(j))


def canonical(command):
    who,i,j=command
    return program(sorted(who),min(i,j),max(i,j))


def read_order(d):
    if d is None or d['collapsed']:return None
    return program(d['which'],d['i'],d['j'])


def cell(p,n):
    ok=np.isfinite(p)&np.isfinite(n)
    return np.where(ok,p-n,np.nan),ok


def pooled(a,ok):
    count=ok.sum(axis=2)
    r=np.where(ok,a,0.).sum(axis=2)/np.maximum(1,count)
    return np.where(count>0,r,np.nan)


def collect(t,menu,ix,h=0,rule=CLOSE_BY,views=KEYS):
    c=calendar(t);z=catalog(c,h);d=model(c,h)
    u=aligned(t,ix,h,rule);row=np.maximum(0,u);times=data(t)['times'][ix]
    assert np.all(z['time'][row[u>=0]]==times[u>=0])
    assert np.all(d['through'][row[u>=0]]<times[u>=0])
    n=len(ix);m=len(menu);width=max(len(item[0])for item in menu)
    who=np.full((m,width),-1,int)
    for l,(group,_,_)in enumerate(menu):who[l,:len(group)]=group
    assert np.isin(who[who>=0],scope(t)).all()
    i,j=np.asarray([r[1:]for r in menu],int).T
    assert min(i.min(),j.min())>=0 and max(i.max(),j.max())<len(z['consequences'])
    before=row[:,None,None]
    available=(u>=0)[:,None,None]&(who>=0)[None]
    observed=available&(z['when'][before,who]>0)
    seen=np.where(observed,z['when'][before,who],0)
    cost=np.where(observed,z['bill'][before,who],0)
    assert np.all(seen<times[:,None,None])
    out={}
    for name in AXES:
        if name!=TRAINED and name not in views:continue
        lhs=d[name][before,who,i[:,None]]
        rhs=d[name][before,who,j[:,None]]
        diff,ok=cell(lhs,rhs)
        ok&=observed
        # Label-only controls (i == j) have a single reading and use the same acceptance code.
        response=np.where((i==j)[None,:,None],lhs,diff)
        out[name]=pooled(response,ok)
        if name==TRAINED:
            if SINGLE in views:out[SINGLE]=pooled(lhs,ok)
            if RIVAL in views:out[RIVAL]=pooled(rhs,ok)
            if SOLO in views:out[SOLO]=pooled(response[:,:,:1],ok[:,:,:1])
            out['count']=ok.sum(2)
            out['records']=observed.sum(2)
            out['charge']=cost.sum(2)
            out['latest']=np.where(observed.any(2),np.maximum(seen.max(2),d['through'][row,None]),0)
    assert np.all(out['latest']<times[:,None])
    assert np.array_equal(out['count']>0,np.isfinite(out[TRAINED]))
    if CLOCKS in views:
        assert rule==CLOSE_BY
        stamp=aligned(t,ix,h,DECLARED)
        assert ((stamp<0)|(stamp==u)).all()
        out[CLOCKS]=np.where((stamp>=0)[:,None],out[TRAINED],np.nan)
    return out


def auxiliary(t,menu,cut):
    # Independent outcomes never enter the report at inference time. No repeated credit for a stale release.
    c=calendar(t);z=catalog(c);p=model(c)
    directory=scope(t)
    keys=set((e,i,j)for who,i,j in menu for e in who)
    saved={}
    for e in directory:
        ix=unique_past(z,e,cut)
        if len(ix):
            assert np.all(p['through'][ix]<z['time'][ix])and np.all(z['due'][ix,e]<cut)
        for k,a,b in sorted(keys):
            if k!=e:continue
            keep=np.isfinite(p[TRAINED][ix,e,a])&np.isfinite(p[TRAINED][ix,e,b])
            active=ix[keep]
            y=z['y'][active,e][:,[a,b]]
            assert np.isin(y,(0,1)).all()
            errors={s:np.square(p[s][active,e][:,[a,b]]-y).mean(axis=1)for s in AXES}
            saved[(int(e),a,b)]=(len(active),float((errors[AVERAGE]-errors[TRAINED]).sum()),
                float((errors[MISPAIRED]-errors[TRAINED]).sum()),int(z['due'][active,e].max(initial=0)))
    result_=[]
    for group,a,b in menu:
        rows=[saved[e,a,b]for e in group]
        n=sum(r[0]for r in rows)
        result_.append(dict(aux_count=n,aux_rate=sum(r[1]for r in rows)/max(1,n),
                 aux_false=sum(r[2]for r in rows)/max(1,n),through=max(r[3]for r in rows)))
    return result_


def choices(t):
    c=catalog(calendar(t));who=scope(t)
    pairs=list(combinations(range(len(c['consequences'])),2))
    groups=[(e,)for e in who]+[tuple(sorted(who))]
    return [program(g,i,j)for g in groups for i,j in pairs]


def feedback(t):
    z=combine(t);menu=choices(t);d=catalog(calendar(t))
    x=collect(t,menu,z['ix'],views=(TRAINED,))
    detail=trial_readings(z,x[TRAINED],0)
    idx=detail['index'];a=subset_(z,idx)
    cut=prior(t,TRAIN)['times'].min()
    assert np.all(a['end']<cut)
    external=auxiliary(t,menu,cut)
    rows=[]
    for l,cmd in enumerate(menu):
        who,i,j=cmd
        rows.append(dict(task=t,issuer=who[0]if len(who)==1 else -1,one=i,other=j,n=len(idx),
           eligible=int(detail['active'][:,l].sum()),brier=float(detail['brier'][:,l].sum()),
           net=float(detail['net'][:,l].sum()),**external[l]))
    return rows


def settings():
    return dict(source=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),current=value_witnessask.config(),
         control='all distinct single sources then all combined, paired event difference',
         manifests={c:sha(note(c,0))for c in PANEL},methods=list(KEYS),
         scripts=[sha(Path(m.__file__))for m in (value_actionloss,value_casereturn,value_replyorder,value_purchases)])


@lru_cache(1)
def records():
    tic=monotonic();spec=settings()
    if not PROFILES.exists():
        items={};data_=[]
        for t in TASKS:
            if t not in eligible():continue
            f=TRAIL/(t+'.json')
            if not f.exists():
                row=feedback(t)
                publish(f,dict(spec=spec,items=row,key=digest(row)))
            d=read(f);assert d['spec']==spec and d['key']==digest(d['items'])
            items[t]=sha(f);data_.extend(d['items'])
            print(utc(),t,len(d['items']),round(monotonic()-tic,1),flush=True)
        publish(PROFILES,dict(config=spec,files=items,table=table(PROFILES.with_suffix('.csv'),data_),
                              seconds=monotonic()-tic,utc=utc()))
    a=read(PROFILES)
    assert a['config']==spec and a['table']==sha(PROFILES.with_suffix('.csv'))
    out={}
    for t,v in a['files'].items():
        path=TRAIL/(t+'.json');assert sha(path)==v
        rows=read(path)['items']
        out[t]={(d['issuer'],d['one'],d['other']):d for d in rows}
        assert len(out[t])==len(rows)
    return out


if __name__=='__main__':
    ArgumentParser().parse_args()
    print(utc(),sum(len(v)for v in records().values()))
