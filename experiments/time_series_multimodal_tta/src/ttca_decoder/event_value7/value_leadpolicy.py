"""Can query-led evidence improve the original decision within the same one-lookup budget?"""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_last import receipt as records
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_partition import (load as terms,mark as inventory,inventory as sources,brief)
from value_purchasestudy import TRIAL as OLDER
from value_stipulate import TRIAL as AUTOMATIC
from value_skills import logits
from scipy.special import softmax
from itertools import product,chain
import value_assimilate,value_trials,value_last,value_partition,value_repoll,value_backcast
from value_vicinity import (INDEX,ROOM,load as extensions,RULES,ORIGINAL,OLDER as BUFFER,
   NAME as METAR,TFX)
from value_outreach import FILE,CASES,PLAN,plans_ as enquiries,VERSUS
from value_pagefit import (reading as existing,mark as fitted,block,rolling,old_state,before,
    HORIZONS,TRACK,CLIP as CLAMP)
from value_pageledger import revised,score,LOG
from value_sensors import merge
import value_vicinity,value_pagefit,value_pageledger,value_outreach
import value_sensors
from value_data import fixed
from collections import OrderedDict
from hashlib import sha256
import re
from value_vicinity_read import extra,full,dossier
from value_precursor import vi,query as vectorize,storage,Vectors,sqlite3,closing,META,DB
from value_voices import signature,words
from value_outreach import POINTS
import value_vicinity_read,value_precursor,value_voices
from value_leadbank import ROOT,LIST,menu,descriptive,resolved,QUESTIONS,TAKE
from value_reportcheck import (Model,REVISION,SYSTEM,LIMIT,flock,LOCK_EX,LOCK_NB,hardware,ExitStack,
    write,request,w,VETO,FINISH,clean,MODEL_CACHE,opinion)
import value_relay,value_reportcheck,value_leadbank
from value_leadjudge import BODY as JUDGED,verdict,EXACT,RELATED,ANY
from value_firmness import PRIMARY,INCUMBENT,PRIOR,origin as reference
from value_purchases import weights,ENOUGH
from value_pagebid import credits,worth,deliver,SCORE,SKILL,VERSIONS
import value_leadjudge,value_pagebid,value_purchases,value_firmness

BANK=ROOT/'feedback'
MARK=BANK/'complete.json'
SUBJECT=VERSUS[1]
AUTO='automated'
INC='archive'
TRIAL='leadpolicy'
BILL=ROOT/'bills'
TARGETS=(PRIMARY,PRIOR,INCUMBENT)
NEW='change'
OLD='previous'
GAP='delayed'
BLANK='masked'
PAY='paid'
SHUFFLE='drift'
QUOTE=['brier','net','logloss','moved','fixes','harms']


def energy(t):
    z=state(t,TRAIN);meta,d=full(t,TRAIN)
    j=np.flatnonzero(z['end']<state(t,CLOSE)['times'].min())
    active={k:z[k][:,j]for k in ['p','pred','off','slope']}
    m=len(meta)
    q=dict(ix=j,prob=active['p'].mean(0),rows=z['ids'][j],end=z['end'][j])
    if not m:return q,[]
    assert meta==menu(t)
    y=training(t)[z['ix'][j]]
    usable=d['usable'][j]
    weight=credits(d['id'][j],usable,VERSIONS)
    q.update(credit=weight,change=d['change'][j],seen=usable,answers=d['id'][j])
    trace=defaultdict(dict)
    for key in (NEW,OLD,GAP):
        raw=np.where(usable[:,:,None],d[key][j],0.)
        p,a=revised(active,raw,d['scale'][j],LOG)
        s=score(active,y,p,a)
        for k in QUOTE:
            q[key+'_'+k]=weight*s[k]
            trace[key][k]=q[key+'_'+k].sum(0)
    entries=[]
    for k,r in enumerate(meta):
        entries.append(dict(task=t,issuer=r['issuer'],title=r['title'],index=k,code=r['topic'],tariff=r['expense'],
          axis=r['axis'],responses=int(usable[:,k].sum()),versions=int(round(weight[:,k].sum())),
          **{v+'_'+l:float(y_[k])for v,x in trace.items()for l,y_ in x.items()}))
    return q,entries


def spec():
    return dict(code=sha(Path(__file__)),spoken=sha(FILE),limitation=sha(JUDGED),index=sha(LIST),
      new=sha(dossier(TRAIN)),issued=sha(fitted(TRAIN)),cut=sha(records(CLOSE)),batch=sha(SETUP),
      seed=SEED,seeds=list(SEEDS),support=ENOUGH,fit=sha(STAMP),algorithms=[sha(Path(k.__file__))for k in
       (value_pagebid,value_purchases,value_leadjudge,value_vicinity_read,value_pageledger,value_firmness)])


def prepare():
    tic=monotonic();cfg=spec()
    if MARK.exists():
        assert read(MARK)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    rows=[];files={}
    for t in TASKS:
        path=BANK/(t+'.json');dest=path.with_suffix('.npz')
        if not path.exists():
            v,r=energy(t)
            publish(path,dict(spec=cfg,info=r,sha=save_npz(dest,**v)))
        info=read(path)
        assert info['spec']==cfg and info['sha']==sha(dest)
        files[t]=sha(path);rows.extend(info['info'])
    publish(MARK,dict(spec=cfg,files=files,table=table(MARK.with_suffix('.csv'),rows),
                      utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def history_(t):
    meta=read(MARK)
    assert meta['spec']==spec()
    p=BANK/(t+'.json');f=p.with_suffix('.npz')
    assert sha(p)==meta['files'][t]and sha(f)==read(p)['sha']
    with np.load(f,allow_pickle=False)as raw:return dict(raw)


def estimate(t,z,shift=False):
    meta=menu(t);u=history_(t)
    assert np.max(u['end'])<np.min(z['times'])
    p=z['p'].mean(0);n=len(p)
    cost=np.array([r['expense']for r in meta],int)
    assert np.all(cost>0)
    if not meta:return dict(n=n,m=0,cost=cost)
    local=weights(p,u['prob'])
    shift_=(len(u['prob'])//2 if shift else 0)
    scores={k:np.roll(u[NEW+'_'+k],shift_,axis=0)for k in QUOTE}
    info=dict(advice=scores,credit=u['credit'])
    utility=worth(local,info,SCORE)
    pooled=worth(np.ones((1,len(u['prob']))),info,SCORE)
    value=np.sqrt(utility*pooled)
    return dict(n=n,m=len(meta),cost=cost,new=np.array([r['topic']in (METAR,TFX)for r in meta]),p=p,old=u,q=verdict()[t],score=value,weights=local,advice=scores,
            pooled=np.broadcast_to(pooled,value.shape),first=vote(z['pred'],p.shape[-1]))


def candidate(d,name,rank,hard=False,pooled=False,requested=None):
    n=d['n'];m=d['m'];cost=d['cost']
    pos=np.full(n,-1,int);at=np.full(n,-1,int);idx=np.arange(n)
    result=dict(index=pos,query=at,pay=np.zeros(n,int),good=np.zeros(n,bool))
    if not m:return result
    utility=d['pooled'if pooled else 'score']
    access=np.zeros((n,m));qno=np.full((n,m),-1,int)
    if name in (AUTO,INC):
        access[:]=1.
        if name==INC:access[:,d['new']]=0.
    else:
        for q,row in enumerate(d['q']):
            if row['variant']!=name or row['action']!='search':continue
            possible=d['first']==row['prior']
            aim=d['p'][:,row['side']]
            for j,doc in enumerate(row['matches']):
                k=doc['index']
                evaluation=doc[rank]
                h=possible*aim*(1.+doc['direct'])*evaluation/(1.+j)
                take=h>access[:,k]
                access[take,k]=h[take];qno[take,k]=q
    if requested is not None:
        assert name==AUTO
        access=np.where(requested[:,None]==cost[None],access,0.)
    valid=(access>0.)
    rank_=np.where(valid,access*utility,-np.inf)
    preferred=np.argmax(rank_,axis=1)
    effect=rank_[idx,preferred]>EPSILON
    issue=effect.copy()
    if requested is not None or hard:
        # Tie-break using retrieval quality, without peeking at availability. Free to keep the base.
        other=np.argmax(access,1)
        preferred=np.where(effect,preferred,other)
        issue=valid.any(1)
    pos[issue]=preferred[issue]
    at[issue]=qno[idx,preferred][issue]
    result['pay'][issue]=cost[preferred[issue]]
    result['good']=effect
    if requested is not None:np.testing.assert_equal(result['pay'],requested)
    return result


def decide(d,j,change):
    # Only after acquiring the observation can the learned gain of its direction be used.
    h=d['old'];aligned=(h['change'][:,j].transpose(1,0,2)*change[:,None]).sum(-1)>EPSILON
    w=aligned*d['weights']
    out={tag:(w*d['advice'][tag][:,j].T).sum(1)for tag in ('brier','net')}
    return ((out['brier']>EPSILON)&(out['net']>=-EPSILON)&
              ((aligned*h['credit'][:,j].T).sum(1)>=ENOUGH-EPSILON))


def perform(t,s,z,d,action,override=None,force=False,kind=NEW,prepaid=False):
    route=action['index'];n=len(route)
    log=dict(action,observed=np.zeros(n,bool),adopt=np.zeros(n,bool),
        receipt=np.full(n,'',dtype='U128'),stamp=np.zeros(n,dtype=np.int64))
    issued=route>=0
    if not issued.any():return absent(z),log
    _,raw=full(t,s)
    i=np.arange(n);hits=raw['observed'][i,route]&issued
    yes=raw['usable'][i,route]&hits
    raw_move=raw[NEW][i,route]
    take=decide(d,route,raw_move)
    if force:take=np.ones(n,bool)
    if prepaid:take&=action['good']
    if override is not None:take=override
    apply_=take&yes
    val=np.zeros_like(raw_move)if kind==BLANK else raw[kind][i,route]
    effective=np.where(apply_[:,None],val,0.)
    p=revised(z,effective[:,None],raw['scale'],LOG)[0][:,:,0]
    log.update(observed=hits,adopt=apply_,receipt=np.where(hits,raw['id'][i,route],''),
        stamp=np.where(hits,raw['stamp'][i,route],0))
    assert np.all(log['stamp']<z['times'])
    return deliver(z,route,hits,p),log


def methods():
    yield 'asked',SUBJECT,RELATED,{}
    for name in QUESTIONS:
        if name==SUBJECT:continue
        yield name,name,RELATED,{}
    yield 'literal',SUBJECT,ANY,{}
    yield 'precise',SUBJECT,EXACT,{}
    yield 'global',SUBJECT,RELATED,dict(pooled=True)
    yield 'old_auto',INC,ANY,{}
    yield 'auto',AUTO,ANY,{}
    yield 'paid',AUTO,ANY,dict(prepaid=True)
    yield 'pooled_auto',AUTO,ANY,dict(pooled=True)
    yield 'paid_pooled',AUTO,ANY,dict(pooled=True,prepaid=True)
    yield 'always',SUBJECT,RELATED,dict(hard=True)
    yield 'no_keep',SUBJECT,RELATED,dict(force=True)
    yield 'no_gate',SUBJECT,RELATED,dict(force=True,hard=True)
    yield 'displace',SUBJECT,RELATED,dict(shift=True)
    for kind in (GAP,BLANK,OLD):yield kind,SUBJECT,RELATED,dict(kind=kind)


def setting(s):
    return dict(inputs=sha(MARK),clock=s,added=sha(dossier(s)),incumbent=sha(fitted(s)),code=sha(Path(__file__)),
      test=[[k,n,m,r]for k,n,m,r in methods()],baselines=[sha(snapshot(k,s))for k in (AUTOMATIC,OLDER)])


def suite(t,s):
    start=monotonic();arms={};bills={}
    for key in TARGETS:
        z=reference(t,s,key);arms[key]=absent(z)
        d=estimate(t,z);changed=estimate(t,z,True)
        previous=None
        prefix=''if key==PRIMARY else key+'_'
        for label,style,which,opts in methods():
            info=changed if opts.get('shift')else d
            match=opts.get('prepaid',False)
            locked='kind'in opts
            route=candidate(info,style,which,opts.get('hard',False),opts.get('pooled',False),
                   previous['pay']if match else None)
            output,cost=perform(t,s,z,info,route,previous['adopt']if locked else None,
                     opts.get('force',False),opts.get('kind',NEW),match)
            if previous is None:previous=cost
            if match or locked:np.testing.assert_equal(cost['pay'],previous['pay'])
            if locked:
                for k in ('index','query','adopt'):np.testing.assert_equal(cost[k],previous[k])
            if label==BLANK:np.testing.assert_equal(z['p'],output['p'])
            arms[prefix+label]=output
            bills[prefix+label]=cost
    q=BILL/s/(t+'.npz')
    bundle={k:np.stack([r[k]for r in bills.values()])for k in next(iter(bills.values()))}
    receipt=save_npz(q,**bundle)
    f=q.with_suffix('.json')
    spec_=dict(spec=setting(s),files=receipt,arms=list(bills))
    if not f.exists():publish(f,spec_)
    else:assert read(f)==spec_
    print(utc(),s,t,len(arms),round(monotonic()-start,1),flush=True)
    return arms


def cost(t,s,k):
    path=BILL/s/(t+'.json');v=read(path)
    assert v['spec']==setting(s) and sha(path.with_suffix('.npz'))==v['files']
    a=v['arms'].index(k)
    with np.load(path.with_suffix('.npz'),allow_pickle=False)as data_:
        return {k:y[a]for k,y in data_.items()}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(TRAIN,*PHASES))
    s=p.parse_args().stage
    if s==TRAIN:prepare()
    else:
        freeze(TRIAL,s,setting(s),suite,False)
        if s==CLOSE:review_calibration(TRIAL)
