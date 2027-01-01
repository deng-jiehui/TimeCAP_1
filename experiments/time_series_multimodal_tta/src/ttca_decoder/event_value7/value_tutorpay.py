"""A present-day observation can be purchased and then rejected. Price both choices before deployment."""
from value_immediate import (ROOT,OUT,SEED,SEEDS,TASKS,Path,read,sha,publish,table,np,ArgumentParser,
      monotonic,utc,data,digest,DAY,lru_cache,Counter,defaultdict,SETUP,CACHE,save_npz,fixed,SPEC,training,vote,
      stats,state,previous,history,controls,posterior,limit,clean,signature,eligible,moved,reach,BOUND,
      absent,strict,freeze,review_calibration,pick,result,snapshot,delivery,LAYER,GUIDE,WITNESS,TERM,WEEKLY,
      PATCH,DRAIN,BULLETIN,SERIES,SLICE,MIN,EPS,STAGES,DEPLOY,document,DONE,catalogue,query,
      BOOK,STYLES,BASIC,RIDGE,NORM,CONTEXT,DURATION,mark as sensors,load,changes,bounded)
from value_foregone import worth,prices,report,file as ledger,role,current,periods,FIELDS,LEXICAL
from value_turnstile import (FOLDER,PROPOSALS,AUTO,LEVELS,N,VARIETY,HINTS,pair,pairs,describe,rank,
        evidence,heading,brief,jobs,path as written,config as author,questions,re)
from value_turnquery import (span,qualifier,file as matchfile,links,MODES)
from value_subevent import (mark as rights,verify,evidence as restricted,MODES as SUB,PRIOR,KEYS,outcomes,channel,transfer)
from value_turntrade import (TRIAL as parent,directory,apply,rank_options,plan,DEFAULT,RULE,READ,SOURCE)
from value_tutor import (STUDY,METHODS,LINES,RULES,terms,file as drafts,drafted,cfg as promptspec,parse as split)
from value_turntrade import explicit
from value_precursor import vi,query as vectorize,storage,Vectors,sqlite3,closing,META,DB
from value_tutorlink import (ALL,FIXED,file as index,mapping)
from value_subcontrast import responses
from value_foregone import profit
import value_tutorlink,value_foregone,value_subcontrast

ROOT_=STUDY/'bids'
MODES=('primary','corroborate','minimum','both','opposed','verify','secondary','none')
KIND='subset'
MAIN='corroborate'
AGENT='reward'
SIZE=1.e-9


def combine(z,first,more,required,seen,mode):
    if mode=='none':return np.zeros_like(first)
    if mode=='primary':return first
    a,b=current(z);i=np.arange(len(a))
    def gap(x):return x[i,a]-x[i,b]
    u=gap(first);v=gap(more)
    agree=u*v>0.
    if mode=='both':delta=.5*(first+more)
    elif mode=='verify':delta=np.where(agree[:,None],first,0.)
    elif mode=='secondary':delta=more
    elif mode=='opposed':delta=np.where((~agree)[:,None],first,0.)
    elif mode=='minimum':
        amount=np.minimum(1.,abs(v)/np.maximum(SIZE,abs(u)))
        delta=np.where(agree[:,None],amount[:,None]*first,0.)
    elif mode=='corroborate':delta=np.where(agree[:,None],.5*(first+more),0.)
    else:raise ValueError(mode)
    active=required&seen
    return np.where(required[:,None],np.where(active[:,None],delta,0.),first)


@lru_cache(32)
def registry(t,s):
    return {(r['pair'],r['method']):r for r in mapping(s)[t]}


def issue(t,s,q,method,mode=MAIN,reader=KIND,aux='second',old=0):
    z,d=load(t,q);a,b=current(z)
    rows=registry(t,s);keys=[pair(i,j)for i,j in zip(a,b,strict=True)]
    info=[rows[key,method]for key in keys]
    primary=np.array([r['choice']for r in info]);secondary=np.array([r[aux]for r in info])
    requested=np.array([r['status']=='search'for r in info])
    i=np.arange(len(a));j=primary.clip(min=0);k=secondary.clip(min=0)
    delta,present=responses(t,q,reader,old)
    available=present[i,j]&(primary>=0)
    required=(secondary>=0)&(mode not in ('primary','none'))
    answered=present[i,k]&required
    same=np.array([r['receipt']for r in d['options']])
    assert not np.any(required&(same[j]!=same[k]))
    response=combine(z,delta[i,j],delta[i,k],required,answered,mode)
    response=np.where(available[:,None],response,0.)
    assert np.isfinite(response).all()and np.ptp(response,axis=-1).max()<=BOUND+1.e-6
    return dict(key=np.array(keys),idx=primary,secondary=secondary,asked=requested,observed=available,
                needs_check=required,checked=answered,delta=response)


def settle(t,s,q,method,mode,reader,aux):
    z,d=load(t,q)
    now=issue(t,s,q,method,mode,reader,aux)
    lag=issue(t,s,q,method,mode,reader,aux,old=1)
    ok=z['end']<limit(t,s)
    assert max(z['end'][ok])<limit(t,s)
    y=training(t)[z['ix'][ok]]
    subsets=['all']+[pair(a,b)for a,b in pairs(t)]
    groups=np.stack([np.ones(len(ok),bool)if k=='all'else now['key']==k for k in subsets],1)
    active=groups&reach(z)[:,None]
    mask=now['observed'][:,None]&active
    delayed=lag['observed'][:,None]&active
    shift=now['delta'][:,None,:]*mask[...,None]
    old=lag['delta'][:,None,:]*delayed[...,None]
    total=outcomes(z,y,shift,mask,ok)
    a=profit(z,shift,ok,y);b=profit(z,old,ok,y)
    np.testing.assert_allclose(a.sum(0),total[:,KEYS.index('g')],atol=1.e-9)
    same=(mask&delayed)[ok]
    latest=((a-b)*same).sum(0)
    left,right=np.array_split(a,2)
    rows=[]
    for j,key in enumerate(subsets):
        rows.append(dict(task=t,origin=q,method=method,mode=mode,reader=reader,aux=aux,pair=key,
                    size=int(ok.sum()),lag=float(b[:,j].sum()),paired=float(latest[j]),
                    early=float(left[:,j].sum()),late=float(right[:,j].sum()),
                    **dict(zip(KEYS,map(float,total[j]),strict=True))))
    return rows


def experiments():
    for name in ALL:
        for mode in (MAIN,'primary','both','minimum','verify'):
            yield name,mode,KIND,'second'
        for style in ('direct','typed','combined'):
            yield name,MAIN,style,'second'
        if name in METHODS:
            for aux in ('auto','near'):yield name,MAIN,KIND,aux


def mark(s):return ROOT_/(s+'.json')


def config(s):
    return dict(code=sha(Path(__file__)),stage=s,queries=sha(index(s)),tables=[sha(rights(q))for q in periods(s)],
               seed=SEED,seeds=list(SEEDS),members=sorted(eligible()),design=[list(r)for r in experiments()],
               parents=[sha(Path(m.__file__))for m in (value_tutorlink,value_foregone,value_subcontrast)])


def build(s):
    tic=monotonic();f=mark(s);cfg=config(s)
    if f.exists():credits(s);return
    assert not (OUT/'frozen.json').is_file()
    items={};all_=[]
    for t in TASKS:
        rows=[]
        if t in eligible():
            for q in periods(s):
                for params in experiments():rows.extend(settle(t,s,q,*params))
        items[t]=rows
        all_+=rows
        print(t,len(rows),round(monotonic()-tic,2))
    publish(f,dict(cfg=cfg,tasks=items,digest=digest(items),table=table(f.with_suffix('.csv'),all_),
           utc=utc(),seconds=monotonic()-tic))


@lru_cache(2)
def credits(s):
    f=mark(s);m=read(f)
    assert m['cfg']==config(s)and m['digest']==digest(m['tasks'])and m['table']==sha(f.with_suffix('.csv'))
    return m['tasks']


@lru_cache(20)
def bank(t,s):
    groups=defaultdict(list)
    for r in credits(s)[t]:groups[r['method'],r['mode'],r['reader'],r['aux'],r['pair']].append(r)
    result_={}
    for k,rows in groups.items():
        x={v:sum(r[v]for r in rows)for v in (*KEYS,'lag','paired','size','early','late')}
        x['f']=sum(r['f']*r['size']for r in rows)/x['size']
        result_[k]=x
    return result_


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY);build(p.parse_args().stage)
