"""Learn the value of keeping an answer or not asking. Fix choices before opening current returns."""
from value_linerequest import (np,OUT,CACHE,TASKS,SEED,SEEDS,SETUP,Path,sha,read,publish,digest,data,table,
    monotonic,utc,lru_cache,Counter,defaultdict,ArgumentParser,DAY,SPEC,write_file,TRAIN,CLOSE,
    SEAL,eligible,MEAN,mark,result,pick,PRIMARY,PRIOR,rows,bank,slice_,FULL,SAME,DEFAULT,BROAD,
    REDACT,choose,forecast,normal,VAULT,HOME,CONTROL,VERSION,select,partition,dates,MAXIMUM,MIN,
    TICK,TOP,ALWAYS,PRICES,learned,tariff,agenda,INTAKE,FILE,SIGN,SUBJECT,library,source,items,
    WIRE,TOKEN,records,INVENTORY,signature,split,paragraphs,edition,materials,storage,vi,canonical,META,DB,
    datetime,timezone,re,json,gzip,sqlite3,TITLE,RELEASE,FILES,PROOF,LOCATION,TIMES,MAXAGE,
    slots,index,support,text,relevant,meta,vectors)
from value_clippingask import (ANGLES,plan,options,SYSTEM,REVISION,LIMIT,prepare,write,jobs_path,
    done_path,PAID,HIDDEN,MOVED)
from value_claimparse import (recovered,AUGMENTED,COLD,EXPAND,STATISTICAL,SEMANTIC)
from value_claimedit import panel as receipt
from value_clippingseed import accept_topic
from value_casebook import CONTRACT,frequency
from value_incrementask import request
from value_index import query
from value_inquiry import fetch
import value_linebook,value_claimparse,value_claimedit,value_casebook,value_countertopic
from value_linememo import PAIR,CARRIED,FOLDS,material,WIDTH,LIMITATION
import value_linememo
from value_lineask import (PEN,AGENDA,RECORD,STAGES,SEARCH_TERMS,IDEA,NONE,ALT,KEEP,ROLES,EXPRESSIONS,
    queries,selected,frame)
from value_signalresponse import (pay,amounts,evaluate_actions,forecast_panel,agenda,control,fisher,
      weights,price,deliver,strict,posterior,new_prior,seen,collect,decode,empty,freeze,review_calibration,
      BASE,pairs,evaluate,align,save_summary,REPS,BLOCKS,evaluator,training,absent,patch,probe,vote,RIDGE,TOL,ENOUGH)
import value_lineask,value_signalresponse,value_pairs,value_trials,value_factorials as factorial
from value_linerequest import (AUTOMATIC,QUOTE,AUTHOR,PEN_ONLY,AUTO,CHOICES,CELLS,LIST,CATALOG,request_matrix,
       chapter,signatures,CLOSED,stored,catalog)
import value_linerequest,value_localmenu,value_countertest,value_clippingtrade

TRIAL='reverse_cases'
ROOT=RELEASE/TRIAL
STORE=FILES/TRIAL
DONE=ROOT/'prices.json'
GATED='gated'
LOOK='retrieval'
OBJECTIVE='contrast'
TARGET='favor_only'
COUNTER='opposite_only'
SKIP='different_text'
READERS=(OBJECTIVE,TARGET,COUNTER,SKIP)
PEER='same_purse'
MATCH={v:'same_'+v for v in AUTO}
MATCH_FORCE='same_must'
MUST='must_ask'
IMPOSE='always_ask'
SPEND='compulsory'
OVERRIDE='always_change'
SCHEDULE='auto_when_author'
MARGINAL={k:tuple('shared_'+k+'_'+str(i)for i in range(4))for k in CELLS}
FEATURES={**CELLS,**{'shared_'+k:v for k,v in MARGINAL.items()}}
BUDGET=tuple(CHOICES)+(BROAD,MUST,IMPOSE,PEER,MATCH_FORCE,SCHEDULE,*MATCH.values(),
                         *(q for v in MARGINAL.values()for q in v))
SCOPES=tuple(AUTO)
TECHNIQUE='one opportunity = two semantic queries over the identical passage set and two result slots'


def contrast(x,mode):
    s=x['score'].astype(float);same=x['distinct']==1
    a=s[:,:,0,0];b=s[:,:,1,1]
    if mode==OBJECTIVE:effect=a-b
    elif mode==TARGET:effect=a-s[:,:,0,1]
    elif mode==COUNTER:effect=s[:,:,1,0]-b
    elif mode==SKIP:effect=np.where(same,np.nan,a-b)
    else:raise KeyError(mode)
    assert np.all(a+1.e-5>=s[:,:,1,0])and np.all(b+1.e-5>=s[:,:,0,1])
    return np.where(x['scans']>0,effect,np.nan)


def pricing(t,x):
    z=rows(t,TRAIN);a,b,c,e=partition(z)
    assert z['end'][b].max()<z['times'][c].min()and z['end'][c].max()<z['times'][e].min()
    if not x.size:return {'gain':np.empty((0,0)),'coeff':np.empty((0,2))}
    for j in (c,e):
        i=np.flatnonzero(z['end']<z['times'][j].min())
        before=select(z,i);now=select(z,j)
        u=forecast_panel(before,now,x[i],x[j])
        r=pay(now,u['shift'])
        if j is c:first=r
        else:
            a=amounts(first)
            effect=evaluate_actions(now,r|u,a)
    out={k:effect[k]for k in ('active','gain','delta','changed')}
    q={k:np.concatenate([first[k],r[k]])for k in ('active','sign','numerator','denominator')}
    out.update(index=e,coeff=amounts(q),left=a,raw_gain=r['brier'],raw_delta=r['net'],
               raw_active=r['active'],hits=u['hit'],first=first['brier'])
    return out


def path(t):return ROOT/'prices'/(t+'.json'),STORE/'prices'/(t+'.npz')


def fit_spec():
    return dict(training=sha(CLOSED),controller=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),technique=TECHNIQUE,
       readers=list(READERS),orders=list(BUDGET),direct={k:list(v)for k,v in FEATURES.items()},
       regularizer=RIDGE,limit=MAXIMUM,min_rows=MIN,permit=ENOUGH,
       models=[sha(Path(v.__file__))for v in (value_linerequest,value_signalresponse,value_clippingtrade,value_localmenu)])


def fit():
    tic=monotonic();cfg=fit_spec()
    if not DONE.exists():
        archive={};report=[]
        for t in TASKS:
            f,p=path(t)
            if not f.exists():
                g=stored(t);pack={};stats=[]
                for mode in READERS:
                    v=pricing(t,contrast(g,mode))
                    pack.update({mode+'__'+k:a for k,a in v.items()})
                    for j in range(v['gain'].shape[1]):
                        stats.append(dict(task=t,mode=mode,q=j,n=len(v['index']),
                            visible=int(v['hits'][:,j].sum()),used=int(v['active'][:,j].sum()),
                            total=float(v['gain'][:,j].sum()),net=float(v['delta'][:,j].sum()),
                            changes=int(v['changed'][:,j].sum())))
                write_file(p,pack)
                publish(f,dict(cfg=cfg,file=sha(p),rows=stats))
            r=read(f);assert r['cfg']==cfg and r['file']==sha(p)
            archive[t]=sha(f);report+=r['rows']
            print(t,len(r['rows']),round(monotonic()-tic,2),flush=True)
        publish(DONE,dict(cfg=cfg,files=archive,table=table(DONE.with_suffix('.csv'),report),
               seconds=monotonic()-tic,utc=utc()))
    d=read(DONE);assert d['cfg']==cfg and sha(DONE.with_suffix('.csv'))==d['table']


@lru_cache(7)
def market(t):
    f,p=path(t);d=read(DONE)
    assert d['cfg']==fit_spec()and d['files'][t]==sha(f)and read(f)['file']==sha(p)
    out=defaultdict(dict)
    with np.load(p,allow_pickle=False)as h:
        for k in h:
            a,b=k.split('__')
            out[a][b]=h[k]
    return out


def rank(rows_,b,a,score,fallback):
    n=len(b);m=len(rows_)
    null=np.full(n,-1,int)
    allow=np.empty((n,m),bool)
    for j,r in enumerate(rows_):allow[:,j]=(b==r['b'])&(a==r['a'])
    options={k:np.array([v['indices'][k]for v in rows_],int)for k in CHOICES}
    if not m:return {k:null.copy()for k in BUDGET}
    def best(arms,forced=False):
        ids=np.stack([options[k]for k in arms],axis=1).ravel()
        ok=np.repeat(allow,len(arms),axis=1)&(ids>=0)
        candidate=ids.clip(min=0)
        which=choose(score[:,candidate],ok,fallback[:,candidate]if forced else None)
        return np.where(which>=0,ids[which],-1),np.where(which>=0,which//len(arms),-1)
    def within(agents,members):
        order,loc=agents
        cases=np.flatnonzero(order>=0)
        v=np.stack([options[k][loc[cases]]for k in members],axis=1)
        assert np.all(v>=0)
        out=null.copy()
        if len(cases):
            r=score[cases[:,None],v];f=fallback[cases[:,None],v]
            j=np.where((r.max(1)>0)[:,None],r,f).argmax(1)
            out[cases]=v[np.arange(len(cases)),j]
        return out
    base=best([FULL]);mandatory=best([FULL],True)
    elected={k:best([k])[0]for k in CHOICES}
    elected[MUST]=mandatory[0]
    elected[IMPOSE]=np.where(mandatory[0]>=0,mandatory[0],best(AUTO,True)[0])
    elected[PEER]=within(base,AUTO)
    elected[MATCH_FORCE]=within(mandatory,AUTO)
    for k,v in MATCH.items():elected[v]=within(base,[k])
    elected[BROAD]=best(AUTO)[0]
    # Same upper bound, with independent refusal even on an author-selected date.
    ok=base[0]>=0;id_=elected[PEER]
    elected[SCHEDULE]=np.where(ok&(score[np.arange(n),id_.clip(min=0)]>0),id_,-1)
    for key,agents in CELLS.items():
        loc=base[1];x=np.stack([options[k][loc]for k in agents],axis=1)
        paid=(loc>=0)&np.all(x>=0,axis=1)
        for i,k in enumerate(MARGINAL[key]):elected[k]=np.where(paid,x[:,i],-1)
    for k in (*MATCH.values(),PEER):assert np.array_equal(elected[k]>=0,ok)
    assert np.all(elected[IMPOSE]>=0)
    assert set(elected)==set(BUDGET)
    return {k:elected[k]for k in BUDGET}


def decide(t,z):
    b,a=forecast(z)
    return rank(catalog()[t]['labels'],b,a,*agenda(t,z,market(t)[OBJECTIVE]))


def spec(s):
    return dict(module=sha(Path(__file__)),scenario=s,seed=SEED,seeds=list(SEEDS),orders=list(BUDGET),
          training=sha(DONE),prior=sha(SEAL),common=sha(mark(value_signalresponse.ADDED,s)),offer=sha(CATALOG))


def mark_(s):return ROOT/s/'orders.json'


def reserve(s):
    now=monotonic();cfg=spec(s);m=mark_(s)
    if not m.exists():
        ledger={};report=[]
        for t in TASKS:
            p=m.parent/(t+'_orders.npz');f=p.with_suffix('.json')
            if not f.exists():
                z=rows(t,s)
                orders=decide(t,z)
                write_file(p,dict(ids=z['ids'],actions=list(orders),q=np.stack(list(orders.values()))))
                r=[dict(task=t,arm=k,paid=int((v>=0).sum()),terms=2*int((v>=0).sum()))for k,v in orders.items()]
                publish(f,dict(cfg=cfg,rows=r,hash=sha(p)))
            v=read(f);assert v['cfg']==cfg and v['hash']==sha(p)
            ledger[t]=sha(f);report+=v['rows']
        publish(m,dict(cfg=cfg,tasks=ledger,table=table(m.with_suffix('.csv'),report),
              utc=utc(),seconds=monotonic()-now))
    assert read(m)['cfg']==cfg and read(m)['table']==sha(m.with_suffix('.csv'))


def reserved(t,s,z):
    m=mark_(s)
    p=m.parent/(t+'_orders.npz');f=p.with_suffix('.json')
    h=read(m)
    assert h['cfg']==spec(s)and h['tasks'][t]==sha(f)and read(f)['hash']==sha(p)
    with np.load(p,allow_pickle=False)as a:
        np.testing.assert_equal(z['ids'],a['ids'])
        return dict(zip(map(str,a['actions']),a['q'],strict=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('fit',CLOSE,'review'))
    s=p.parse_args().stage
    if s=='fit':fit()
    else:reserve(s)
