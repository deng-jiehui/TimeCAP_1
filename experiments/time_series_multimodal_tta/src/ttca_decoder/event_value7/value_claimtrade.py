"""Teach the two attempts separately: should I pay for results, should I trust these results?"""
from value_claimedit import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean,index,window,REGISTRY,FILES,HOME,LABEL,MASKS,ALL,PARTS,postings,
    OFFSETS,csr_matrix,csc_matrix,TOKEN,CLIPS,MAX_TERMS,SUPPORT,FREQUENT,STOP,measure,
    standard,strength,summary,candidates,shortlist,expand,PUBLISHED,readback,side,REGISTER,
    initial_rows,SIGN,source,items,BILL,SUBJECT,ranges,SPACE,STORAGE,INTAKE,FILE,REPORTS,WIRE,RESERVED,
    STRENGTH,RULES,INITIAL,library,local,global_,services,menu,re,key,readings,rooms,retrieve,convert,cold,
     MEMORY,START,EMBEDDINGS,DRAFT,LEDGER,LANGUAGE,FORMAT,screen,instructions,drafts,study,history,expansion,SLIPS,policies,available,identity,short,size,AUGMENTED,
     SUBJECT_STEP,KEY_STEP,headlines)
import value_claimdesk
from value_clippingstudy import (vectors,storage,vi,META,signature,query,DRAFT_ARM,BASIC,
    AUTO,TRIAL as CARRIED,WIDTH,accept_topic,resolve,setup,cues,title_query,read_signal,sliced,
    DRAFTING,STATISTICAL,SEMANTIC,EXPAND,COLD,TOOLS,unique_orders)
from value_clippingask import ANGLES,header as ask,run,options
from value_clippingtrade import (DEFAULT,SAME,SAME_STAT,SAME_SEM,SAME_TOP,FORCE,BROAD,
    CONTROLS,COUNCIL,FRAMES,MARGINAL,EQUAL,FULL,price_data,agenda,appoint)
from value_clippingedit import POLICIES,SINGLE,STAGES_,present,DIRECTION
from value_inquiry import fetch
from value_incrementask import request
import value_clippingstudy,value_clippingtrade,value_clippingedit,value_inquiry,value_incrementask
import value_claimread
import value_claimdraft,value_claimedit,value_claimparse
from value_claimparse import retrieve_,parse_pair
from value_clippingtrade import (WRITERS,OPEN,market as legacy,ALWAYS,REDACT,BASE as EDITOR)
from value_clippingtrial import BASES
from value_duelread import collect
from value_clippingreceipt import decode
from value_countertest import seen
from value_articletrial import empty
from value_trials import freeze,review_calibration
from value_family import BASE,pairs,evaluate
from value_pairs import align,save_summary,REPS,BLOCKS,evaluator
from value_data import training
from value_topicunion import PRIMARY,PRIOR
from unittest.mock import patch
import value_factorials as factorial
import value_pairs,value_trials,value_clippingreceipt,value_clippingtrial,value_strongbed as past

TRIAL='rival_evidence'
ROOT=SPACE/TRIAL
RAW=STORAGE/TRIAL
FINISH=ROOT/'contracts.json'
REDUCED=(FULL,SAME,BROAD)
INDEPENDENT='open'
FIXED='paid'
LIMITED='both_hits'
LIMIT_AUTO='auto_hits'
OVERRIDE='forced_read'
NO_QUERY='original'
SCENARIOS=tuple(k for k in RULES if k!=INITIAL)
MATRIX='treatment'
EXCEPTIONS=(REDACT,LIMITED,LIMIT_AUTO,OVERRIDE)
COMPARABLE=(FULL,SAME,SAME_SEM,SAME_STAT,SAME_TOP)
MODELS=(INITIAL,)+SCENARIOS


def fit_config():
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),proposals=sha(SLIPS),
           versions=[sha(Path(v.__file__))for v in (value_claimedit,value_claimdraft,value_claimread,
            value_claimdesk,value_claimparse,value_clippingtrade,value_clippingstudy)],menus=sha(REPORTS),
           regularization=RIDGE,limit=MAXIMUM,min_rows=MIN,minimum=ENOUGH,options=list(OPEN),
           settings=list(MODELS),arm=INITIAL,dictionary=sha(INTAKE),base=sha(SEAL))


def files(t):return ROOT/(t+'.json'),RAW/(t+'.npz')


def prices(z,q,d):
    output={};rows=[]
    for name in MODELS:
        if not q:book=dict(gain=np.empty((0,0)),coeff=np.empty((0,2)))
        else:
            train_=convert(d,name)
            book=price_data(z,train_,q)
            for j,p in enumerate(q):
                rows.append(dict(rule=name,request=j,terms=2*size(p),paid=len(book['index']),
                    receipts=int(np.sum(book['hit'][:,j])),permitted=int(np.sum(book['active'][:,j])),
                    brier=float(book['gain'][:,j].sum()),net=float(book['delta'][:,j].sum())))
        for k,v in book.items():output[name+'__'+k]=v
    return output,rows


def fit():
    tic=monotonic();config=fit_config()
    if not FINISH.exists():
        archive={};rows=[]
        for t in TASKS:
            f,p=files(t)
            if not f.exists():
                h,q=available(t);z=train(t)
                d=retrieve_(z,q)if q else {}
                result_,report=prices(z,q,d)
                write_file(p,result_|{'observed__'+k:v for k,v in d.items()})
                publish(f,dict(cfg=config,raw=sha(p),bank=h,terms=q,rows=report))
            a=read(f);assert a['cfg']==config and sha(p)==a['raw']
            archive[t]=sha(f)
            rows.extend([dict(task=t,**x)for x in a['rows']])
            print(t,len(a['terms']),round(monotonic()-tic,2),flush=True)
        publish(FINISH,dict(cfg=config,files=archive,summary=table(FINISH.with_suffix('.csv'),rows),
                   utc=utc(),seconds=monotonic()-tic))
    assert read(FINISH)['cfg']==config and read(FINISH)['summary']==sha(FINISH.with_suffix('.csv'))


@lru_cache(7)
def book(t):
    f,p=files(t);w=read(FINISH);d=read(f)
    assert w['cfg']==fit_config()and w['files'][t]==sha(f)and d['raw']==sha(p)
    m=defaultdict(dict)
    with np.load(p,allow_pickle=False)as h:
        for k in h:
            label,field=k.split('__')
            m[label][field]=h[k]
    return d['bank'],d['terms'],m


def title(mode,action,k=INDEPENDENT):
    return action if mode==INITIAL else k+'_'+mode+'__'+action


def decisions(t,z):
    bank,terms,x=book(t)
    b,a=forecast(z);dec={}
    for mode in MODELS:
        g=appoint(b,a,bank,terms,*agenda(t,z,x[mode]))
        for k in (OPEN if mode==INITIAL else REDUCED):
            name=title(mode,k)
            dec[name]=g[k][0]
            if mode!=INITIAL:dec[title(mode,k,FIXED)]=dec[k]
    lengths=np.array([size(q)*2 for q in terms]+[0])
    for group in [COMPARABLE]+[tuple(v)for v in MARGINAL.values()]+[
            (title(mode,FULL),title(mode,SAME))for mode in SCENARIOS]:
        for k in group[1:]:
            np.testing.assert_equal(lengths[dec[group[0]]],lengths[dec[k]])
    return dec


def mark_(s):return ROOT/s/'orders.json'


def spec(s):
    return dict(cfg=fit_config(),book=sha(FINISH),stage=s,base=sha(mark(ADDED,s)))


def reserve(s):
    tic=monotonic();cfg=spec(s);m=mark_(s)
    if not m.exists():
        ledger={};rows=[]
        for t in TASKS:
            p=m.parent/(t+'_orders.npz');f=p.with_suffix('.json')
            if not f.exists():
                z=new_prior(t,s)
                orders=decisions(t,z)
                write_file(p,dict(ids=z['ids'],actions=list(orders),q=np.stack(list(orders.values()))))
                fees=np.array([2*size(u)for u in book(t)[1]]+[0])
                rec=[dict(task=t,arm=k,paid=int((v>=0).sum()),words=int(fees[v].sum()))for k,v in orders.items()]
                publish(f,dict(cfg=cfg,rows=rec,hash=sha(p)))
            v=read(f);assert v['cfg']==cfg and v['hash']==sha(p)
            ledger[t]=sha(f);rows+=v['rows']
        publish(m,dict(cfg=cfg,tasks=ledger,table=table(m.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))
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
    p.add_argument('stage',choices=('fit',CLOSE,'review'));s=p.parse_args().stage
    if s=='fit':fit()
    else:reserve(s)
