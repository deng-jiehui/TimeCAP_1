"""Spend or keep the original forecast. All prices include missing hits and rejected changes."""
from value_clippingedit import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,SPEC,
    write_file,eligible,prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,
    LOW,FIRST,SECOND,THIRD,STAGES,locate,partition,timeline,price,amounts,evaluate_actions,
    deliver,TOP,correct,MEAN,ADDED,mark,result,pick,absent,strict,posterior,control,fisher,
    choose,forecast,SEAL,new_prior,train,weights,PAID,HIDDEN,MOVED,plan,SYSTEM,parse,
    REPEAT,BOTH,NO_TOPIC,NO_WORD,NEITHER,prepare,write,jobs_path,done_path,REVISION,LIMIT,clean)
from value_wordwire import LABEL,HOME,TOKEN,BLOCK,INVENTORY,side
import value_wordwire,value_pairbrief,value_casequestions,value_contrastbase,value_countertopic,re
from value_clippingask import (ROOT,BACKEND,BASE,WORD,DRAFT,NEWS,ANGLES,SUGGEST,TERMS,header,subject,names,
    initial,cfg,run,subjects,query_jobs,prompt,drafts,options)
from value_airedwords import (PUBLISHED,TALK,RULES,CHANNELS,readback,checked,csr_matrix,LENGTH)
from value_assimilate import normal
from value_topicunion import PRIMARY,PRIOR
from value_actionloss import condition
import value_clippingask,value_airedwords,value_assimilate,value_actionloss
from value_clippingdesk import (REFERENCE,NAMES,PROVIDERS,MAX_TERMS,SLAB,SUPPORT,FREQUENT,UNIT,REGULAR,STOP,
    READY,desk,shelf,counts,measure,observed,menu,contrast,standard,summary,signals,strength,candidates,
    shortlist,expand,dictionary,normal,condition,data)
import value_clippingdesk
from value_clippingseed import (vectors,storage,vi,META,signature,query,REGISTER,DRAFT_ARM,BASIC,MATCH,
    AUTO,TRIAL,WIDTH,accept_topic,resolve,initial_rows,setup,cues,title_query)
import value_clippingseed,value_inquiry,value_incrementask
from value_clippingstudy import (PRIOR_FEEDBACK,DRAFTING,STATISTICAL,SEMANTIC,EXPAND,COLD,TOOLS,
    sliced,read_signal,semantic,rows,prior_feedback)
import value_clippingstudy
from value_clippingedit import (TOPIC,AUTHOR,STAGES_,NONE,FULL,POLICIES,SINGLE,TICKETS,policies)
from value_purchases import value
from value_countertest import probe,seen,ALWAYS,REDACT
from value_family import pairs,evaluate,BASE as COMPARE
from value_trials import freeze,review_calibration
from value_duelledger import CHUNK
import value_clippingedit,value_purchases,value_countertest,value_trials

BIDS=ROOT/'market'
HISTORY=BACKEND/'market'
DONE=BIDS/'complete.json'
DEFAULT='schedule'
SAME='matched_words'
SAME_STAT='matched_ranking'
SAME_SEM='matched_semantic'
SAME_TOP='matched_subject'
FORCE='require_query'
BROAD='all_automatic'
WRITERS=tuple(POLICIES)+SINGLE
CONTROLS=(SAME_STAT,SAME_SEM,SAME_TOP)
COUNCIL=(DEFAULT,SAME,FORCE,BROAD)+CONTROLS
FRAMES={'feedback':(NEITHER,NO_TOPIC,NO_WORD,FULL),
        'generated':('auto_auto','statistical_topic','auto_terms',FULL)}
MARGINAL={k:tuple(k+str(j)for j in range(4))for k in FRAMES}
EQUAL=tuple(v for cells in MARGINAL.values()for v in cells)
EXPANSIONS=('auto_auto','auto_terms')
WRITERS=WRITERS+EXPANSIONS
OPEN=WRITERS+COUNCIL+EQUAL
MARGIN='updated'
QUOTA='fixed'
SKIP='skip_zeros'


def config():
    return dict(algorithm=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
         previous=sha(SEAL),catalog=sha(TICKETS),arms=list(OPEN),parts=[SECOND,THIRD],regularization=RIDGE,
         min_rows=MIN,min_revisions=ENOUGH,limit=MAXIMUM,archive=REFERENCE,
         dependencies=[sha(Path(v.__file__))for v in (value_clippingedit,value_clippingseed,
            value_clippingdesk,value_clippingstudy,value_purchases,value_contrastbase,value_countertest)])


def combine_words(r,d,z):
    t=r['t'];i=r['i'];expressions=r['terms']
    a=len(expressions[FULL])
    controls={SAME_STAT:shortlist(d,z,r)[:a],SAME_SEM:semantic(t)[i][:a],
              SAME_TOP:expressions['statistical_terms'][:a]}
    for x in controls.values():assert len(x)==a==len(set(x))
    result_=expressions|controls
    def automation(key,n):
        if not r['themes'][key]or not n:return []
        return expand(d,z,r,r['themes'][key],n)
    result_['auto_auto']=automation(STATISTICAL,WIDTH)
    result_['auto_terms']=automation(PAID,WIDTH)
    # Also estimate a four-cell effect with identical slots, days, words and clipping.
    # No treatment can obtain access if any of the four supplied no usable keywords.
    for key,cells in FRAMES.items():
        k=min(len(result_[j])for j in cells)
        for label,arm in zip(MARGINAL[key],cells):
            result_[label]=result_[arm][:k]
    return result_


def registry(t):
    bank=[];terms=[];lookup={}
    if t not in eligible():return bank,terms
    d=dictionary(t);z=train(t)
    for r in policies():
        if r['t']!=t:continue
        transaction=combine_words(r,d,z);ref={}
        for k in WRITERS+CONTROLS+EQUAL:
            text=transaction[k]
            if not text:ref[k]=-1;continue
            key=tuple(sorted(text))
            assert len(set(key))==len(key)<=MAX_TERMS
            if key not in lookup:
                lookup[key]=len(terms);terms.append(list(key))
            ref[k]=lookup[key]
        assert all((ref[k]>=0)==(ref[FULL]>=0)for k in CONTROLS)
        bank.append(dict(i=r['i'],a=r['a'],b=r['b'],aim=r['aim'],indices=ref))
    return bank,terms


def price_data(z,m,rows):
    a,b,c,e=partition(z)
    # No B feedback for the reader retention or purchase decision. First estimate how much
    # to take on C1, then measure the value of those accepted changes on C2.
    assert z['end'][b].max()<z['times'][c].min()
    assert z['end'][c].max()<z['times'][e].min()
    stages=[]
    for j in (c,e):
        earlier=np.flatnonzero(z['end']<z['times'][j].min())
        past=select(z,earlier);now=select(z,j)
        r=read_signal(past,now,sliced(m,earlier),sliced(m,j))
        raw=pay(now,r['shift'])
        if len(stages):
            coef=amounts(stages[0][1])
            measured=evaluate_actions(now,r|raw,coef)
        stages.append((r,raw))
    report={k:np.concatenate([y[1][k]for y in stages])for k in ('active','sign','numerator','denominator')}
    out={k:measured[k]for k in ('active','gain','delta','changed')}
    out.update(allowed=coef,coeff=amounts(report),raw_gain=stages[-1][1]['brier'],
        raw_delta=stages[-1][1]['net'],raw_active=stages[-1][1]['active'],
        hit=stages[-1][0]['hit'],ready=stages[-1][0]['ready'],index=e,
        first_active=stages[0][1]['active'],first_hit=stages[0][0]['hit'],first_gain=stages[0][1]['brier'])
    assert out['gain'].shape==(len(e),len(rows))
    return out


def historical(t,requests):
    if not requests:return dict(gain=np.empty((0,0)),coeff=np.empty((0,2)))
    z=train(t)
    observations=observed(desk(z),requests)
    return price_data(z,observations,requests)


def path(t):return BIDS/(t+'.json'),HISTORY/(t+'.npz')


def train_prices():
    tic=monotonic();h=config()
    if not DONE.exists():
        files={}
        for t in TASKS:
            f,p=path(t)
            if not f.exists():
                bank,requests=registry(t)
                u=historical(t,requests)
                write_file(p,u)
                publish(f,dict(hash=sha(p),cfg=h,bank=bank,requests=requests))
            m=read(f)
            assert m['cfg']==h and m['hash']==sha(p)
            files[t]=sha(f)
            print(utc(),t,len(m['requests']),round(monotonic()-tic,2),flush=True)
        publish(DONE,dict(config=h,files=files,seconds=monotonic()-tic,utc=utc()))
    assert read(DONE)['config']==h


@lru_cache(7)
def market(t):
    f,p=path(t);a=read(f);d=read(DONE)
    assert a['cfg']==d['config']==config()and d['files'][t]==sha(f)and a['hash']==sha(p)
    with np.load(p,allow_pickle=False)as y:return a['bank'],a['requests'],dict(y)


def agenda(t,z,book):
    p=z['p'].mean(0)
    if not book['gain'].size:return np.empty((len(p),0)),np.empty((len(p),0))
    past=train(t);m=book['index']
    assert np.max(past['end'][m])<min(z['times'])
    historic=past['p'][:,m].mean(0)
    q=price(book,p,historic)
    _,other=value(book['raw_gain'],book['raw_delta'],book['raw_active'],weights(p,historic))
    return q,other


def appoint(b,a,bank,terms,scores,emergency):
    # Use a stable slot order, not an order sorted on some other policy's scores.
    n,m=scores.shape
    accepted=np.zeros((n,len(bank)),bool)
    heads=[]
    for j,v in enumerate(bank):
        accepted[:,j]=(v['b']==b)&(v['a']==a)
        heads.append(v['indices'])
    def order(arms,provisional=False):
        if not len(bank):return np.full(n,-1,int),np.full(n,-1,int)
        q=np.array([[h[k]for k in arms]for h in heads]).ravel()
        permit=np.repeat(accepted,len(arms),axis=1)&(q>=0)
        j=choose(scores[:,q.clip(min=0)],permit,
                 emergency[:,q.clip(min=0)]if provisional else None)
        id_=np.where(j>=0,q[j],-1);slot=np.where(j>=0,j//len(arms),-1)
        assert ((id_>=0)==(slot>=0)).all()
        return id_,slot
    outcomes={k:order([k])for k in WRITERS}
    outcomes[FORCE]=order([FULL],True)
    outcomes[BROAD]=order([SEMANTIC,STATISTICAL])
    base,slot=outcomes[FULL]
    # Statistical and semantic controls are assigned the same day, question slot and exact word count.
    same=slot>=0
    for k in CONTROLS:
        q=np.full(n,-1,int)
        for j,h in enumerate(heads):q[slot==j]=h[k]
        assert np.array_equal(q>=0,same)
        outcomes[k]=(q,slot)
    for k in EQUAL:
        u=np.full(n,-1,int)
        for j,h in enumerate(heads):u[slot==j]=h[k]
        outcomes[k]=(u,np.where(u>=0,slot,-1))
    sizes=np.array([len(r)for r in terms],int)
    q=np.full(n,-1,int)
    i=np.flatnonzero(same)
    if len(i):
        ids=np.column_stack([outcomes[k][0][i]for k in (SAME_STAT,SAME_SEM)])
        assert (sizes[ids]==sizes[base[i],None]).all()
        score=scores[i[:,None],ids];fallback=emergency[i[:,None],ids]
        winner=np.where((score.max(1)>0)[:,None],score,fallback).argmax(1)
        q[i]=ids[np.arange(len(i)),winner]
    outcomes[SAME]=(q,slot)
    # Independent, matched allowance. An automatic query can decline a purchase with non-positive price.
    request=q.copy()
    request[i[scores[i,q[i]]<=0]]=-1
    outcomes[DEFAULT]=(request,np.where(request>=0,slot,-1))
    assert set(outcomes)==set(OPEN)
    return outcomes


def orders(t,z):
    bank,terms,r=market(t)
    b,a=forecast(z);s,u=agenda(t,z,r)
    v=appoint(b,a,bank,terms,s,u)
    return dict(ids=z['ids'],times=z['times'],a=a,b=b,
               questions=np.stack([v[k][0]for k in OPEN]),slots=np.stack([v[k][1]for k in OPEN]))


def mandate(s):return ROOT/'reserved'/s/'complete.json'


def order_cfg(s):
    return dict(cfg=config(),prices=sha(DONE),prior=sha(mark(ADDED,s)),stage=s)


def reserve(s):
    tic=monotonic();cfg=order_cfg(s);f=mandate(s)
    if not f.exists():
        files={};rows=[]
        for t in TASKS:
            p=f.parent/(t+'.npz');h=p.with_suffix('.json')
            if not h.exists():
                v=orders(t,new_prior(t,s))
                write_file(p,v)
                lengths=np.array([len(r)for r in market(t)[1]],int)
                line=[]
                for arm,q in zip(OPEN,v['questions']):
                    n=q[q>=0]
                    line.append(dict(task=t,arm=arm,queries=len(n),terms=int(lengths[n].sum()),unique=len(set(n))))
                publish(h,dict(sha=sha(p),cfg=cfg,rows=line))
            assert read(h)['cfg']==cfg and read(h)['sha']==sha(p)
            files[t]=sha(h);rows.extend(read(h)['rows'])
        publish(f,dict(cfg=cfg,files=files,table=table(f.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))
    d=read(f);assert d['cfg']==cfg and sha(f.with_suffix('.csv'))==d['table']


def requested(t,s):
    f=mandate(s);p=f.parent/(t+'.npz');g=p.with_suffix('.json')
    h=read(f)
    assert h['cfg']==order_cfg(s)and sha(g)==h['files'][t]and read(g)['sha']==sha(p)
    with np.load(p,allow_pickle=False)as x:return dict(x)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('fit',CLOSE,'review'))
    s=p.parse_args().stage
    if s=='fit':train_prices()
    else:reserve(s)
