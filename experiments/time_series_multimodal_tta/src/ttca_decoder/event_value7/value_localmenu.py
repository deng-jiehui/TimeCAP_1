"""Decide on one named observation or no purchase at all. No current bulletin values enter this module."""
from value_inquiry import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
    table,utc,monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,HOUR,DELAY,OUTPUT,PRIVATE,
    COVERAGE,POINT,AREA,SECTORS,REPORTS,SPEC,sources,clock,key,paths,marker,access,write_file,eligible,
    prior,combine,pay,MAXIMUM,ENOUGH,TOL,CLOSE,TRAIN,RIDGE,MIN,select,steps,LOW,BANK,VALUES,FIRST,
    SECOND,THIRD,STAGES,UNIFORM,ONLY,CONTRAST,TWO,OPTIONS,path,locate,partition,timeline,content,
    numbers,design,learn,predict,configuration,memory)
from value_inquiry import (TOPIC,TEXT,LEVELS,SCHEME,STATS,BOTH,NO_TOPIC,NO_WORD,NEITHER,
    SHUFFLED,FLIPPED,EXTRA,PAID,HIDDEN,MOVED,prepare,write,jobs_path,done_path,vi,query,
    signature,storage,META,REVISION,LIMIT,clean,base)
from value_inquiry import (WAVE,APPEND,WAVES,DRAFT,REQUESTS,MOTIVES,folder,subjects,roster,handles,
    setup,token,config,measure,entity,fetch,rank,institution,quantitative,seal,re)
import value_inquiry,value_listorder
from value_queryscope import (amounts,bids,PREMIUM,PRIMARY,PRIOR,ALWAYS,REDACT,mark,freeze,
       result,pick,review_calibration,evaluate)
from value_replyorder import evaluate_actions
from value_countertest import probe,seen,TOP
from value_trials import absent,strict
import value_boundaryorders,value_replyorder,value_crossoptions,value_incrementbook
import value_countertest,value_trials,value_localized,value_peerfeeds,value_purchases

from value_localpay import fit_path,USABLE,library,quotes
from value_revising import (ORDERS,NOTHING,METER,TARGET,CYCLES,STATS,OUTSIDE,ALL,COST,
        key_,name,first,records,topics,ranked,PREVIOUS,finish)
import value_localpay,value_revising,value_feedbackplan,value_unanchored as blind

TRIAL='orderedinquiry'
ORDER=BANK/'decisions'
DUE=ORDER/'choices.json'
SLIPS=ORDER/'book'
PAST=ORDER/'responses'
AHEADER='authored_header'
ORIGINAL='unrevised'
DISPUTED='both_orders'
ONE='one_order'
SECONDARY='other_order'
AGREED='aligned_initial'
CURRENT='reviewed_'
NO_NAME='unanchored_'
RECOVER='literal_'
VERSIONS={RECOVER:(blind.CARRY,'literal'),NO_NAME:(blind.HIDE,'strict'),CURRENT:(blind.HIDE,'literal')}
FIXED=CURRENT+BOTH
REROUTE=tuple(prefix+k for prefix in VERSIONS for k in (*SCHEME,AHEADER))
ORIGINAL_EFFECTS=(*ALL,AHEADER,DRAFT,DISPUTED,ONE,SECONDARY,AGREED)
EFFECTS=(*ORIGINAL_EFFECTS,*REROUTE)
OPEN='automatic'
SAME='same_day'
WITHIN='same_archive'
SAMEQ='same_measure'
TOTAL='direct_mean'
AUTO_ONLY='direct_single'
NEAR='same_subject'
RAW='no_acceptance_learning'
FORCE='pay_if_any'
MUST='must_pay'
EARLY_ONLY='original_services'
LATE_ONLY='extended_services'
SUPPLY='same_metric_list'
POOL='matched_pool'
EXTRA_ORDERS=tuple(CURRENT+k for k in (SAME,WITHIN,SAMEQ,FORCE,MUST))
ASSIGNED=(*EFFECTS,*EXTRA_ORDERS,OPEN,SAME,WITHIN,SAMEQ,TOTAL,AUTO_ONLY,NEAR,RAW,FORCE,MUST,EARLY_ONLY,
          LATE_ONLY,SUPPLY,POOL)
HALF='all_records'
SINGLE='one_record'
GAP='difference_only'
DELAYED='late'
SAME_SAMPLES='same_fulfilled'
AUTO_SAMPLES='auto_fulfilled'
OUTCOMES={HALF:UNIFORM,SINGLE:ONLY,GAP:CONTRAST}
INSPECTIONS=tuple(CURRENT+k for k in (HALF,SINGLE,GAP,ALWAYS,REDACT,DELAYED,SAME_SAMPLES,AUTO_SAMPLES))
ARMS=(*ASSIGNED,*INSPECTIONS,*OUTCOMES,ALWAYS,REDACT,DELAYED,SAME_SAMPLES,AUTO_SAMPLES)


def schema(waves=WAVES):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),modes=list(EFFECTS),
        waves=list(waves),topics=[sha(name(w,s))for w in waves for s in CYCLES],
        controls=[sha(folder(w)/'order.json')for w in waves],hidden_version=sha(Path(blind.__file__)),
        hidden=[sha(blind.product(w,s))for w in waves for s in CYCLES],
        model=[sha(fit_path(t,s)[0])for t in TASKS for w in waves for s in subjects(w,t)],
        parents=[sha(Path(m.__file__))for m in (value_localpay,value_revising,value_feedbackplan)])


def contents(t,waves=WAVES):
    out=[];offset={}
    for w in waves:
        for s in subjects(w,t):
            if not library(t,s):continue
            offset[s]=len(out)
            for r in memory(t,s)[0]['terms']:
                out.append(r|dict(j=len(out),service=s,wave=w))
    return out,offset


def consensus(values):
    a,b=values
    return a if a==b and a>=0 else NOTHING


def stable(t,i,f0,reversed_):
    if f0<0:return False
    return all(reversed_[t,i,k]==f0 for k in value_listorder.MODES)


def proposals(w):
    saved=value_listorder.finish(w)
    reverse={(x['t'],x['slot'],x['arm']):x['answer']for x in saved}
    d=records(w);u=topics(w)
    output=[]
    for (t,i),r in first(w).items():
        s=r['service'];base_=r['answer']
        chosen={k:[d[t,i,side,k]['result']for side in ORDERS]for k in ALL}
        fields=[u[t,i,side,PAID]['result']for side in ORDERS]
        f=consensus(fields)
        j=ranked(r,f,False)if f>=0 else NOTHING
        hits={k:[consensus(vals)]for k,vals in chosen.items()}
        hits.update({AHEADER:[j],DRAFT:[base_],DISPUTED:chosen[BOTH],ONE:[chosen[BOTH][0]],
                     SECONDARY:[chosen[BOTH][1]],AGREED:[base_ if stable(t,i,base_,reverse)else NOTHING]})
        assert set(hits)==set(ORIGINAL_EFFECTS)
        for arm in ORIGINAL_EFFECTS:
            accepted=sorted({k for k in hits[arm]if k>=0})
            output.append(dict(t=t,wave=w,service=s,slot=i,a=r['a'],b=r['b'],aim=r['reason'],
                     arm=arm,ids=accepted,original=base_,metric=f))
    return output


def alternatives(w):
    h=blind.headings(w);d=blind.targets(w)
    out=[]
    for (t,i),r in first(w).items():
        for prefix,(identity,rule) in VERSIONS.items():
            for strategy in (*SCHEME,AHEADER):
                a=SCHEME[strategy][0]if strategy!=AHEADER else PAID
                qty=[h[t,i,side,a,identity]for side in ORDERS]
                f=consensus([u['literal'if rule=='literal'else 'result']for u in qty])
                if strategy==AHEADER:
                    j=ranked(r,f,False)if f>=0 else NOTHING
                else:j=consensus([d[t,i,side,strategy,identity][rule]for side in ORDERS])
                if j>=0:assert memory(t,r['service'])[0]['terms'][j]['metric']==f
                out.append(dict(t=t,wave=w,service=r['service'],slot=i,a=r['a'],b=r['b'],aim=r['reason'],
                    arm=prefix+strategy,ids=[j]if j>=0 else [],original=r['answer'],metric=f))
    return out


@lru_cache(1)
def menu():
    f=DUE;c=schema()
    if not f.exists():
        items={t:dict(terms=contents(t)[0],slots=[])for t in TASKS}
        locations={t:contents(t)[1]for t in TASKS}
        for w in WAVES:
            slots=proposals(w)+alternatives(w)
            assert Counter((r['t'],r['slot'],r['arm'])for r in slots)==Counter(
                (t,i,k)for t,i in first(w)for k in EFFECTS)
            for r in slots:
                t,s=r['t'],r['service']
                o=locations[t]
                slots=items[t]['slots']
                slots.append(r|dict(options=[o[s]+j for j in r['ids']]))
        publish(f,dict(cfg=c,items=items,key=digest(items),utc=utc()))
    a=read(f);assert a['cfg']==c and a['key']==digest(a['items'])
    return a['items']


def forecast(z):
    # A slot is active only for its stated starting class and most plausible other class.
    p=z['p'].mean(0)
    vote=np.eye(p.shape[1])[z['pred']].sum(0)
    b=(vote+.5*p).argmax(1)
    q=p.copy();q[np.arange(len(p)),b]=-1.
    return b,q.argmax(1)


def context(z,d):
    b,a=forecast(z)
    x={k:np.zeros((len(a),len(d['terms'])),bool)for k in EFFECTS}
    for r in d['slots']:
        use=(a==r['a'])&(b==r['b'])
        for j in r['options']:x[r['arm']][:,j]|=use
    return x


def choose(price,can,second=None):
    assert price.shape==can.shape and np.isfinite(price).all()
    if not price.shape[1]:return np.full(len(price),NOTHING,int)
    s=np.where(can,price,-np.inf)
    good=s.max(1)>0.
    out=np.where(good,s.argmax(1),NOTHING)
    if second is not None:
        # Break ties, including unsupported terms, only among admissible candidates.
        ix=can.any(1)&~good
        backup=np.where(can,np.maximum(-1.e20,second),-np.inf)
        out[ix]=backup.argmax(1)[ix]
    assert can[np.flatnonzero(out>=0),out[out>=0]].all()
    return out


def match(d,q,attrs):
    keys=[tuple(r[k]for k in attrs)for r in d['terms']]
    label={v:i for i,v in enumerate(dict.fromkeys(keys))}
    group=np.array([label[k]for k in keys],int)
    if not len(group):return np.empty((len(q),0),bool)
    return (q[:,None]>=0)&(group[None,:]==group[q,None])


def pricing(t,z,terms):
    p=z['p'].mean(0);acc=defaultdict(list)
    for s in dict.fromkeys(r['service']for r in terms):
        history=library(t,s)
        for mode in (TWO,UNIFORM,ONLY):
            h=history[mode];assert h['end'].max()<min(z['times'])
            first_,second=quotes(h,p)
            acc[mode].append(first_)
            if mode==TWO:
                acc[RAW].append(quotes(h,p,True)[0]);acc[FORCE].append(second)
    return {k:np.column_stack(v)for k,v in acc.items()}


def decide(t,z,d):
    n=len(z['times']);out={}
    terms=d['terms']
    if not terms:
        return dict(ids=z['ids'],available=np.zeros(n,bool),proposed=np.zeros(n,int),
                    admitted=np.zeros(n,bool),choices=np.zeros(n,int),offered=np.zeros((n,len(ASSIGNED)),int))|{
                    k:np.full(n,-1,int)for k in ASSIGNED}
    c=pricing(t,z,terms);p=c[TWO];backup=c[FORCE]
    assert p.shape==(n,len(terms))
    ck=context(z,d)
    all_=np.ones_like(p,bool)
    for k in EFFECTS:out[k]=choose(p,ck[k])
    for k in (OPEN,TOTAL,AUTO_ONLY):ck[k]=all_
    allowed=ck[BOTH];q=out[BOTH]
    ck[RAW]=allowed
    # A fixed proposal union is known before deployment. Never pull options from future dates.
    pool=np.zeros(len(terms),bool)
    for r in d['slots']:
        if r['arm']==BOTH:pool[r['options']]=True
    ck[POOL]=all_&pool
    for wave,k in ((WAVE,EARLY_ONLY),(APPEND,LATE_ONLY)):
        ck[k]=allowed&np.array([r['wave']==wave for r in terms])
    ck[NEAR]=match(d,q,['service','unit'])
    eligible_=np.zeros_like(p,bool)
    for j in np.flatnonzero(pool):
        eligible_|=match(d,np.where(allowed[:,j],j,NOTHING),['service','metric'])
    ck[SUPPLY]=eligible_
    for prefix in ('',CURRENT):
        chosen=out[prefix+BOTH];use=ck[prefix+BOTH]
        ck[prefix+SAME]=all_&(chosen>=0)[:,None]
        ck[prefix+FORCE]=use
        ck[prefix+MUST]=use|(~use.any(1))[:,None]
        for k,attrs in ((WITHIN,['service']),(SAMEQ,['service','metric'])):
            ck[prefix+k]=match(d,chosen,attrs)
    assert set(ASSIGNED)==set(ck)
    for k in ASSIGNED:
        if k in out:continue
        mode={TOTAL:UNIFORM,AUTO_ONLY:ONLY,RAW:RAW}.get(k,TWO)
        forced=k in (FORCE,MUST,CURRENT+FORCE,CURRENT+MUST)
        out[k]=choose(c[mode],ck[k],backup if forced else None)
    for prefix in ('',CURRENT):
        for k in (SAME,WITHIN,SAMEQ):
            np.testing.assert_equal(out[prefix+k]>=0,out[prefix+BOTH]>=0)
    np.testing.assert_equal(out[NEAR]>=0,q>=0)
    assert set(out)==set(ASSIGNED)and np.all(~(q>=0)|(out[OPEN]>=0))
    use=ck[FIXED]
    return dict(ids=z['ids'],available=allowed.any(1),proposed=allowed.sum(1),
                admitted=use.any(1),choices=use.sum(1),
                offered=np.column_stack([ck[k].sum(1)for k in ASSIGNED]))|out



def spec(s):
    return dict(code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),menu=sha(DUE),stage=s,
         arms=list(ASSIGNED),through=THIRD,fee=PREMIUM,minimum=ENOUGH,
         dependencies=[sha(Path(m.__file__))for m in (value_localpay,value_crossoptions,
             value_feedbackplan,value_revising,value_listorder,value_localized)])


def note(s):return SLIPS/s/'complete.json'


@lru_cache(2)
def execute(s):
    a=menu();f=note(s);cfg=spec(s);tic=monotonic()
    if not f.exists():
        assert not (OUT/'frozen.json').exists()
        files={};rows=[]
        for t in TASKS:
            g=f.parent/(t+'.json');p=g.with_suffix('.npz')
            if not g.exists():
                z=prior(t,s);d=decide(t,z,a[t])
                r=[]
                for k in ASSIGNED:
                    q=d[k];ids=q[q>=0]
                    r.append(dict(task=t,arm=k,booked=len(ids),n=len(q),terms=len(set(ids)),
                              proposed=int((d['offered'][:,ASSIGNED.index(k)]>0).sum()),
                              options=int(d['offered'][:,ASSIGNED.index(k)].sum())))
                write_file(p,d);publish(g,dict(cfg=cfg,rows=r,file=sha(p)))
            h=read(g)
            assert cfg==h['cfg']and h['file']==sha(p)
            files[t]=sha(g);rows+=h['rows']
            print(utc(),t,[(r['arm'],r['booked'])for r in h['rows']if r['arm']in (BOTH,OPEN,COST,
                       NO_TOPIC,NO_WORD,NEITHER)],flush=True)
        publish(f,dict(cfg=cfg,files=files,rows=table(f.with_suffix('.csv'),rows),utc=utc(),
                     seconds=monotonic()-tic))
    d=read(f);assert d['cfg']==cfg and d['rows']==sha(f.with_suffix('.csv'))


def orders(t,s):
    execute(s)
    f=note(s);g=f.parent/(t+'.json');p=g.with_suffix('.npz')
    assert read(f)['files'][t]==sha(g)and read(g)['file']==sha(p)
    with np.load(p,allow_pickle=False)as a:d=dict(a)
    np.testing.assert_equal(prior(t,s)['ids'],d['ids'])
    return d


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('menu',CLOSE,'review'))
    a=p.parse_args()
    if a.step=='menu':
        for t,z in menu().items():print(t,len(z['terms']),len(z['slots']))
    else:execute(a.step)
