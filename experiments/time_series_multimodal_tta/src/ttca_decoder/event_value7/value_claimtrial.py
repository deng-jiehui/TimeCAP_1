"""Matched retrieval, withheld contents, revised questions and the price of declining to change."""
from value_claimtrade import (OUT,CACHE,Path,SEED,SEEDS,SETUP,TASKS,np,read,sha,publish,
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
     SUBJECT_STEP,KEY_STEP,headlines,
     TRIAL,ROOT,RAW,FINISH,REDUCED,INDEPENDENT,FIXED,LIMITED,LIMIT_AUTO,OVERRIDE,SCENARIOS,
     EXCEPTIONS,COMPARABLE,MODELS,fit_config,files,book,title,decisions,mark_,spec,reserve,reserved)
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
import value_claimtrade,value_countertest

PAST=ROOT/'receipts'
PAID_CASES={k:tuple(title(k,a,v)for v in (INDEPENDENT,FIXED)for a in REDUCED)for k in SCENARIOS}
EXTRA=EXCEPTIONS+(ALWAYS,)
ARMS=OPEN+tuple(v for a in PAID_CASES.values()for v in a)+EXTRA
GROUPS={**FRAMES,**{'matched_'+k:v for k,v in MARGINAL.items()}}
MARGINS=len(GROUPS)*len(factorial.DIRECTIONS)
CROSS=factorial.cross


def primary():
    a=[PRIOR,PRIMARY,MEAN,past.FULL,SAME,DEFAULT,BROAD,SAME_STAT,SAME_SEM,SAME_TOP,REDACT,ALWAYS,
       FORCE,COLD,NO_WORD,NO_TOPIC,NEITHER,'auto_terms','statistical_topic',STATISTICAL,SEMANTIC,
       'auto_auto',OVERRIDE]
    a+= [title(m,FULL,FIXED)for m in SCENARIOS]
    l=[','.join([FULL,*a]),LIMITED+','+LIMIT_AUTO]
    for k,v in MARGINAL.items():l.append(','.join([v[3],*v[:3],MEAN]))
    return l


def further():
    a=[','.join([FULL,'reverse_subject','reverse_terms',DRAFTING,'semantic_topic',
       'untrained_subject','trained_subject_cold_terms','statistical_terms',past.INDEPENDENT])]
    a+=[','.join([title(k,FULL),FULL,MEAN,title(k,SAME),title(k,BROAD)])for k in SCENARIOS]
    a+=[','.join([title(k,FULL,FIXED),title(k,SAME,FIXED)])for k in SCENARIOS]
    return a+[BROAD+','+MEAN,FORCE+','+OVERRIDE]


def setting(s):
    return dict(owner=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),stage=s,treatments=list(ARMS),
         other=list(BASES),parent=sha(mark(past.TRIAL,s)),orders=sha(mark_(s)),controls=primary(),
         secondary=further(),cells={k:list(v)for k,v in GROUPS.items()},modules=[sha(Path(v.__file__))
            for v in (value_claimtrade,value_claimread,value_clippingtrade,value_clippingreceipt,
                  value_trials,value_countertest,value_pairs,past,factorial)])


def entries(d,ids):
    return {k:v[:,ids]if v.ndim==3 or (v.ndim==2 and k.split('_')[-1]not in ('stamp','count'))else v
               for k,v in d.items()}


def response(before,z,old,here,requests,buy,mode):
    h=convert(old,mode);u=convert(here,mode)
    answer=read_signal(before,z,h,u)
    assert not np.any(answer['hit'][~buy])and not np.any(answer['shift'][~buy])
    assert np.all(answer['stamp']<z['times'])
    if mode=='repeat':num=here['older_count']
    else:num=here['count'][:,-1]
    # Source and page ablations at fixed cost mask information after scanning.
    orig=here['count'][:,:-1].sum(1)
    traffic=orig+num
    def all_(v):return buy*v[:,None]
    return dict(seen=answer['hit'],x=answer['shift'],ready=answer['ready'],known=answer['known'],
          bill=all_(traffic),latest=all_(answer['stamp']),words=buy*np.array([2*size(q)for q in requests]),
          pages=all_(orig),blocks=all_(num),extent=all_(traffic),station=u['raw'][:,:,-1],
          report=u['raw'][:,:,:-1].sum(-1),posts=buy.astype(np.int32)*0)


def resolve_all(t,s,z):
    orders=reserved(t,s,z);source=book(t);d=source[2];before=train(t)
    ids,buy,mapping=collect(orders,len(z['ids']))
    if ids:
        queries=[source[1][i]for i in ids]
        current=retrieve_(z,queries,buy)
        previous=entries(d['observed'],ids)
    rows=[];e={};methods={}
    for k in MODELS:
        g=response(before,z,previous,current,queries,buy,k)if ids else empty(z)
        coef=d[k]['coeff'][ids]
        arms=OPEN if k==INITIAL else PAID_CASES[k]
        paired=seen(mapping[FULL],g,'seen')&seen(mapping[SAME],g,'seen')if k==INITIAL else None
        for a in arms+(EXTRA if k==INITIAL else ()):
            src={REDACT:FULL,LIMITED:FULL,LIMIT_AUTO:SAME,ALWAYS:FULL,OVERRIDE:FORCE}.get(a,a)
            q=mapping[src];original=orders[src]
            option=REDACT if a==REDACT else ALWAYS if a in (ALWAYS,OVERRIDE)else FULL
            cap=paired if a in (LIMITED,LIMIT_AUTO)else None
            item,b,h=decode(z,q,coef,g,original,option,cap)
            methods[a]=item;e[a]=h;rows.append(dict(task=t,arm=a,**b))
    def check(names):
        for label in names[1:]:
            for key_ in ('untaken','words','cost','pages','blocks','extent'):
                np.testing.assert_equal(e[label][key_],e[names[0]][key_])
    check(COMPARABLE+(REDACT,ALWAYS,LIMITED,LIMIT_AUTO))
    check((FORCE,OVERRIDE))
    for names in MARGINAL.values():check(names)
    for k in SCENARIOS:
        check((title(k,FULL),title(k,SAME)))
        for a in REDUCED:
            for v in ('q','words','untaken'):np.testing.assert_equal(e[a][v],e[title(k,a,FIXED)][v])
    for field in ('p','pred'):np.testing.assert_equal(methods[REDACT][field],z[field])
    np.testing.assert_equal(methods[LIMITED]['observed'],methods[LIMIT_AUTO]['observed'])
    assert set(e)==set(methods)==set(ARMS)
    return {a:methods[a]for a in ARMS},rows,e


def suite(t,s):
    z=new_prior(t,s);d=result(past.TRIAL,t,s)
    u={k:pick(d,k)for k in BASES}
    for k in ('p','pred'):np.testing.assert_equal(u[MEAN][k],z[k])
    scores,rows,traces=resolve_all(t,s,z)
    assert not set(scores).intersection(u)
    f=PAST/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),
             **{k:np.stack([v[k]for v in traces.values()])for k in traces[FULL]}))
        publish(f,dict(cfg=setting(s),rows=rows,file=sha(p)))
    b=read(f)
    assert b['cfg']==setting(s)and b['file']==sha(p)and b['rows']==rows
    return u|scores


def run(s):
    if s=='details':evaluate(TRIAL,'secondary',further());return
    now=monotonic();reserve(s);cfg=setting(s)
    assert len(set(ARMS))==len(ARMS)
    pairs(primary());pairs(further())
    freeze(TRIAL,s,cfg,suite,False)
    f=PAST/s/'complete.json';rows=[];files={}
    for t in TASKS:
        path_=f.parent/(t+'.json');m=read(path_)
        assert m['cfg']==cfg and m['file']==sha(path_.with_suffix('.npz'))
        files[t]=sha(path_);rows+=m['rows']
    if not f.exists():
        publish(f,dict(cfg=cfg,files=files,trial=sha(mark(TRIAL,s)),table=table(f.with_suffix('.csv'),rows),
                 seconds=monotonic()-now,utc=utc()))
    v=read(f)
    assert v['cfg']==cfg and files==v['files']and sha(mark(TRIAL,s))==v['trial']
    assert sha(f.with_suffix('.csv'))==v['table']
    if s==CLOSE:review_calibration(TRIAL)


def joint(panel,names,count):
    for group,labels in GROUPS.items():
        with patch.object(factorial,'ARMS',labels):
            for x in CROSS(panel,names,MARGINS):
                yield x|dict(effect=group+'_'+x['effect'])


def contrast():
    now=monotonic()
    effects=pairs(primary())
    names=list(dict.fromkeys(name for group in effects for name in group))
    spec=dict(stage=CLOSE,trial=TRIAL,definition=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
             cells={k:list(a)for k,a in GROUPS.items()},direct=[list(v)for v in effects],base=sha(mark(TRIAL,CLOSE)),
             costs=sha(PAST/CLOSE/'complete.json'),blocks=list(BLOCKS),replicas=REPS,
             family='paired and twelve factorial contrasts adjusted separately. History for development only.',
             code=[sha(Path(v.__file__))for v in (value_claimtrade,value_claimread,value_clippingreceipt,value_clippingtrade,factorial,value_pairs,evaluator)])
    stage=BASE/TRIAL/'factor';f=stage/'complete.json'
    if f.exists():
        t=read(f);assert t['spec']==spec
        for k,v in t['files'].items():assert sha(stage/(k+'.csv'))==v
        return
    assert not (OUT/'frozen.json').exists()
    arrays={};targets={}
    for task in TASKS:
        data=result(TRIAL,task,CLOSE)
        arrays[task]=align(data,{n:pick(data,n)for n in names})
        targets[task]=training(task)[data['ix']]
    with patch.object(factorial,'cross',joint):
        summary=factorial.comparisons(arrays,targets,pairs=effects)
    for r in summary['factorial']+summary['paired']:
        if r['block']==BLOCKS[0] and r['task']=='equal7':
            label=r['effect']if 'effect'in r else r['left']+' '+r['right']
            print(label,*(round(r[k]*100,4)for k in ('f1','f1_lo','f1_hi','f1_adjusted_lo','f1_adjusted_hi','auroc')),
                  r.get('fixes',''),r.get('harms',''),r.get('mcnemar_p',''))
    save_summary(stage,summary,spec,now)



if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=(CLOSE,'review','factor','details'))
    s=p.parse_args().stage
    if s=='factor':contrast()
    else:run(s)
