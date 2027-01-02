"""Isolate the repair, the use of recovered material, and the decision to reprice."""
from value_articlelens import (np,Path,SEED,SEEDS,OUT,TASKS,ArgumentParser,read,sha,publish,table,utc,
    monotonic,write_file,CLOSE,mark,result,pick,strict,train,new_prior,forecast,INVENTORY,side,REFERENCE,
    NAMES,PROVIDERS,desk,observed,BASES,OPEN,market,mandate,requested,FULL,SAME,SAME_SEM,SAME_STAT,
    BROAD,FORCE,NO_AUTO,REDACT,NOBROADCAST,ROOT,MEAN,PRIMARY,PRIOR,freeze,review_calibration,
    pairs,evaluate,past,ORIGINAL,trade,receipt,WIRE,REGIMES,ALLOWED,DATA,LABEL,load,files,vocabulary,
    PUBLISHED,TALK,HOME,HALF,readback,DAY,archive,portions,verify,catalog,HOURS,
    csr_matrix,lru_cache,defaultdict,Counter,finish,MARK,partition,select,counts,sliced,read_signal,
    collect,STRATA,ANY,TWO,WHOLE,JOINT,MAIN,REST,SHIFT,EXPECTED,IDF,SCORE,MASS,EACH,KEYS,
    NUMERIC,CHECK,roles,uncommon,extract)
from value_clippingtrade import agenda,appoint,price_data,DEFAULT,SAME_TOP,MARGINAL
from value_clippingdesk import measure
from value_clippingreceipt import decode,FRAMES,seen
from value_clippingtrial import BASES
from value_broadcastreplica import CHECKS,BASELINE
import value_articlelens,value_articleunits,value_articlerole,value_clippingstudy,value_trials
from value_articletrade import (SOFT,SCHEMES,TRIAL as PREVIOUS,HOME_,SPACE,FINISH,STORED,WITNESS,
     ADDITIONAL,MODES,MAIN_ARM,ANCHOR,HIDDEN,COPY,KEYED,cfg,transform,open_store,stamp,lock as ensure_old,assigned)
from value_family import BASE
from value_pairs import align,save_summary,REPS,BLOCKS,evaluator
from value_data import training
from unittest.mock import patch
import value_factorials as factorial
import value_pairs,value_articletrade
from value_pageparts import SUBJECT,LOG,STORE,BILL
from value_pagematch import (BOUNDARY,PRIMARY as VERIFIED,BRIEF,DIRECT,DISTINCT,BOTH as FIXED,LOCAL,
    SPURIOUS,REMOVED,CHANNELS,VIEWS,READY,card,compressed,match)
from value_articletrial import response,empty,ALIGNED,JOINT_PAIRED
import value_pagematch,value_articletrial,value_pageparts
from value_pagetrade import (TRIAL,BASE as PATH,RAW,LEARNED,COMPARABLE,EXTRA,INDEPENDENT,MODES,
    PREFIX,NATIVE,setup,root,repair,panel,learned,offered,booked,lock,reserved)
import value_pagetrade

RESULTS=PATH/'receipts'
MAIN_TREATMENT=offered(FIXED,FULL)
MATCH=offered(FIXED,SAME)
BASE_PLAN=offered(FIXED,FULL,PREFIX)
OLD=BASELINE+tuple(JOINT+'_'+v for v in COMPARABLE)
GROUPS={k:tuple(offered(FIXED,v)for v in a)for k,a in
        (FRAMES|{'matched_'+a:b for a,b in MARGINAL.items()}).items()}
MARGINS=len(GROUPS)*len(factorial.DIRECTIONS)
CROSS=factorial.cross


def primary():
    controls=[MAIN_ARM,JOINT_PAIRED,PRIOR,PRIMARY,MEAN,past.FULL,past.AUTO,SAME_SEM,BASE_PLAN,HIDDEN]
    controls.extend(offered(FIXED,k)for k in COMPARABLE if k!=FULL)
    controls.extend(offered(k,FULL)for k in MODES if k!=FIXED)
    controls.extend(offered(INDEPENDENT,k)for k in (SAME,SAME_SEM,BROAD))
    controls.extend(k for name,a in GROUPS.items()if not name.startswith('matched')for k in a[:3])
    compare=[MAIN_ARM,JOINT_PAIRED,MEAN]+[offered(k,FULL,PREFIX)for k in MODES if k!=FIXED]
    compare.extend(offered(FIXED,k,PREFIX)for k in (SAME,SAME_SEM))
    out=[','.join([MAIN_TREATMENT,*controls]),','.join([BASE_PLAN,*compare]),KEYED+','+COPY]
    for name,a in GROUPS.items():
        if name.startswith('matched'):out.append(','.join([a[3],*a[:3]]))
    return out


def secondary():
    return [','.join([offered(k,FULL),MEAN]+[offered(k,a)for a in (SAME,SAME_SEM,BROAD,FORCE)])
                for k in MODES if k!=FIXED]


def settings(s):
    return dict(algorithm=sha(Path(__file__)),code=sha(Path(value_pagetrade.__file__)),seed=SEED,seeds=list(SEEDS),
        history=setup(),stage=s,purchases=sha(booked(s)),prior=sha(mark(PREVIOUS,s)),
        receipts=sha(value_articletrial.RESULTS/s/'complete.json'),primary=primary(),secondary=secondary(),
        factors={k:list(v)for k,v in GROUPS.items()})


def lookup(t,s):
    s0=value_articletrial.RESULTS/s
    f=s0/(t+'.json');p=f.with_suffix('.npz')
    assert read(s0/'complete.json')['files'][t]==sha(f)and read(f)['file']==sha(p)
    rows={r['arm']:r for r in read(f)['rows']}
    with np.load(p,allow_pickle=False)as d:arr=dict(d)
    arms={v:i for i,v in enumerate(arr.pop('arms'))}
    arr.pop('ids')
    def reuse(name):
        return rows[name],{k:v[arms[name]]for k,v in arr.items()}
    return reuse


def evaluate_all(t,s,z):
    orders=reserved(t,s,z);a=learned(t)
    earlier=train(t);_,past_units=open_store(t,True)
    registry=market(t)[1]
    hist=panel(t,earlier,past_units,list(range(len(registry))))
    old=result(PREVIOUS,t,s);reused=lookup(t,s)
    ids,buy,mapping=collect(orders,len(z['ids']))
    no_history=not hist
    exposed=any(np.any(v['visible']&buy.any(1))for v in desk(z,REFERENCE,(PUBLISHED,))if v['provider']==SUBJECT)
    active=no_history and not exposed
    if not active and ids:
        today=extract(t,z,ids,buy)
        changes=panel(t,z,today,ids)
    methods={};rows=[];traces={}
    for label in MODES:
        k,view=root(label)
        offers={offered(label,arm,how):(arm,how)for how in (NATIVE,PREFIX)for arm in COMPARABLE}
        if label==FIXED:
            for arm in EXTRA:offers[offered(label,arm)]=(arm,NATIVE)
        direct={};cached={}
        for name,(arm,how)in offers.items():
            if active and (k==JOINT or how==NATIVE or arm in ALIGNED):
                prev=k+'_'+arm if k==JOINT or how==NATIVE else k+'_transfer_'+arm
                cached[name]=prev
            else:direct[name]=name
        if label==FIXED:
            for name,src in [(HIDDEN,MAIN_TREATMENT),(KEYED,MAIN_TREATMENT),(COPY,MATCH)]:
                if active:cached[name]=name
                else:direct[name]=src
        for name,last in cached.items():
            item=pick(old,last)
            b,d=reused(last)
            o=MAIN_TREATMENT if name in (HIDDEN,KEYED)else MATCH if name==COPY else name
            np.testing.assert_equal(orders[o],d['q'])
            methods[name]=item;traces[name]=d;rows.append(b|dict(arm=name,cached=1))
        if not direct:continue
        used=np.zeros_like(buy)
        for name in direct.values():
            qi=mapping[name];i=np.flatnonzero(qi>=0);used[i,qi[i]]=True
        if ids and not active:
            g=response(earlier,z,k,repair(past_units,label,hist),repair(today,label,changes),ids,used)
        elif ids:
            # Crossover not present in the old study, no repair of any row at this site.
            current=extract(t,z,ids,used)
            g=response(earlier,z,k,past_units,current,ids,used)
        else:g=empty(z)
        co=a[label]['coeff'][ids]
        if label==FIXED:equal=seen(mapping[MAIN_TREATMENT],g,'seen')&seen(mapping[MATCH],g,'seen')
        for name,src in direct.items():
            opt=REDACT if name==HIDDEN else FULL
            allow=equal if name in (KEYED,COPY)else None
            u,b,d=decode(z,mapping[src],co,g,orders[src],opt,allow)
            methods[name]=u;rows.append(b|dict(task=t,arm=name,cached=0));traces[name]=d
    def check(keys):
        for k in keys[1:]:
            for field in CHECKS:np.testing.assert_equal(traces[keys[0]][field],traces[k][field])
    for label in MODES:
        check([offered(label,k)for k in ALIGNED+(SAME_TOP,)])
    check([offered(label,k,PREFIX)for label in MODES for k in ALIGNED])
    check([MAIN_TREATMENT,HIDDEN,KEYED,COPY])
    for name,group in GROUPS.items():
        if name.startswith('matched'):check(group)
    for k in ('p','pred'):np.testing.assert_equal(methods[HIDDEN][k],z[k])
    np.testing.assert_equal(methods[KEYED]['observed'],methods[COPY]['observed'])
    ordering=list(orders)+[HIDDEN,KEYED,COPY]
    assert set(methods)==set(ordering)
    return {k:methods[k]for k in ordering},rows,traces


def suite(t,s):
    z=new_prior(t,s);prev=result(PREVIOUS,t,s)
    base={k:pick(prev,k)for k in OLD}
    for k in ('p','pred'):np.testing.assert_equal(base[MEAN][k],z[k])
    methods,rows,traces=evaluate_all(t,s,z)
    assert not set(base).intersection(methods)
    f=RESULTS/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),**{k:np.stack([v[k]for v in traces.values()])
                  for k in traces[MAIN_TREATMENT]}))
        publish(f,dict(cfg=settings(s),rows=rows,file=sha(p)))
    assert read(f)==dict(cfg=settings(s),rows=rows,file=sha(p))
    print(utc(),s,t,len(methods),flush=True)
    return base|methods


def run(s):
    if s=='secondary':evaluate(TRIAL,'secondary',secondary());return
    tic=monotonic();lock(s);c=settings(s)
    pairs(primary());pairs(secondary())
    freeze(TRIAL,s,c,suite,False)
    f=RESULTS/s/'complete.json';rows=[];hashes={}
    for t in TASKS:
        path=f.parent/(t+'.json');r=read(path)
        assert r['cfg']==c and r['file']==sha(path.with_suffix('.npz'))
        rows+=r['rows'];hashes[t]=sha(path)
    if not f.exists():
        publish(f,dict(cfg=c,files=hashes,table=table(f.with_suffix('.csv'),rows),
               trial=sha(mark(TRIAL,s)),utc=utc(),seconds=monotonic()-tic))
    d=read(f)
    assert d['cfg']==c and d['files']==hashes and d['trial']==sha(mark(TRIAL,s))
    assert d['table']==sha(f.with_suffix('.csv'))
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
             costs=sha(RESULTS/CLOSE/'complete.json'),blocks=list(BLOCKS),replicas=REPS,
             family='paired and twelve factorial contrasts adjusted separately. History for development only.',
             code=[sha(Path(v.__file__))for v in (value_pagetrade,value_articletrial,factorial,value_pairs,evaluator)])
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
    p.add_argument('stage',choices=(CLOSE,'review','factor','secondary'))
    s=p.parse_args().stage
    if s=='factor':contrast()
    else:run(s)
