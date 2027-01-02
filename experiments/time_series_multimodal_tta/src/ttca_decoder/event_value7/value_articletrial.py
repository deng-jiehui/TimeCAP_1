"""Hold the schedule fixed when testing the requirement that both terms share a document."""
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
from value_articletrade import (SOFT,SCHEMES,TRIAL,HOME_,SPACE,FINISH,STORED,WITNESS,
     ADDITIONAL,MODES,MAIN_ARM,ANCHOR,HIDDEN,COPY,KEYED,cfg,transform,open_store,stamp,lock,assigned)
from value_family import BASE
from value_pairs import align,save_summary,REPS,BLOCKS,evaluator
from value_data import training
from unittest.mock import patch
import value_factorials as factorial
import value_pairs,value_articletrade

RESULTS=HOME_/'decisions'
HIST='fixed_'
SWITCH='transfer_'
ALIGNED=(FULL,SAME,SAME_SEM,SAME_STAT)
JOINT_PAIRED=JOINT+'_'+SAME
GROUPS={k:tuple(JOINT+'_'+v for v in a)for k,a in
        (FRAMES|{'matched_'+a:b for a,b in MARGINAL.items()}).items()}
MARGINS=len(GROUPS)*len(factorial.DIRECTIONS)
CROSS=factorial.cross


def primary():
    checks=[PRIOR,PRIMARY,MEAN,past.FULL,FULL,SAME,SAME_SEM,BROAD,ANCHOR,HIDDEN]
    checks.extend(JOINT+'_'+k for k in WITNESS if k!=FULL)
    for m in (ANY,IDF,SHIFT,SOFT):
        checks.extend(m+'_'+k for k in (FULL,SAME,BROAD))
    checks.extend(m+'_'+SWITCH+FULL for m in SCHEMES if m!=JOINT)
    checks.extend(m+'_'+SWITCH+SAME for m in (ANY,IDF,SOFT))
    checks.extend(m+'_'+SWITCH+SAME_SEM for m in (IDF,SOFT))
    checks.extend(k for name,a in GROUPS.items()if not name.startswith('matched')for k in a[:3])
    terms=[','.join([MAIN_ARM,*dict.fromkeys(checks)]),KEYED+','+COPY]
    for name,a in GROUPS.items():
        if name.startswith('matched'):
            terms.append(','.join([a[3],*a[:3]]))
    return terms


def secondary():
    groups=[]
    for a in (ANCHOR,):
        rest=[FULL,MEAN,JOINT+'_fixed_'+SAME]
        rest+=[j+'_fixed_'+FULL for j in SCHEMES if j!=JOINT]
        groups.append(','.join([a,*rest]))
    for m in (ANY,IDF,SHIFT,SOFT,TWO,SCORE):
        groups.append(','.join([m+'_'+FULL,MEAN,m+'_'+SAME,m+'_'+SAME_SEM,m+'_'+BROAD,m+'_'+FORCE]))
    return groups


def settings(s):
    return dict(definition=sha(Path(__file__)),input=cfg(),stage=s,seed=SEED,seeds=list(SEEDS),
        scheduled=sha(stamp(s)),original=sha(mark(ORIGINAL,s)),transfer=list(ALIGNED),
        primary=primary(),secondary=secondary(),cells={k:list(v)for k,v in GROUPS.items()},
        version=sha(Path(value_articletrade.__file__)),base=list(BASELINE))


def work(orders):
    # Include equal-time crossovers with different readings of the exact same keywords.
    groups={}
    for k in SCHEMES:
        q={name:v for name,v in orders.items()if name.startswith(k+'_')}
        if k!=JOINT:
            for a in ALIGNED:q[k+'_'+SWITCH+a]=orders[JOINT+'_'+a]
        assert FULL in WITNESS and k+'_'+FULL in q
        groups[k]=q
    assert sum(len(v)for v in groups.values())==len(orders)+len(ALIGNED)*(len(SCHEMES)-1)
    return groups


def response(before,after,method,units,windows,index,active):
    p=transform(units,method,index)
    q=transform(windows,method,active=active)
    h=read_signal(before,after,p,q)
    assert np.all(h['stamp']<after['times'])
    assert not h['hit'][~active].any()and not h['shift'][~active].any()
    provider=np.asarray(windows['source'])
    masks=(provider==PUBLISHED,provider==TALK,~np.isin(provider,INVENTORY))
    def n(m):return active*windows['doc'][:,m].sum(1)[:,None]
    def matches(m):return q['raw'][:,:,m].sum(-1)
    lengths=[len(w)for w in windows['terms']]
    return dict(seen=h['hit'],x=h['shift'],known=h['known'],ready=h['ready'],
        bill=active*windows['doc'].sum(1)[:,None],latest=active*h['stamp'][:,None],
        words=active*np.asarray(lengths,int)[None,:],pages=n(masks[0]),blocks=n(masks[2]),
        extent=active*windows['size'].sum(1)[:,None],station=matches(masks[2]),
        report=matches(masks[0]),posts=matches(masks[1]))


def empty(z):
    x=np.zeros((len(z['ids']),0),int)
    return dict(seen=x>0,ready=x>0,known=x,bill=x,x=np.zeros((*x.shape,z['p'].shape[2])),latest=x,
                words=x,pages=x,blocks=x,extent=x,station=x,report=x,posts=x)


def evaluate_all(t,s,z):
    q=assigned(t,s,z);groups=work(q)
    earlier=train(t)
    a,past_units=open_store(t,True)
    idx,buy,mapping=collect({k:v for members in groups.values()for k,v in members.items()},len(z['ids']))
    if idx:
        windows=extract(t,z,idx,buy)
        np.testing.assert_equal(windows['by'],past_units['by'])
        np.testing.assert_equal(windows['heads'],past_units['heads'][idx])
    methods={};rows=[];traces={}
    for method,plans in groups.items():
        active=np.zeros_like(buy)
        for name in plans:
            index=mapping[name];use=np.flatnonzero(index>=0)
            active[use,index[use]]=True
        g=response(earlier,z,method,past_units,windows,idx,active)if idx else empty(z)
        coef=a[method]['coeff'][idx]
        if method==JOINT:
            equal=seen(mapping[MAIN_ARM],g,'seen')&seen(mapping[JOINT_PAIRED],g,'seen')
        protocol={k:k for k in plans}
        if method==JOINT:protocol.update({HIDDEN:MAIN_ARM,KEYED:MAIN_ARM,COPY:JOINT_PAIRED})
        for output,src in protocol.items():
            limit=equal if output in (KEYED,COPY)else None
            mode=REDACT if output==HIDDEN else FULL
            u,b,d=decode(z,mapping[src],coef,g,plans[src],mode,limit)
            methods[output]=u;rows.append(b|dict(task=t,arm=output));traces[output]=d
    def check(keys):
        for h in CHECKS:
            for name in keys[1:]:
                np.testing.assert_equal(traces[name][h],traces[keys[0]][h])
    for k in SCHEMES:
        check([k+'_'+a for a in ALIGNED+(SAME_TOP,)])
    check([k+'_fixed_'+a for k in SCHEMES for a in ALIGNED])
    check([MAIN_ARM,HIDDEN,KEYED,COPY]+[k+'_'+SWITCH+a for k in SCHEMES if k!=JOINT for a in ALIGNED])
    for k,v in GROUPS.items():
        if k.startswith('matched'):check(v)
    for k in ('p','pred'):np.testing.assert_equal(methods[HIDDEN][k],z[k])
    np.testing.assert_equal(methods[KEYED]['observed'],methods[COPY]['observed'])
    return methods,rows,traces


def suite(t,s):
    z=new_prior(t,s);prev=result(ORIGINAL,t,s)
    base={k:pick(prev,k)for k in BASELINE}
    for k in ('p','pred'):np.testing.assert_equal(base[MEAN][k],z[k])
    methods,rows,traces=evaluate_all(t,s,z)
    assert not set(base).intersection(methods)
    f=RESULTS/s/(t+'.json');p=f.with_suffix('.npz')
    if not f.exists():
        write_file(p,dict(ids=z['ids'],arms=list(traces),**{k:np.stack([v[k]for v in traces.values()])
                  for k in traces[MAIN_ARM]}))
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
             code=[sha(Path(v.__file__))for v in (value_articletrade,value_articlelens,factorial,value_pairs,evaluator)])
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
