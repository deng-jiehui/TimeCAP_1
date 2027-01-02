"""Reprice the same topics, word sets and subject roles after the repair of web page boundaries."""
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

TRIAL='recovered_news'
BASE=LOG/TRIAL
RAW=STORE/TRIAL
LEARNED=BASE/'fit.json'
COMPARABLE=ALIGNED+(SAME_TOP,FORCE,BROAD,DEFAULT)
EXTRA=ADDITIONAL
METRICS=tuple((JOINT,k)for k in CHANNELS)+((IDF,FIXED),)
INDEPENDENT='independent_role'
MODES=CHANNELS+(INDEPENDENT,)
PREFIX='bought'
NATIVE='adaptive'


def setup():
    return dict(module=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),card=sha(READY),
           prices=sha(FINISH),methods=list(MODES),options=list(COMPARABLE),extra=list(EXTRA),
           code=[sha(Path(m.__file__))for m in (value_pageparts,value_pagematch,value_articletrial,
              value_articletrade,trade,receipt,value_articlelens)])


def root(method):
    return (IDF,FIXED)if method==INDEPENDENT else (JOINT,method)


def repair(d,label,panels):
    name,mode=root(label)
    if not panels:return d
    j=list(d['by']).index(SUBJECT)
    raw=d[name].copy()
    m=panels[name]
    np.testing.assert_equal(raw[:,:,j],m['original'])
    raw[:,:,j]=m[mode]
    # Every treatment still pays to scan all pages. For the omission control the reader
    # receives zero counts; retaining the number of pages cannot activate a zero-search row.
    return d|{name:raw}


def panel(t,z,units,index):
    if not units or 'by'not in units:return {}
    j=list(units['by']).index(SUBJECT)
    if not np.any(units['doc'][:,j]):return {}
    return {k:match(t,z,k,index,units['buy'])for k in VIEWS}


def fit_paths(t):return BASE/(t+'.json'),RAW/(t+'.npz')


def fit():
    tic=monotonic();c=setup()
    if not LEARNED.exists():
        files={};rows=[]
        for t in TASKS:
            f,p=fit_paths(t)
            if not f.exists():
                z=train(t);terms=market(t)[1]
                old,d=open_store(t,True)
                panels=panel(t,z,d,list(range(len(terms))))
                result_={};audit=[];keys={}
                for label in MODES:
                    k,method=root(label)
                    a=repair(d,label,panels)
                    changed=0 if not terms else int(np.count_nonzero(a[k]!=d[k]))
                    previous='';r=None
                    if not changed:previous='previous_'+k;r=old[k]
                    elif panels:
                        # Identical tasks and views reuse one computation, even within this run.
                        for key,b in keys.items():
                            if np.array_equal(a[k],b):
                                previous=key
                                r={x.split('__',1)[1]:value for x,value in result_.items()if x.startswith(key+'__')}
                                break
                    if r is None:
                        r=price_data(z,transform(a,k),terms)
                        keys[label]=a[k]
                    result_.update({label+'__'+x:v for x,v in r.items()})
                    audit.append(dict(task=t,view=label,modified_cells=changed,from_cache=previous,
                         requests=len(terms),events=int(a[k].sum())if terms else 0))
                write_file(p,result_)
                publish(f,dict(config=c,rows=audit,hash=sha(p)))
            v=read(f);assert v['config']==c and v['hash']==sha(p)
            files[t]=sha(f);rows+=v['rows']
            print(utc(),t,round(monotonic()-tic,2),flush=True)
        publish(LEARNED,dict(config=c,tasks=files,table=table(LEARNED.with_suffix('.csv'),rows),
                    utc=utc(),seconds=monotonic()-tic))
    assert read(LEARNED)['config']==c


def learned(t):
    f,p=fit_paths(t)
    a=read(LEARNED)
    assert a['config']==setup()and a['tasks'][t]==sha(f)and read(f)['hash']==sha(p)
    out={k:{}for k in MODES}
    with np.load(p,allow_pickle=False)as f:
        for name in f:
            label,field=name.split('__')
            out[label][field]=f[name]
    return out


def offered(method,arm,base=NATIVE):return base+'_'+method+'__'+arm


def decisions(t,s,z):
    old=assigned(t,s,z);prices=learned(t);bank,terms,_=market(t)
    b,a=forecast(z);plans={}
    for label in MODES:
        which=root(label)[0]
        info=appoint(b,a,bank,terms,*agenda(t,z,prices[label]))
        for mode in COMPARABLE:
            plans[offered(label,mode,PREFIX)]=old[JOINT+'_'+mode]
            plans[offered(label,mode)]=info[mode][0]
        if label==FIXED:
            for mode in EXTRA:plans[offered(label,mode)]=info[mode][0]
    return plans


def booked(s):return BASE/s/'purchases.json'


def lock(s):
    tic=monotonic();f=booked(s)
    cfg_=dict(phase=s,cfg=setup(),old=sha(stamp(s)),fit=sha(LEARNED))
    if not f.exists():
        files={};counts=[]
        for t in TASKS:
            p=f.parent/(t+'_orders.npz');h=p.with_suffix('.json')
            if not h.exists():
                z=new_prior(t,s)
                q=decisions(t,s,z)
                n=market(t)[1];lengths=np.array([len(w)for w in n],int)
                rows=[]
                for label,v in q.items():
                    take=v[v>=0]
                    rows.append(dict(task=t,arm=label,paid=len(take),words=int(lengths[take].sum())))
                write_file(p,dict(ids=z['ids'],names=list(q),queries=np.stack(list(q.values()))))
                publish(h,dict(cfg=cfg_,rows=rows,file=sha(p)))
            m=read(h);assert m['cfg']==cfg_ and m['file']==sha(p)
            files[t]=sha(h);counts+=m['rows']
        publish(f,dict(cfg=cfg_,files=files,table=table(f.with_suffix('.csv'),counts),
                    utc=utc(),seconds=monotonic()-tic))
    assert read(f)['cfg']==cfg_
    return sha(f)


def reserved(t,s,z):
    f=booked(s);p=f.parent/(t+'_orders.npz');h=p.with_suffix('.json')
    assert read(f)['files'][t]==sha(h)and read(h)['file']==sha(p)
    with np.load(p,allow_pickle=False)as a:
        np.testing.assert_equal(a['ids'],z['ids'])
        return dict(zip(map(str,a['names']),a['queries'],strict=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('fit',CLOSE,'review'))
    s=p.parse_args().phase
    if s=='fit':fit()
    else:print(lock(s))
