"""Mechanism audit for the previously issued requests only. Do not search again or refit the monitor."""
from value_witnesssync import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    lru_cache,ArgumentParser,DAY,Counter,defaultdict,data,digest,save_npz,SETUP,BUFFER,H,MINUTE,
    datetime,timezone,WAIT,START,STOP,date_clock,REGIONS,locations,ORIGIN,LOCAL,STATUS,write_file,
    SPEC,DESK,HOME,WEATHER,DELAY,stop,days,array_key,file_key,pack,seal,open_book,EXCHANGE,REPORTER,PANEL,calendar,final,catalog,scope,address,
    fixed,combine,prior,TRAIN,EARLY,CLOSE,eligible,batches,subset_,
    possible,pay,amounts,price,accepted,MAXIMUM,RIDGE,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,
    starting,strict,mark,freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,
    request,REVISION,SYSTEM,LIMIT,storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,
    MOTIVE,plan,jobs_path,done_path,clean,prepare,empirical,unique_past,UNIT,K,
    ROOT,VAULT,BEFORE,TRAINED,MISPAIRED,AVERAGE,AXES,EPS,EVENT_MIN,CLOSE_BY,DECLARED,aligned,note,model)
import value_witnessmodel,value_casebooks,value_casehistory,value_pairedask
from value_caseindex import query,statements,order
from value_casequestions import TOKEN
from itertools import combinations,permutations
import value_caseindex,value_casequestions,value_countertopic,value_incrementask
from value_witnessask import (DRAFT,IDEAS,WORDS,FIRST_MAP,MAX_SOURCES,SUBJECT,SOURCE,MATCH,TASK,SEARCH,
     ACTUAL,pair,context,terms,corpus,encode,index,first)
from value_actionloss import infer
from value_casereturn import trial_readings
from value_replyorder import evaluate_actions,price as ask_price
from value_purchases import weights,value
import value_witnessask,value_actionloss,value_casereturn,value_replyorder,value_purchases
from value_witnessread import (SINGLE,RIVAL,SOLO,CLOCKS,CONTROLS,KEYS,TRAIL,PROFILES,program,canonical,
    read_order,collect,auxiliary,records)
import value_witnessread
from value_caserevise import (NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,LEVELS,FACTOR,SUBJECT as BOTH)
import value_caserevise
from value_witnessrevise import (REVISED,FEEDBACK,RECORDS,ROUTED,after,saved,updated)
import value_witnessrevise
from value_witnessledger import (RANK,FIXED,CLEVER,REFER,BARE,OLD,EQUAL,UNLEARN,BASEWORD,ORIGINAL,
    COMPARE,POOL,STAGE,PROTOCOL,FIT,forms,automatics,lists,programs,ledger,earned,performance)
from value_caseorders import reserve_force
import value_witnessledger,value_caseorders
from value_witnessorders import (TRIAL,DIR,OPEN,ALLOWED,CHEAP,AUTO_RAW,IGNORE,MATCHED,OPTIONAL,
    BY_SOURCE,BY_EVENT,FIXED_DAY,EQUAL_AGENT,EQUAL_AUTO,LAGGED,MORE,VERSIONS,COPIES,LABELS,
    main,additional,meta,register,commands)
from value_countertest import TOP,probe,seen
import value_witnessorders,value_trials,value_countertest
from value_witnesstrial import audit,RUN
from value_casebooks import NAMES,bars,series,FUNDS,LAG,statistics,FIELDS,GROUP
from value_witnessmodel import history,features,path
import value_witnesstrial,value_eventrows
from scipy.special import expit
from itertools import chain
from value_witnesssync import STUDY,STORAGE,GROUPS,ALL,INTACT,SNAP,NAME,names,primary,ordering,synchronized
import value_witnesssync


def cfg():
    return dict(study=STUDY,stage=CLOSE,code=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
        models=sha(FIT),prior=sha(mark(TRIAL,CLOSE)),declared=sha(meta(CLOSE)),schedule=sha(PROTOCOL),
        groups=[list(v)for v in GROUPS],tests=primary(),paths=[sha(Path(p.__file__))for p in
             (value_witnesssync,value_witnesstrial,value_witnessorders,value_witnessread,
              value_actionloss,value_countertest,value_eventrows,value_casebooks,value_trials)])


def apply(t,z,q,budget,number,mode):
    i=np.flatnonzero(q>=0)
    indices=q[i];which,inv=np.unique(indices,return_inverse=True)
    commands_=[programs(t)[k]for k in which]
    b=combine(t);assert b['end'].max()<z['times'].min()
    original=collect(t,commands_,b['ix'],views=(TRAINED,))[TRAINED]
    readings=np.full((len(q),len(which)),np.nan)
    readings[i,inv]=budget['value'][number]
    x,ready=infer(b['p'].mean(0),b['y'],original,z['p'].mean(0),readings)
    counts={}
    for name in ('latest','known','bill','records'):
        n=np.zeros(readings.shape,int)
        n[i,inv]=budget[name]
        counts[name]=n
    flat=np.full_like(q,-1);flat[i]=inv
    g=dict(x=x,ready=ready,seen=np.isfinite(readings),a=earned(t)[TRAINED+'_scales'][which],**counts)
    u,c,d=audit(z,flat,g,mode,None)
    u['request']=np.broadcast_to(q,u['pred'].shape).copy()
    strict(z,u)
    return u,c,d


def suite(t,s):
    assert s==CLOSE
    z=prior(t,s);ordered=commands(t,s)
    d=result(TRIAL,t,s)
    out={k:pick(d,k)for k in (PRIOR,PRIMARY,BOTH,MATCHED,BY_EVENT,BARE,BY_SOURCE)}
    assert np.array_equal(out[PRIMARY]['p'],z['p'])
    keep=np.flatnonzero(ordered[BOTH]>=0)
    rows=[];traces={}
    for group in GROUPS:
        titles=names(group)
        for k in group:np.testing.assert_equal(ordered[k]>=0,ordered[BOTH]>=0)
        if not len(keep):
            for k in titles:out[k]=out[PRIMARY]
            continue
        assert t in eligible()
        menu=programs(t)
        entries=[[menu[j]for j in ordered[k][keep]]for k in group]
        data_=synchronized(t,z['ix'][keep],entries)
        label=titles[0]
        traces[label+'_mask']=np.packbits(data_['used'],axis=-1)
        traces[label+'_entities']=data_['sources']
        traces[label+'_times']=data_['clock']
        traces[label+'_values']=data_['value']
        for j,(k,a)in enumerate(zip(group,titles)):
            item,cost,m=apply(t,z,ordered[k],data_,j,k)
            out[a]=item
            assert np.array_equal(item['request'],out[k]['request'])
            if j:
                np.testing.assert_equal(item['observed'],out[label]['observed'])
                for key in ('cost','hits','documents'):np.testing.assert_equal(traces[label+'_'+key],m[key])
            traces.update({a+'_'+h:v for h,v in m.items()})
            rows.append(dict(task=t,arm=a,minutes=data_['ledger'],adjusted=int(data_['adjusted'][j]),**cost))
    header=STORAGE/(t+'.json')
    if not header.exists():
        write_file(header.with_suffix('.npz'),dict(ids=z['ids'],selected=keep,**traces))
        publish(header,dict(config=cfg(),rows=rows,file=sha(header.with_suffix('.npz'))))
    m=read(header)
    assert m['rows']==rows and m['file']==sha(header.with_suffix('.npz'))and m['config']==cfg()
    return out


def run():
    tic=monotonic();spec=cfg()
    freeze(STUDY,CLOSE,spec,suite,False)
    f=STORAGE/'complete.json';rows=[];checks={}
    for t in TASKS:
        h=STORAGE/(t+'.json');r=read(h)
        assert r['config']==spec and r['file']==sha(h.with_suffix('.npz'))
        rows+=r['rows']
        checks[t]=sha(h)
    if not f.exists():
        publish(f,dict(spec=spec,checks=checks,rows=table(f.with_suffix('.csv'),rows),
              seconds=monotonic()-tic,utc=utc(),outputs=sha(mark(STUDY,CLOSE))))
    b=read(f)
    assert b['spec']==spec and b['checks']==checks and b['rows']==sha(f.with_suffix('.csv'))
    assert b['outputs']==sha(mark(STUDY,CLOSE))
    review_calibration(STUDY)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=(CLOSE,'compare'))
    if p.parse_args().stage==CLOSE:run()
    else:evaluate(STUDY,'dose',primary())
