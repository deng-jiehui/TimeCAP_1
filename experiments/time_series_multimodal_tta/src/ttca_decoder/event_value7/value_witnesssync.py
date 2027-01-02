"""Intervene at the input of the monitor. Synchronize slots before any numeric report is read."""
from value_witnesstrial import (OUT,CACHE,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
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

STUDY='witnessminutes'
STORAGE=ROOT/'synchronized'
GROUPS=((BOTH,MATCHED),(BOTH,BY_EVENT),(BOTH,BARE),(BOTH,BY_SOURCE),
        (BOTH,MATCHED,BY_EVENT,BARE,BY_SOURCE))
ALL='all'
INTACT='full'
SNAP='pair'
NAME='synchronized'


def names(v):
    prefix=ALL if len(v)>2 else v[-1]
    return [prefix+'_'+k for k in v]


def primary():
    return [','.join((*names(v),PRIMARY))for v in GROUPS]


def ordering(group,anchor):
    # Exact repetitions paired first. Preserve returned order among the remaining slots.
    assert len(group)==len(anchor)==len(set(group))==len(set(anchor))
    remaining=iter(x for x in group if x not in anchor)
    return [a if a in group else next(remaining)for a in anchor]


@lru_cache(1)
def feed():
    z=catalog('C2');d=series();axis=d['stamp'];tick=d['ok']
    flags=[];stream=[];index=list(FUNDS)
    assert np.array_equal(d['times'],z['time'])
    assert (axis[:,-1]+LAG<z['time']).all()
    for name in z['entities']:
        if name in NAMES:
            r=bars(name)
            np.testing.assert_equal(axis,r['stamp'])
            np.testing.assert_equal(tick,r['valid'])
            arr=r['x']
        else:arr=d['x'][index.index(name)]
        stream.append(arr)
        flags.append(tick&np.isfinite(arr).all(2))
    # Shared fixed background. It does not change when altering the new report.
    spy=statistics(d['x'][index.index('SPY')],tick,False)
    return dict(available=np.stack(flags,axis=1),values=np.stack(stream,axis=1),hours=tick,stamp=axis,
                move=spy['move'],late=spy['late'])


def sync(available,eligible,express):
    # A common observation interval is chosen from time tags and the previously trained support mask only.
    # No return, realized event, estimated event probability or label is used.
    axes=available.all(0)
    endpoints=np.broadcast_to(eligible,axes.shape)
    assert not np.any(axes&~endpoints)
    start=endpoints.argmax(-1)
    valid=(axes.sum(-1)*2>=endpoints.sum(-1))&(axes.argmax(-1)-start<5)&(axes[:,-5:].any(1))
    valid&=express.all(0)
    return axes&valid[:,None]


def numeric(d,z,days_,who,axes):
    # Recalculate the changed intraday observations on exactly these times. The pre-existing median
    # of previous sessions, and same-day index background, remain fixed for both parties.
    x=d['values'][days_,who]
    ok=d['hours'][days_]
    assert not np.any(axes&~d['available'][days_,who])
    before=z['x'][days_,who]
    a=statistics(np.where(axes[:,:,None],x,np.nan),ok,False)
    fields=list(FIELDS[GROUP])
    panel=np.column_stack([a[k]if k in a else np.full(len(x),np.nan)for k in fields])
    orig=before[:,fields.index('volume')]
    earlier=before[:,fields.index('activity')]
    activity=np.where(orig==a['volume'],earlier,earlier+(a['volume']-orig))
    panel[:,fields.index('activity')]=activity
    panel[:,fields.index('relative')]=a['move']-d['move'][days_]
    panel[:,fields.index('lateedge')]=a['late']-d['late'][days_]
    return panel


@lru_cache(1)
def final_state():
    c='C2';z=catalog(c)
    with np.load(path(c,0),allow_pickle=False)as f:
        start=max(int(k.split('_')[-1])for k in f.files if k.startswith(TRAINED+'_'))
        beta=f[TRAINED+'_'+str(start)]
    a,b=history(z,z['time'][start]).T
    assert z['time'][start]>z['due'].max()
    return start,beta,a,b


def revised(z,new,days_,who):
    start,beta,a,b=final_state()
    assert np.all(days_>=start)
    _,u,_=features(z['x'][a,b],new,len(z['entities']),b,who,a)
    v=expit(u@beta)
    established=model('C2')[TRAINED][days_,who]
    return np.where(np.isfinite(established)&np.isfinite(new).any(1)[:,None],v,np.nan)


def synchronized(t,ix,programs_):
    # Holds the training fits, statements, cutoffs and ordered requests fixed.
    # All passive calendars are passed through without change.
    assert PANEL[calendar(t)]==EXCHANGE
    z=catalog(calendar(t));d=feed()
    p=model(calendar(t))[TRAINED]
    u=aligned(t,ix);assert np.min(u)>=0
    groups=[];lhs=[];rhs=[]
    for seq in programs_:
        groups.append([ordering(r[0],old[0])for r,old in zip(seq,programs_[0])])
        lhs.append([r[1]for r in seq]);rhs.append([r[2]for r in seq])
    g=np.asarray(groups);a=np.asarray(lhs)[:,:,None];b=np.asarray(rhs)[:,:,None]
    day=np.broadcast_to(u[None,:,None],g.shape)
    caps=np.isfinite(p[day,g,a])&np.isfinite(p[day,g,b])
    assert np.all(z['when'][day,g]<z['time'][day])
    have=d['available'][day,g]
    k,n,m=g.shape
    available=have.reshape(k,n*m,-1)
    paid=sync(available,np.repeat(d['hours'][u],m,axis=0),caps.reshape(k,n*m))
    broad=np.broadcast_to(paid,available.shape)
    cost=paid.sum(1).reshape(n,m)
    at=np.repeat(d['stamp'][u],m,axis=0)
    latest=np.where(paid,at+LAG,0).max(1).reshape(n,m)
    hands=(cost>0)
    assert np.all(latest<z['time'][u,None])
    # Score each unique changed input once. Preserve unaffected cached states exactly.
    output=p[day,g].copy()
    needs=np.any(available!=broad,axis=2)&np.broadcast_to(paid.any(1),available.shape[:2])
    d1=day.ravel();d2=g.ravel()
    keep=np.flatnonzero(needs.ravel())
    if len(keep):
        changed=broad.reshape(-1,broad.shape[-1])[keep]
        orders=np.column_stack((d1[keep],d2[keep],np.packbits(changed,axis=1)))
        _,first_,labels=np.unique(orders,axis=0,return_index=True,return_inverse=True)
        i=keep[first_]
        new=numeric(d,z,d1[i],d2[i],changed[first_])
        assert np.isfinite(new).any(1).all()
        val=revised(z,new,d1[i],d2[i])
        output.reshape(-1,output.shape[-1])[keep]=val[labels.reshape(-1)]
    left=np.take_along_axis(output,np.broadcast_to(a,g.shape)[...,None],axis=-1)[...,0]
    right=np.take_along_axis(output,np.broadcast_to(b,g.shape)[...,None],axis=-1)[...,0]
    diff=np.where(a==b,left,left-right)
    ok=hands[None]
    score=np.where(hands.sum(1)>0,np.where(ok,diff,0.).sum(2)/np.maximum(1,hands.sum(1)),np.nan)
    assert np.all(np.isfinite(score)==(hands.sum(1)>0)[None])
    base=digest(np.packbits(paid).tolist())
    return dict(value=score,bill=cost.sum(1),known=hands.sum(1),latest=latest.max(1),
          ledger=base,adjusted=needs.sum(1),records=hands.sum(1),sources=g,clock=at,
          used=paid.reshape(n,m,-1))


def preflight():
    z=catalog('C2');d=feed();p=model('C2');start=final_state()[0]
    i,e=np.nonzero((z['when']>0)&(z['time'][:,None]>=z['time'][start]))
    # Only numerical consistency checks. No accuracy analysis or query choice uses these records.
    test=(z['time'][i]<stop('C2')+90*DAY)
    i=i[test];e=e[test]
    assert len(i)
    x=numeric(d,z,i,e,d['available'][i,e])
    np.testing.assert_allclose(x,z['x'][i,e],rtol=1.e-12,atol=1.e-12)
    val=revised(z,x,i,e)
    np.testing.assert_allclose(val,p[TRAINED][i,e],rtol=1.e-11,atol=1.e-11)
    print(utc(),len(i),'cached readings reconstructed',flush=True)


if __name__=='__main__':
    ArgumentParser().parse_args()
    preflight()
