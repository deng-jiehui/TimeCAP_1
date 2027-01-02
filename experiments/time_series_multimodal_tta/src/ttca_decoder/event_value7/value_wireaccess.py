"""Enforce sequential access to paid fields. Substitution controls are catalogue diagnostics."""
from value_crosscredit import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,write_file,digest,lru_cache,WORK,BANK,BULLETIN,LIVE,SERIES,PANEL,scope,calendar,
    TRAINED,MISPAIRED,AVERAGE,AXES,UNIT,K,RIDGE,stop,panel,receipt,eligible,aligned,archive,
    estimates,inputs,regions,SPEC,combine,prior,TRAIN,EARLY,CLOSE,batches,subset_,possible,
    pay,amounts,accepted,MAXIMUM,TOL,ENOUGH,PRIMARY,PRIOR,COMP,REDACT,ALWAYS,starting,strict,mark,
    freeze,metadata,review_calibration,evaluate,reserve,result,pick,write,request,REVISION,SYSTEM,LIMIT,
    storage,vi,META,signature,re,TOPIC,TEXT,FIRST,PAID,HIDDEN,MOVED,MOTIVE,plan,jobs_path,done_path,clean,
    prepare,question,fixed,LEVELS,FACTOR,BOTH,NO_TOPIC,NO_WORD,NEITHER,SHUFFLED,FLIPPED,Counter,
    control,normal,shift,fit_step,initial,ROUTES,OBSERVED,query,canon,order,SUMMARY,run,credit,witnesses)
import value_crosscredit,value_casequestions,value_gaugeask
from value_crossproposal import display
from value_topiccredit import split_times
from value_issuelexicon import stable
from value_soloarchive import weights,value,reserve_force,ask_price,TOP,probe,seen,PREMIUM,unique_int
from value_crossoptions import bids
import value_crossforecast,value_crossproposal,value_issuelexicon,value_soloarchive

from value_pricewire import BASE,ARCHIVE,START as LISTED,NEW,listings,indices,build
from value_assimilate import MIN,RIDGE as PENALTY,EPS
from value_actionloss import infer,REGULARIZATION
from value_crossproposal import intro
from value_crossconfirm import STATS,SCHEME,EXTRA
import value_pricewire,value_assimilate,value_actionloss,value_topiccredit

from value_wirelearn import (LEDGER,learn,memory,first_left,screen,name,groups,auto)
import value_wirelearn,value_crossproposal

from value_wireask import (TOPICS,FOLLOW,STEP,topics,vectors,find,texts)
import value_wireask

from value_wiremenu import (TRIAL,MENU,AUTO,TARGET,QUERY,WIDE,SINGLE,FIRST_ONLY,EARLIER,PEER,CPI,
             REPLACE,EACH,LEARNED,menus)
import value_wiremenu,value_topicvalue

from value_wireread import PREPARED,ledger,replay,adjust
import value_wireread

from value_wirebuy import (note,order,requested,FIRST_ARMS,FORCED,UNFILTERED)
from value_countertest import deliver
import value_wirebuy,value_countertest

from value_pricewire import DAY

FULL='plan_both'
ONCE='same_first'
FIX='exact_receipt'
DAY_AUTO='same_day'
IDENT='same_first_auto'
SAFE='auto_optional'
ABSENT='price_mask'
LAGGED='price_week'
DELAY='prior_issue'
DELTA=7*DAY
CONTROL=(FULL,ONCE,FIX,DAY_AUTO,IDENT,SAFE,ABSENT,LAGGED,DELAY,REDACT,ALWAYS)
ARMS=(*FIRST_ARMS,*CONTROL)


def requests(n,f):
    # Negative = no purchase. A field index of zero is a valid reading.
    out=np.full((len(n),2),-1,int)
    sel=n>=0
    out[sel]=f[n[sel]]
    return out


def singles(q,link):
    v=q.copy()
    v[q>=0]=link[q[q>=0]]
    return v


def fresh_indices(a,i,fields,mode):
    hot=fields>=0
    at=np.broadcast_to(i[:,None],fields.shape).copy()
    news=hot&(a['kind'][fields]==NEW)
    if mode==DELAY:at-=1
    elif mode==LAGGED:
        # Reconstruct a stale news feed on the last scheduled date at least seven days earlier.
        earlier=np.searchsorted(a['time'],a['time'][i]-DELTA,side='right')-1
        at=np.where(news,earlier[:,None],at)
    return at,hot&(at>=0),news


def load(a,i,orders,mode=''):
    # All field lookups, including controls, must have a receipt. No unpurchased value may be read.
    at,valid,news=fresh_indices(a,i,orders,mode)
    b=dict(order=orders,edition=at,paid=(orders>=0),prices=news)
    for name_ in ('bill','when','row','other','x'):
        out=np.full(at.shape,np.nan if name_=='x'else 0,dtype=float if name_=='x'else int)
        show=valid
        if name_=='x':
            if mode==REDACT:show=valid&False
            if mode==ABSENT:show=valid&~news
        out[show]=a[name_][at[show],orders[show]]
        b[name_]=out
    b['seen']=b['row']>0
    b['active']=np.isfinite(b['x'])
    assert np.all(b['when']<a['time'][i,None])and np.all(b['seen']<=b['paid'])
    assert np.array_equal(b['seen'],b['bill']>0)
    assert not np.any(b['active']&~b['seen'])
    if mode not in (ABSENT,REDACT):np.testing.assert_equal(b['active'],b['seen'])
    return b


def ask_union(a,i,forms,orders,mode=''):
    # Different arms that buy the same reading use the exact same value.
    ticket=np.zeros((len(i),a['x'].shape[1]),bool)
    offer=np.zeros((len(i),len(forms)),bool)
    for q in orders:
        rows=np.flatnonzero(q>=0)
        offer[rows,q[rows]]=True
        cols=requests(q,forms)
        for j in cols.T:
            mask=j>=0
            ticket[mask,j[mask]]=True
    subset=np.unique(np.where(ticket)[1]);good=ticket[:,subset]
    panel_=np.where(good,subset[None],-1)
    data=load(a,i,panel_,mode)
    return subset,good,offer,data['x']


def read_orders(a,h,ii,z,old,model,orders,mode=''):
    n=len(ii);k=z['p'].shape[-1]
    forms=np.asarray(model['forms'],int)
    subset,good,offer,readings=ask_union(a,ii,forms,orders,mode)
    result=np.zeros((n,len(forms),k));observed=np.zeros(offer.shape,bool)
    if not len(subset):return result,observed,0
    mapping=np.full(len(a['kind']),-1,int);mapping[subset]=np.arange(len(subset))
    selected=np.flatnonzero(offer.any(0))
    local=np.where(forms[selected]>=0,mapping[forms[selected]],-1)
    assert np.array_equal(local>=0,forms[selected]>=0)
    history=a['x'][np.ix_(h,subset)]
    assert old['end'].max()<z['times'].min()
    x,y=adjust(history,readings,old['y'],old['p'].mean(0),z['p'].mean(0),local)
    # Never expose a jointly calculated answer to a row where only the first field was ordered.
    result[:,selected]=np.where(offer[:,selected,None],x,0.)
    observed[:,selected]=offer[:,selected]&y
    return result,observed,int(good.sum())


def signs(z,x):
    return np.sign(np.take_along_axis(x,z['p'].mean(0).argmax(-1)[:,None],axis=1)[:,0]).astype(int)


def release(plan,link,d,first_signal,first_present,z):
    result=singles(plan,link)
    may=(plan>=0)&(plan!=result)
    j=np.flatnonzero(may)
    q=result[j]
    values=np.zeros_like(z['p'][0])
    values[j]=first_signal[j,q]
    sense=signs(z,values)
    keep=d['continue_if'][plan[j],sense[j]+1]&first_present[j,q]
    result[j[keep]]=plan[j[keep]]
    return result


def select(score,backup,choices):
    assert len(choices)
    v=score[choices]
    if v.max()<=0:v=backup[choices]
    return int(choices[np.argmax(v)])


def alternatives(a,ii,forms,d,model,main):
    items=np.asarray(model['options'][WIDE],int)
    proposed=requests(main,forms)
    actual=load(a,ii,proposed,REDACT)
    chosen={arm:main.copy()for arm in (FIX,DAY_AUTO,IDENT)}
    possible_=np.zeros((len(main),2),bool)
    for j in np.flatnonzero(main>=0):
        # The same-day match never sees even service availability. Exact is an intervention on the receipt.
        length=1+int(proposed[j,1]>=0)
        use=items[(forms[items,1]>=0)==(length==2)]
        if not len(use):continue
        x=forms[use,:length];bill=a['bill'][ii[j],x]
        same=use[np.all(bill==actual['bill'][j,:length],1)]
        first=use[x[:,0]==proposed[j,0]]
        possible_[j]=[len(same)>0,len(first)>0]
        for arm,candidates in ((FIX,same),(DAY_AUTO,use),(IDENT,first)):
            if len(candidates):
                chosen[arm][j]=select(d['primary'][j],d['backup'][j],candidates)
    for q in chosen.values():np.testing.assert_equal(requests(q,forms)>=0,actual['paid'])
    response=load(a,ii,requests(chosen[FIX],forms),REDACT)
    np.testing.assert_equal(response['bill'],actual['bill'])
    np.testing.assert_equal(response['seen'],actual['seen'])
    return chosen,possible_


def ordered(a,old,h,z,ii,d,model):
    link=np.array(model['single'],int)
    initial=[singles(d[k],link)for k in FIRST_ARMS]
    x,ok,cost=read_orders(a,h,ii,z,old,model,initial)
    q={k:release(d[k],link,d,x,ok,z)for k in FIRST_ARMS}
    main=q[BOTH]
    alt,matched=alternatives(a,ii,np.asarray(model['forms'],int),d,model,main)
    q.update(alt)
    q[FULL]=d[BOTH];q[ONCE]=singles(main,link)
    q[SAFE]=q[DAY_AUTO]
    for k in (REDACT,ALWAYS,ABSENT,LAGGED,DELAY):q[k]=main
    assert set(q)==set(ARMS)
    return q,matched,cost
