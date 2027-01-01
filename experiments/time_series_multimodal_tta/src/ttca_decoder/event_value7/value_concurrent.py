"""Match a proposed qualification on the same historical record and at its decisive time step."""
from value_data import (np,Path,read,sha,digest,monotonic,utc,publish,save_npz,table,ArgumentParser,
   SEED,SEEDS,TASKS,SPEC,OUT,CACHE,DAY,lru_cache,Counter,defaultdict,data,SETUP,
   training,vote,stats,prefix,input_path,limits)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_pricedesk import (SHELF,AREA_,SIGNED,PREVIOUS,CASH,OPTION,ADDED,EARLY,TRAIN,CLOSE,
       PHASES,ALL,catalogue,get,DELIVERY)
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_purchases import weights,value,ENOUGH,post_value
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_firmness import origin,PRIOR,PRIMARY
from value_backcast import delivery,absent,moved
from value_reachability import band,possible
import value_entrant,value_pricedesk,value_actionloss,value_purchases,value_assimilate
from value_wager import COST,PAID,setup,prices,joined,utility,frames
from value_seek import (write,request,REVISION,SYSTEM,LIMIT,w)
from value_recipe import verify
from value_topicviews import stemming
from value_speechbank import BLOCK as STOPWORDS
import value_wager,value_seek,value_recipe,value_topicviews
import re,json
from value_briefdesk import (CASES,SUBJECT,GROUND,PROPOSE,SHIFT,NOSCORE,UNTOLD,SIMPLE,WROTE,NUM,PAGES,
           caption,context,first,proposals,cases,show)
from value_fundindex import ASSETS
from itertools import product
import value_briefdesk
from value_marketlink import (TARGET,OPEN,WORDS,OPTIONS,assigned,resolve,SYMBOL)
from value_livebid import TRIAL as PREMIUM,GRANDFATHER,RESEARCH
import value_marketlink,value_livebid

from value_measurement import (stamp as orders_done,assigned_orders,base,source,PLAN,CLOUD,MODE,OPTIONAL,
       GENERATED,SAME,BASE as RANK,POOL,FLAT,EARLIER,NEW,FUND,CONTRACT,PRIORITY,SUBJECT_ONLY,REWRITE_ONLY,
       AFFIRMATIVE,AGGREGATE,MEASURE,SHARED,choices,rank)
import value_measurement
from value_waiter import (gather,previous,readout,replay,invoice,CHARGE,SILENT,FORCED,LAGGED,PRIOR_QUERY)
import value_waiter
from value_reconsiderseq import (PATH,VIEW,CHOICE,MATCHED,LEARN,NOFEED,PERMUTE,NONE,GEN,INDIRECT,ORDERED,
         OFFERS,POSITION,alias,address,gains,records,answers)
import value_reconsiderseq
from value_renewseq import (BOTH,CYCLE,UNRESTRICTED,AUTO,CONTROL,EXACT,WITHHOLD,NO_HINT,
              board,lead,first,TRIAL as SHORT,stamp as incomplete,purchase as prior_order)
import value_renewseq
from value_fullreply import (TRIAL as PAID_PRICED,stamp as full_stamp,purchase as renewed,parsed)
from value_cardsheet import (load as sheets,MARK as BULLETINS,WORDS,GUIDANCE,WEATHER,PUBLIC,QUOTE,VX,SPC)
import value_cardsheet,value_fullreply
from value_pricedesk import (summarize,BASE as REDUCTIONS)
from value_recipe import SOURCE
from value_reconsiderseq import normalized
from value_reasons import PROOF
import value_reasons
from value_qualification import (HOME,SEEN,WRITTEN,COMPILED,TRACE,FOIL,ZERO,CONCEPT,TYPES,COUNT,EARLIEST,
               documents,candidate,columns,schema,compiled)
from value_actionloss import condition,control,REGULARIZATION,ZOOM
from value_assimilate import normal,fit_step,shift,RIDGE
import value_qualification

TREE=HOME/'synchronous'
LEDGER=TREE/'complete.json'
MATCH='concurrent'
DECOY='offtime'
BOOK=(MATCH,DECOY)
INSTANCE='at'
RANGE='scope'
CROSS='conditional'
FEATURES=(INSTANCE,RANGE,CROSS)
COMMON='history'
TERM='keyword'
COLLECT='all'
BASELINE='alone'
DELAYED='prior'
FILLED='nonempty'
MODES=(*TYPES,COMMON,TERM,COLLECT)
BLANK='absent'
OUTDATED=24*3600


def passage(t,j):
    rows,_,book=catalogue(t)
    m=rows[j];keys=list(columns(t,j));uid=data(t)
    n=len(uid['ids'])
    if m['family'] in ADDED:
        ids=[j]+[columns(t,j)[k]for k in keys]
        x=book['x'][:,None,ids]
        times=book['at'][:,ids]
        assert (times[np.isfinite(x[:,0])]>0).all()
        assert ((times==0)|((times>0)&(times<uid['times'][:,None]))).all()
        a,b=x[:,:,0],x[:,:,1:]
    else:
        trace=sheets(t)[m['product']]
        fields=[trace['fields'].index(k)for k in [m['field']]+keys]
        x=trace['x'][:,:,fields]
        a,b=x[:,:,0],x[:,:,1:]
        np.testing.assert_allclose(summarize(a,m['summary']),book['x'][:,j])
        np.testing.assert_array_equal(trace['time'],book['at'][:,j])
    assert a.shape[:2]==b.shape[:2]and len(a)==n
    # Forecast strips cover the day following issue, which need not equal the target day.
    good=(uid['times']==uid['start'])if m['axis']=='prospective'else np.ones(n,bool)
    return m,keys,a,b,good


def together(h,w,op,at=MATCH):
    n,d=h.shape
    assert w.shape[:2]==h.shape and at in BOOK
    mask=np.isfinite(h)
    if op=='maximum':k=np.argmax(np.where(mask,h,-np.inf),axis=1)
    elif op=='minimum':k=np.argmin(np.where(mask,h,np.inf),axis=1)
    else:k=d-1-mask[:,::-1].argmax(1)
    if at==DECOY:
        # Same issue, half a period away, without spillover to a later release.
        w=np.roll(w,d//2,axis=1)
    x=w[np.arange(n),k]
    if op=='change':
        first=mask.argmax(1)
        x=x-w[np.arange(n),first]
    z=np.where(mask[:,:,None],w,np.nan)
    n0=np.isfinite(z).sum(1)
    mean=np.where(n0>0,np.nansum(z,1)/np.maximum(1,n0),np.nan)
    if op=='mean':x=mean
    return np.where(mask.any(1)[:,None],x,np.nan),mean


def matrix(t,j,at):
    m,keys,a,b,good=passage(t,j)
    main=catalogue(t)[2]['x'][:,j].copy()
    primary,mean=together(a,b,m['summary'],at)
    valid=good&np.isfinite(main)
    main[~valid]=np.nan
    x=np.where(valid[:,None,None],np.stack([primary,mean],2),np.nan)
    return keys,main,x


def explain(c,x,ok,n):
    # Remove structure predictable from the current beliefs plus the main answer.
    d=c.shape[1]
    counts=ok[:n].astype(float)
    weight=counts.T@((c[:n,:,None]*c[:n,None,:]).reshape(n,-1))
    coef=c[:n].T@(x[:n]*counts)
    penalty=np.diag([EPSILON]+[REGULARIZATION]*(d-1))
    beta=np.linalg.solve(weight.reshape(-1,d,d)+penalty,coef.T[...,None])[...,0]
    e=(x-c@beta.T).clip(-ZOOM,ZOOM)
    return np.where(ok,e,0.)


def design(p,u,primary,detail,i,j):
    n=len(i)
    z,known=normal(primary[i,None],primary[j,None])
    raw=detail.reshape(len(detail),-1)
    b,have=normal(raw[i],raw[j])
    k=detail.shape[1]
    first=b[:,::2]
    # An exception should be visible at the time of the anchor as well as over the full record.
    interaction=z*first
    joint=np.concatenate([b,interaction],axis=1)
    valid=np.concatenate([have,have[:,::2]&known],axis=1)
    control_=np.column_stack([condition(np.vstack([p,u])),z,z**2])
    center=explain(control_,joint,valid,n)
    parts=np.stack([center[:,:2*k:2],center[:,1:2*k:2],center[:,2*k:]],axis=-1)
    mask=np.stack([valid[:,:2*k:2],valid[:,1:2*k:2],valid[:,2*k:]],axis=-1)
    assert np.isfinite(parts).all()and not np.any(parts[~mask])
    return parts,mask


def fisher(p,features,truth):
    # One regularized multinomial Newton step. No refit on a current response.
    n,k=p.shape;d=features.shape[1]
    grad=features.T@(np.eye(k)[truth]-p)
    mx=np.eye(k)[None]*p[:,None,:]-p[:,:,None]*p[:,None,:]
    info=(features[:,:,None]*features[:,None,:]).reshape(n,-1).T@mx.reshape(n,-1)
    full=info.reshape(d,d,k,k).transpose(0,2,1,3).reshape(d*k,d*k)
    beta=np.linalg.solve(full+np.eye(d*k)*RIDGE,grad.ravel()).reshape(d,k)
    assert np.max(abs(beta.sum(1)))<1.e-7
    return beta


def clip(update):
    norm=np.maximum(1.,abs(update).max(-1,keepdims=True)/MAXIMUM)
    q=update/norm
    assert np.isfinite(q).all()and (abs(q)<=MAXIMUM+EPSILON).all()
    return q


def read_pairs(p,u,truth,bits,flags,ids):
    assert len(p)==len(truth)and len(bits)==len(p)+len(u)and bits.shape==flags.shape
    n=len(p)
    if not len(ids):return np.zeros_like(u),np.zeros(len(u),bool)
    x=bits[:,ids].reshape(len(bits),-1)
    valid=flags[:,ids].reshape(len(bits),-1)
    good=(valid[:n].sum(0)>=ENOUGH)&(np.ptp(x[:n],axis=0)>EPSILON)
    # Collapse duplicate calibrated columns by training observations alone.
    if not good.any():return np.zeros_like(u),np.zeros(len(u),bool)
    _,unique=np.unique(x[:n,good].T,axis=0,return_index=True)
    assert len(unique)
    x=x[:,good][:,unique];ok=valid[n:,good][:,unique].any(1)
    coef=fisher(p,x[:n],truth)
    delta=clip(x[n:]@coef)
    assert not np.any(delta[~ok])
    return delta,ok


def keyword(t,j,keys,width):
    if width==0:return []
    terms=lambda x:set(value_marketlink.terms(x))
    asked=terms(SPEC[t]['question']+' '+' '.join(SPEC[t]['classes']))
    items=columns(t,j);roster=catalogue(t)[0]
    def weight(i):
        name=keys[i];m=roster[items[name]]
        overlap=terms(name+' '+m['quantity'])&asked
        return (-len(overlap),digest([SEED,item_key(t,j),name]))
    return sorted(range(len(keys)),key=weight)[:width]


def item_key(t,j):return t,alias(catalogue(t)[0][j])


def instructions(t,j,keys):
    codes=compiled(t)
    x={}
    for tag in TYPES:
        tip=codes[j,tag]if (j,tag)in codes else dict(keys=[])
        x[tag]=[keys.index(k)for k in tip['keys']]
    x[TERM]=keyword(t,j,keys,len(x[TRACE]))
    x[COLLECT]=list(range(len(keys)))
    return x


def rank(p,y,features,flags,width):
    # A supervised competitor with exactly as many additional columns as the author.
    n=len(p)
    if not width:return []
    mat=features[:n].reshape(n,-1)
    gain=mat.T@(np.eye(p.shape[1])[y]-p)
    norm=np.square(mat).sum(0)[:,None]+RIDGE
    gain=(gain**2/norm).sum(1).reshape(features.shape[1],-1)
    score=(gain*(flags[:n].sum(0)>=ENOUGH)).mean(1)
    return np.argsort(-score,kind='stable')[:width].tolist()


def trial(t,j,z,train,apply,p,u,y,books):
    # The same answer, the same dates and the same clock under every competing policy.
    out={}
    for when,(keys,main,x)in books.items():
        if len(keys):
            bits,flags=design(p,u,main,x,train,apply)
            config=instructions(t,j,keys)
            config[COMMON]=rank(p,y,bits,flags,len(config[TRACE]))
        for tag in MODES:
            if when==DECOY and tag!=TRACE:continue
            name=when+'_'+tag
            if len(keys):
                col=config[tag]
                change,ok=read_pairs(p,u,y,bits,flags,col)
            else:
                col=[];change=np.zeros_like(u);ok=np.zeros(len(u),bool)
            assert np.all(change[~ok]==0.)
            out[name]=(change,ok,col)
    return out


def history(t,j):
    z=joined(t);g=prices(t);p=z['p'].mean(0);items=frames(z,setup(t)[3])
    books={a:matrix(t,j,a)for a in BOOK}
    records=[];ids=[]
    # Estimate only on the later segment, after every narrative example has settled.
    truth=setup(t)[2]
    for segment,old,now in items:
        if segment!=1:continue
        result=trial(t,j,z,z['ix'][old],z['ix'][now],p[old],p[now],truth[old],books)
        records.append(result);ids.extend(now)
    select=np.flatnonzero(g['block']==1)
    np.testing.assert_array_equal(g['index'][select],ids)
    ids=np.array(ids)
    output={}
    for rule in records[0]:
        moves=np.concatenate([d[rule][0]for d in records])
        ok=np.concatenate([d[rule][1]for d in records])
        primary=g['delta'][select,j]
        base=clip(moves+primary)
        standalone=evaluate(z,ids,moves[:,None,:],truth)
        total=evaluate(z,ids,base[:,None,:],truth)
        output[rule]=dict(change=moves,active=ok,main=primary,new=base,
            base_brier=g['brier'][select,j],base_net=g['net'][select,j],
            verify_brier=standalone[0][:,0],verify_net=standalone[1][:,0],
            joint_brier=total[0][:,0],joint_net=total[1][:,0])
    return output


def settings():
    return dict(code=sha(Path(__file__)),source=sha(COMPILED),clock=sha(SIGNED),size=COUNT,
            basis=sha(PAID),fees=CHARGE,reliability=ENOUGH,seeds=list(SEEDS),seed=SEED,limit=MAXIMUM,
            methods=list(MODES),step=UNIT,reader=sha(Path(value_assimilate.__file__)))


def build():
    f=LEDGER;cfg=settings();tic=monotonic()
    if f.exists():assert read(f)['spec']==cfg;return
    files={};summaries=[]
    for t in TASKS:
        pending=candidate(t)
        for j in pending:
            p=TREE/(t+'_'+str(j)+'.npz');flag=p.with_suffix('.json')
            if not flag.exists():
                changes=history(t,j)
                raw={k+'__'+u:v for k,rows in changes.items()for u,v in rows.items()}
                if p.exists():
                    with np.load(p,allow_pickle=False)as g:
                        for k,v in raw.items():np.testing.assert_array_equal(v,g[k])
                else:save_npz(p,**raw)
                publish(flag,dict(spec=cfg,hash=sha(p),headers=list(changes)))
            note=read(flag)
            if note['spec']!=cfg:
                # Pre-fix files never ran the added-market branch with its absent-clock guard.
                assert catalogue(t)[0][j]['family']==PREVIOUS
                before='6741ae85afabc4d0648c7268c0b59bd185fd2f584b12760bb1707c0d816d3fdf'
                assert note['spec']==dict(cfg,code=before)
            assert note['hash']==sha(p)
            key=t+'_'+str(j);files[key]=sha(flag)
            with np.load(p,allow_pickle=False)as g:row=dict(g)
            for k in note['headers']:
                summaries.append(dict(task=t,index=j,policy=k,
                         **{i:float(v.sum())for i,v in quantities(row,k).items()if v.ndim==1}))
        print(utc(),t,len(pending),round(monotonic()-tic,1),flush=True)
    publish(f,dict(spec=cfg,files=files,audit=table(TREE/'history.csv',summaries),utc=utc(),seconds=monotonic()-tic))


def quantities(items,k):
    return {i.split('__')[1]:v for i,v in items.items()if i.startswith(k+'__')}


@lru_cache(84)
def logs(t,j):
    cfg=settings();f=LEDGER
    ledger=read(f);name=t+'_'+str(j)
    p=TREE/(name+'.npz');flag=p.with_suffix('.json')
    assert ledger['spec']==cfg and ledger['files'][name]==sha(flag)and read(flag)['hash']==sha(p)
    with np.load(p,allow_pickle=False)as src:return dict(src)


if __name__=='__main__':ArgumentParser().parse_args();build()
