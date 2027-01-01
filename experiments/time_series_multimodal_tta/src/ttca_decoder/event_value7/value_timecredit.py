"""Route a check using chronological rewards, contrastive semantic eligibility or the frozen 9B assessment."""
from value_stress import (BASE,SEED,SEEDS,TASKS,ROOT,OUT,Path,sha,read,publish,table,digest,Counter,np,
   monotonic,utc,lru_cache,ArgumentParser,topics,DEPLOY,load,slot,KINDS,token,VERSION,opinions,newest,effects,
   record_ids,condition,posterior,absent,strict,freeze,review_calibration,phases,EPS,training,mark,pick,
   result,limit,priors,possible,context,policy,MIN,PERIODS,VIEWS,MODES,history,learn,modify,note,prices,
   semantic,PARENT,store,defaultdict,METHODS,credit,log,replacements,earlier)
from value_semantic import Vectors,SPEC,signature,query,description,closing,sqlite3,DB
import value_stress,value_robust,value_reroute,value_semantic

TRIAL='chrono'
TARGET=BASE/'records'
TESTS=(*MODES,*METHODS,'strict','robust')
NORMAL=('language','vector','proximity','blind')
DEFEND=('surplus','robust','full','center','positive')


@lru_cache(14)
def permission(t,s):
    # The closest unrelated forecasting question is a negative semantic control.
    plain=semantic(t,s)[0].clip(min=0.)
    with closing(sqlite3.connect(f'file:{DB}?mode=ro',uri=True))as fh:
        vec=Vectors(fh)
        negatives=[vec[signature(query(SPEC[u]['question']))]for u in TASKS if
                    SPEC[u]['classes']!=SPEC[t]['classes']]
        contrast=np.array([max(np.array(negatives)@vec[signature(query(description(item)))])
                           for item in topics(t,s)])
    ranks=opinions(s)[t]
    direct=np.array([x['mean'][0]for x in ranks])
    relevant=np.array([x['related']for x in ranks])
    return dict(language=direct*relevant,vector=plain*(plain>contrast),proximity=plain,blind=plain*0+1.,
         related=relevant.astype(float),broad=direct,direct=direct*np.array([x['direct']for x in ranks]),
         margin=(plain-contrast).clip(min=0.))


@lru_cache(560)
def allowed(t,s,method,order,price):
    gate,score=credit(t,s,method)
    weight=permission(t,s)[order]
    if price=='replicated':score=(score>0)*policy(t,s,'auto')
    elif price=='mixed':score=np.sqrt(score*policy(t,s,'auto'))
    elif price=='local':score=(score>0)*policy(t,s,'simple')
    else:assert price=='fresh'
    values=weight*score
    return values,gate


def feasible(z,old,gate,method):
    p=z['p'].mean(0)
    raw=np.broadcast_to(old[None],(len(p),*old.shape))
    shift=modify(p[:,None],raw,gate,method)
    q=condition(z['p'][:,:,None],shift)
    revised=(z['off'][:,:,None]+z['slope'][:,:,None]*q).argmax(-1)
    return (revised!=z['pred'][:,:,None]).any((0,2))


def run(ctx,method,order,price='fresh',how='exact',style='domestic',forced=False,matched=None):
    t,s,z,b=ctx['t'],ctx['s'],ctx['z'],ctx['b']
    values,gate=allowed(t,s,method,order,price)
    j=int(values.argmax())
    if values[j]<=0:return absent(z),dict(status='skip')
    decision=gate[j]
    if matched is not None:ask=matched
    elif forced:ask=np.ones(len(z['ids']),bool)
    else:ask=feasible(z,ctx['memory'][j],decision,method)
    col=ctx['names'][slot(how,j)]
    status=b['status'][:,col]
    attempted=ask&(status!='stop')
    paid=attempted&np.isin(status,['search','empty'])
    pos=b['access'][:,col]
    receipt=paid&(pos>=0)
    actual=ctx['actual'][:,col]
    qualified=receipt&(actual==j)
    if how=='exact':assert np.array_equal(receipt,qualified)
    values_=ctx['rows']['domestic']if style=='domestic'else replacements(t,s)[style]
    delta=values_[pos]
    change=modify(z['p'].mean(0),delta,decision,method)
    p=condition(z['p'],change,qualified.astype(float))
    tile=lambda u:np.broadcast_to(u,z['pred'].shape).copy()
    item=dict(p=p,pred=posterior(z,p),asked=tile(attempted),request=tile(np.where(paid,col,-1)),
              observed=tile(receipt),step=np.any(p!=z['p'],axis=-1).astype(float))
    strict(z,item)
    details=dict(method=method,order=order,price=price,how=how,style=style,cost=int(paid.sum()),
        observed=int(receipt.sum()),eligible=int(qualified.sum()),acted=int((item['step']>0).any(0).sum()),
        index=j,source=topics(t,s)[j]['key'],strength=float(values[j]),parts=decision.tolist())
    return item,details


def suite(t,s):
    ctx=context(t,s);z=ctx['z']
    first=pick(result(PARENT,t,s),'automated')
    out={'routine':absent(z),'first':first};logs={}
    def one(name,method,*args,**opts):
        out[name],logs[name]=run(ctx,method,*args,**opts)
    for m in TESTS:
        for order in NORMAL:one(m+'_'+order,m,order)
        if m in METHODS:continue
        for k in ('language','vector'):one(m+'_prior_'+k,m,k,price='replicated')
    for m in DEFEND:
        for ordering in ('related','broad','direct','margin'):one(m+'_'+ordering,m,ordering)
        for how in ('subject','headline','experienced'):one(m+'_'+how,m,'language',how=how)
        for mode in ('missing','reference','lag1','matched','zero','width'):one(m+'_'+mode,m,'language',style=mode)
        for order in ('language','vector'):one(m+'_'+order+'_forced',m,order,forced=True)
        fixed=out[m+'_language']['request'][0]>=0
        for k in ('vector','blind','proximity'):one(m+'_same_'+k,m,k,matched=fixed)
    f=TARGET/s/(t+'.json')
    record=dict(source=sha(log(t,s)),program=sha(Path(__file__)),traces=logs)
    if f.is_file():assert read(f)==record
    else:publish(f,record)
    return out


def settings(s):
    return dict(variants=list(TESTS),model=sha(mark(PARENT,s)),program=sha(Path(__file__)),
             dependencies=[sha(Path(m.__file__))for m in (value_stress,value_robust,value_reroute,value_semantic)],
             rewards=[sha(log(t,s))for t in TASKS],controls=[sha(earlier(t,s))for t in TASKS],seed=SEED)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=DEPLOY)
    s=parser.parse_args().stage
    freeze(TRIAL,s,settings(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
