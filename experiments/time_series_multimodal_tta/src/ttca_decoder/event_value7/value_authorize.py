"""One receipt with identical rights to reject a plan, stop before search and retain after reading."""
from value_issueplan import (ROOT,OUT,SEED,SEEDS,Path,TASKS,SPEC,utc,read,sha,digest,publish,table,Counter,np,
    ArgumentParser,lru_cache,monotonic,defaultdict,STYLE,labels,data,marker,limit,previous,training,posterior,
    stats,brier,vote,moved,current,context,lookup,PHASES,TRANSFER,FACTORS,reach,record,role,freeze,absent,
    strict,review_calibration,orders,note,evidence,earlier,payoff,valuation,DEPLOY,DEFAULT)
from value_warrant import (catalogue,application,item,AGENT,AUTO,evaluate,reports,CHECK)
from value_anticipate import estimate,history
import value_anticipate,value_issueplan,value_warrant

TRIAL='warrant'
BILL=ROOT/'bills'
NAMES=('feedback_check','catalogue_check','bare_check','random_check','feedback_contrary','target','history')


def preflight(t,s,name,shared=False):
    z,r=context(t,s)
    leading,alt=current(z)
    pos=[]
    info=catalogue()
    if name in AUTO:
        sources=orders(t,s)[name][0]
    else:
        key,goal=name.split('_')
        sources=[item(t,str(c)+'/'+goal,key)['index']for c in leading]
    for c,j in zip(leading,sources,strict=True):
        if j<0:pos.append(None);continue
        if name in AUTO or shared:
            plan=info[t,str(c)+'/check','source'+str(j)]
        else:plan=info[t,str(c)+'/'+goal,key]
        assert plan['index']==j
        pos.append(plan)
    return np.array(sources),pos


@lru_cache(42)
def numeric(t,s):return history(t,s)


@lru_cache(768)
def measurement(t,s,j,how,window):
    h,z=numeric(t,s)
    row=reports(t,window)[labels(t)[j]]
    status,x=evaluate(row,how)
    assert x is not None
    return estimate(h,z,x[:,None])


def extraction(t,s,window,j,plan,form):
    z,r=context(t,s)
    key=plan['method']
    if form in FACTORS:return lookup(r,j,window,[form],'surprise')
    assert form=='literal'
    # Existing programs remain frozen, only newly parsed programs or new questions need estimates.
    if plan['reader']=='ordinary'and not plan['changed']and key in STYLE:
        return lookup(r,j,window,['literal',plan['focus'],key])
    delta,visible=measurement(t,s,int(j),plan['program'],window)
    return delta[0],visible


def catalog(t,s,name,form=DEFAULT,window='from_now',shared=False,strict_stop=True):
    z,r=context(t,s)
    source,info=preflight(t,s,name,shared)
    proposal=source>=0
    approve=np.array([d is not None and d['usable']for d in info])
    available=np.zeros_like(proposal)
    delta=np.zeros_like(z['p'][0])
    reasons=np.array([d['reader'] if d else 'no_question'for d in info])
    for j in np.unique(source[proposal]):
        mask=source==j;ok=r['observed'][j,PHASES.index(window)]
        available|=mask&ok
        if form=='literal':
            kinds=sorted({d['program']for d in info if d and d['index']==j and d['usable']})
            for how in kinds:
                ix=np.array([a and d['usable']and d['program']==how for a,d in zip(mask,info,strict=True)])
                line=info[np.flatnonzero(ix)[0]]
                change,ready=extraction(t,s,window,j,line,form)
                delta[ix&ready]=change[ix&ready]
        else:
            v,ready=lookup(r,j,window,[form])
            delta[mask&ready]=v[mask&ready]
    assert not np.any(delta[~available])
    if not strict_stop:approve=proposal
    delta[~approve]=0.
    return dict(index=source,asked=proposal,approved=approve,available=available,effect=delta,why=reasons)


def invoice(z,row,ask,readable=None):
    observable=row['available']&ask
    assert np.all(~ask|row['asked'])
    permitted=observable&row['approved']
    if readable is not None:permitted&=readable
    delta=np.where(permitted[:,None],row['effect'],0.)
    p=moved(z['p'],delta)
    def rep(x):return np.broadcast_to(x,z['pred'].shape).copy()
    d=dict(asked=rep(row['asked']),request=rep(np.where(ask,row['index'],-1)),observed=rep(observable),
         p=p,pred=posterior(z,p),step=np.max(abs(p-z['p']),axis=-1))
    strict(z,d)
    return d


def act(t,s,row,rule='open',window='from_now',matched=None):
    z,r=context(t,s)
    can=reach(z)
    index=row['index']
    ask=can&row['approved']
    read=None
    if rule in ('joint','proper','keep'):
        v=valuation(t,s,window,DEFAULT,'surprise','joint' if rule=='joint'else 'proper')
        if rule=='keep':
            ask&=v[index,1:].sum(1)>0.
            sign=role(z,row['effect'])
            read=(sign!=0)&(v[index,1+(sign>0).astype(int)]>0.)
        else:ask&=v[index,0]>0.
    elif rule=='discard':ask=can&row['asked']
    elif rule=='masked':read=np.zeros_like(can)
    else:assert rule=='open'
    if matched is not None:ask=matched&row['asked']
    return invoice(z,row,ask,read)


def count(t,name,z,d,a):
    reason=d['why']
    request=a['request'][0]>=0
    paid=a['observed'][0]
    return dict(task=t,arm=name,n=len(paid),no_words=int((reason=='no_question').sum()),
            stopped=int((reason=='stop').sum()),format_error=int((reason=='format').sum()),
            approved=int(d['approved'].sum()),requests=int(request.sum()),
            no_result=int((request&~paid).sum()),retrieved=int(paid.sum()),
            kept=int((paid&~(a['step']>0).any(0)).sum()))


def suite(t,s):
    z,_=context(t,s)
    out={'routine':absent(z)}
    receipts=[]
    for k in NAMES:
        primary=catalog(t,s,k)
        for version in ('open','joint','proper','keep','discard'):
            tag=k if version=='open'else k+'_'+version
            a=out[tag]=act(t,s,primary,version)
            receipts.append(count(t,tag,z,primary,a))
        if k not in AUTO:out[k+'_shared']=act(t,s,catalog(t,s,k,shared=True))
        for form in (DEFAULT,'literal'):
            for window in PHASES:
                if (form,window)==(DEFAULT,PHASES[0]):continue
                out[k+'_'+form+'_'+window]=act(t,s,catalog(t,s,k,form,window),window=window)
        if k=='feedback_check':
            fixed=out[k]['request'][0]>=0
            out['masked']=act(t,s,primary,'masked')
            out['ignore']=act(t,s,catalog(t,s,k,strict_stop=False))
        if k in AUTO:out[k+'_matched']=act(t,s,primary,matched=fixed)
    f=BILL/s/(t+'.csv')
    if not f.is_file():table(f,receipts)
    return out


def settings(s):
    return dict(control=sha(note(s)),archive=sha(marker(s)),preflight=sha(CHECK),budget=1,
          seed=SEED,seeds=list(SEEDS),methods=list(NAMES),source=sha(Path(__file__)),
          programs=[sha(Path(m.__file__))for m in (value_warrant,value_issueplan,value_anticipate)])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=DEPLOY)
    s=p.parse_args().stage
    freeze(TRIAL,s,settings(s),suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)
