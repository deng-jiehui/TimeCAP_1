"""Value a follow-up question after seeing the first response, with a real no-request and undo option."""
from value_credit import (np,Path,sha,TASKS,SEED,SEEDS,OUT,freeze,review_calibration,STAGES,ArgumentParser,
        context,posterior,strict,absent,select,proposal,publication,apply,targets,accumulate,similarity,post,
        optimize,STEPS,DEFAULT,recipe,EPS,POST,priors,read,TRIAL as PARENT)
from value_trials import mark,result,pick
from value_exchange import mix
from value_widen import store
from value_data import publish,utc
import value_credit

TRIAL='second'
HOME=OUT/'trials'/TRIAL
POLICIES=('expert','robot','joint','naive','free')
VARIANTS=('both','confirmed','rollback','alone','previous','paired','blind','repeat','enforce')


def independent(doc,x,y,c,d,base,first,second):
    # This is a conservative observable test, not an assumption of statistical independence.
    valid=base&(x!=doc)&(y!=c)&(d!='')
    diff=np.max(abs(first-second),-1)>EPS
    return valid&diff


def after_first(z,q,r):
    p=mix(z['p'],q,r)
    return dict(z,p=p,pred=posterior(z,p))


def condition_on(h,j,rate):
    x={key:h[key].swapaxes(0,1) for key in ('p','off','slope','pred')}
    ok=h['valid'][:,j]
    return after_first(x,h['signal'][:,j],ok*rate)


def offered(h,j):
    return independent(h['doc'][:,j,None],h['doc'],h['passage'],h['passage'][:,j,None],
                  h['actual'],h['valid']&(h['actual']!=h['actual'][:,j,None]),
                  h['signal'][:,j,None],h['signal'])


def training_prices(ctx,lead,step,columns):
    h=ctx['h']
    key=(int(lead),float(step))
    old=ctx.setdefault('priced',{})
    if key in old:
        return tuple(v[:,columns]for v in old[key])
    all_cols=columns
    columns=slice(None)
    p=condition_on(h,lead,step)
    usable=offered(h,lead)[:,columns]
    q,b=h['signal'][:,columns],h['blank'][:,columns]
    marginal=targets(p,h['truth'],q,b,usable,ctx['rule'],'raw')
    blank=targets(p,h['truth'],b,b,usable,ctx['rule'],'raw')
    old[key]=(marginal,blank,usable)
    return tuple(v[:,all_cols]for v in old[key])


def shortlist(ctx,key):
    # The corpus, its contents and coverage are invisible here.
    pool=proposal(ctx['defs'],key)
    defs=ctx['defs']
    return [j for j in pool if defs[j]['status']in ('search','dynamic')]


def choices(ctx,key,j):
    defs=ctx['defs']
    def allowed(k):
        if k==j:return False
        d=defs[j]
        if d['family'] and d['family']==defs[k]['family']:return False
        if d['request'] and d['request']==defs[k]['request']:return False
        return True
    return np.asarray([k for k in shortlist(ctx,key) if allowed(k)],int)


def receive(ctx,j,current):
    use=publication(ctx,j,current)
    idx=np.arange(len(j))
    # Null-out unrequested replies to make even derived features local to the conversation.
    return dict(tag=np.where(use[-1],ctx['a']['actual'][idx,j],''),
              doc=np.where(use[2],ctx['a']['doc'][idx,j],''),
              passage=np.where(use[2],ctx['a']['passage'][idx,j],''),
              x=np.where(use[-1][:,None],ctx['current'][idx,j],0.),
              b=np.where(use[-1][:,None],ctx['v']['blind'][idx,j],0.),
              valid=use[-1],tried=use[0],sent=use[1],seen=use[2])


def second(ctx,key,lead,start,rate,reactive=True,force=None):
    """Estimate the value of another question by replaying the same first decision in mature histories."""
    h=ctx['h']

    follow=lead.copy()
    pay_=np.zeros(len(lead))
    gain=np.zeros_like(pay_)
    alive=start['sent']
    value=np.zeros_like(pay_)
    seen=np.zeros(len(lead),bool)
    first_signal=start['x']-ctx['z']['p'].mean(0)
    # Grouping is just vectorization. Equal first actions, even at different times, do not share observations.
    for j,r in sorted(set(zip(lead[alive],rate[alive]))):
        focus=np.flatnonzero((lead==j)&alive&(rate==r))
        columns=choices(ctx,key,j)
        if not len(columns):continue
        w=ctx['pre']['weights'][focus].copy()
        if reactive:
            similar=similarity(first_signal[focus],h['observed'][:,j],POST)
            same=start['tag'][focus,None]==h['actual'][None,:,j]
            w*=same*np.where(start['valid'][focus,None],similar,1.)
            reward,blank,ok=training_prices(ctx,j,r,columns)
        else:
            reward,blank,ok=(h[k][:,columns]for k in ('reward','null','valid'))
        price=optimize(accumulate(w,reward),accumulate(w,blank),ctx['discount'])[1]
        chosen=price.argmax(1)
        follow[focus]=columns[chosen]
        value[focus]=price.max(-1)
        enabled=value[focus]>0.
        if force is not None:enabled=force[focus]
        gain[focus]=enabled
        # The selected second result is visible only for requests that were sent.
        for c in np.unique(chosen[enabled]):
            pos=np.flatnonzero(enabled&(chosen==c))
            indices=focus[pos]
            which=columns[c]
            cur=ctx['current'][indices,which]
            available=ctx['ok'][indices,which]
            delta=cur-ctx['z']['p'][:,indices].mean(0)
            a=w[pos]*ok[None,:,c]*similarity(delta,h['observed'][:,which],POST)
            fee=optimize(accumulate(a,reward[:,c]),accumulate(a,blank[:,c]),ctx['discount'])[0]
            pay_[indices]=available*fee
            seen[indices]=available
    nxt=receive(ctx,follow,alive&(gain>0))
    assert np.array_equal(nxt['valid'],seen)
    novel=independent(start['doc'],nxt['doc'],nxt['passage'],start['passage'],
                      nxt['tag'],nxt['valid']&(nxt['tag']!=start['tag']),start['x'],nxt['x'])
    verify=novel&start['valid']&(((start['x']-start['b'])*(nxt['x']-nxt['b'])).sum(-1)>0)
    return follow,nxt,dict(price=value,rate=pay_*novel,novel=novel,verify=verify)


def compose(z,start,nxt,info,first,follow,rate,variant):
    x,y=start['x'],nxt['x']
    a=rate.copy()
    b=info['rate'].copy()
    if variant=='confirmed':
        a*=info['verify']
        b*=info['verify']
    elif variant=='rollback':
        agree=(~(start['valid']&info['novel']))|info['verify']
        a*=agree;b*=agree
    elif variant=='alone':a*=0.
    elif variant=='enforce':b=.25*info['novel']
    elif variant=='blind':y=nxt['b']
    elif variant=='repeat':y=x;b*=start['valid']
    elif variant in ('previous','paired'):
        old=priors(z)
        b*=(old>=0)&info['novel'][old]
        if variant=='previous':y=y[old]
    elif variant!='both':raise KeyError(variant)
    p=mix(mix(z['p'],x,a),y,b)
    step=1.-(1.-a)*(1.-b)
    actual=np.where(start['sent'],first,np.where(nxt['sent'],follow,-1))
    to=lambda x:np.broadcast_to(x,z['pred'].shape).copy()
    d=dict(p=p,pred=posterior(z,p),asked=to(start['tried']|nxt['tried']),observed=to(start['seen']|nxt['seen']),
           request=to(actual),step=to(step))
    strict(z,d)
    return d


def study(ctx,key,lead,ask,reactive=True,force=None):
    first=receive(ctx,lead,ask)
    rate=post(ctx,lead,first['valid'])*first['valid']
    j,nxt,info=second(ctx,key,lead,first,rate,reactive,force)
    forms=VARIANTS if reactive and force is None else ('both','confirmed','rollback')
    out={k:compose(ctx['z'],first,nxt,info,lead,j,rate,k)for k in forms}
    audit=dict(first=lead,second=j,used=rate,**info)
    for i,m in enumerate((first,nxt)):
        for k in ('valid','tried','sent','seen','tag','doc','passage'):audit[str(i)+k]=m[k]
    return out,audit


def run_one(t,stage):
    parent=result(PARENT,t,stage)
    ctx=context(t,stage)
    z=ctx['z']
    np.testing.assert_array_equal(z['ids'],parent['ids'])
    out=dict(routine=absent(z))
    logs={};roles=[]
    schedule={}
    def track(key,plans):
        rows,report=plans
        roles.append(key)
        out.update({key+'_'+m:x for m,x in rows.items()})
        for k,v in report.items():logs.setdefault(k,[]).append(v)
        return report
    for key in POLICIES:
        col,ask=select(ctx,key)
        prior=pick(parent,key)
        out[key+'_first']=prior
        s=track(key,study(ctx,key,col,ask))
        np.testing.assert_array_equal(prior['step'][0],s['used'])
        np.testing.assert_array_equal(prior['request'][0]>=0,s['0sent'])
        schedule[key]=s
        if key in ('expert','joint','robot'):
            track(key+'_planned',study(ctx,key,col,ask,False))
            track(key+'_always',study(ctx,key,col,ask,True,ask|True))
    # Controlled exposure conditioned on another policy's first reply. Diagnostic, not deployable.
    for key in ('expert','joint'):
        s=schedule[key]
        col,_=select(ctx,'robot')
        track(key+'_clock_robot',study(ctx,'robot',col,s['0sent'],True,s['1sent']))
    audit=HOME/stage/'detail'/(t+'.npz')
    checksum=store(audit,dict(names=roles,ids=z['ids'],**{k:np.stack(v)for k,v in logs.items()}))
    publish(audit.with_suffix('.json'),dict(sha=checksum,source=sha(Path(__file__))))
    print(t,[(k,int(v['1sent'].sum()),int(v['novel'].sum()),int(v['verify'].sum()))for k,v in schedule.items()])
    return out


def run(stage):
    cfg=dict(credit=sha(mark(PARENT,stage)),parent=sha(Path(value_credit.__file__)),inputs=recipe(stage),
             parameters=sha(Path(__file__)),budget=2,seed=SEED)
    freeze(TRIAL,stage,cfg,run_one,restrict=False)
    if stage=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=STAGES)
    run(p.parse_args().stage)
