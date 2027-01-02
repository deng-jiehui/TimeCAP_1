"""A second decision after the requested number arrives: apply the bounded forecast or keep the prior."""
from value_actioncredit import (DESK,MARKET,STAGES,SEED,SEEDS,TASKS,sha,Path,read,publish,digest,
        TRAIN,CLOSE,utc,np,ArgumentParser,Counter,monotonic,lru_cache,prior,check,catalog,cases,
        SPLIT,GAIN,FIX,PERMUTE,readback,targets,group,table,schedules)
from value_actionmarket import elapsed,ingredient,amounts,names
from value_replyprobe import responses,SPEC,moved,TOL,LOG
from value_marginanalysis import load,marker
from value_replybank import mark
import value_actionmarket,value_replyprobe,value_marginanalysis,value_actioncredit

ROOM=DESK/'adoption'
CREDIT=ROOM/'observations.json'
MAIN='answer'
SHORT='proposal'
MODES=(MAIN,SHORT)
FIELDS=('historical_net','historical_gain','top','margin','magnitude','fraction','tilt','turn','age')
TAX=1.


def inputs():
    return dict(version=sha(Path(__file__)),offers=sha(MARKET),plans=sha(SPLIT),replay=sha(LOG),
        numbers=[sha(mark(k,0))for k in STAGES],signals=[sha(marker(t,0))for t in TASKS],
        seeds=list(SEEDS),seed=SEED,modes=list(MODES),epsilon=float(TOL),columns=list(FIELDS),
        sources=[sha(Path(m.__file__))for m in
            (value_actionmarket,value_replyprobe,value_marginanalysis,value_actioncredit)])


def action(z,i,x):
    p=z['p'][:,i]
    assert np.max(np.abs(x))>TOL
    q=moved(p,x[None])
    pred=(z['off'][:,i]+z['slope'][:,i]*q).argmax(-1)
    return p,q,pred,z['pred'][:,i]


def reward(p,q,after,before,y):
    assert 0<=y<p.shape[1]and p.shape==q.shape
    h=np.eye(p.shape[1])[y]
    delta=(.5*((p-h)**2-(q-h)**2).sum(1)).mean()
    return float(delta),float(((after==y)*1.-(before==y)).mean())


def record(r,s,z,m,x,h,w,who,pos):
    i=r['i'];j=r['j']
    assert r['id']==z['ids'][i]==m['ids'][i]and r['time']==z['times'][i]==m['times'][i]
    assert r['through']<r['time']
    if not h[i,j]or np.max(abs(x[i,j]))<=TOL:return None
    b=who[j]['source']
    assert m['offset'][b]+who[j]['unit']==j
    origin=int(m['source'][i,b]);when=int(m['available'][i,b]);value=float(m['x'][i,j])
    assert origin>=0 and 0<when<r['time']and np.isfinite(value)
    p,q,pred,old=action(z,i,x[i,j])
    known=p.mean(0);winner=int(known.argmax())
    impact=x[i,j,winner]
    fraction=w[j,1]if impact>0 else w[j,0]if impact<0 else 0.
    runner=np.sort(known)[-2]
    g=dict(historical_net=r['net'],historical_gain=r['brier'],top=float(known[winner]),
           margin=float(known[winner]-runner),magnitude=float(abs(p-q).max()),fraction=float(fraction),
           tilt=float(q.mean(0)[winner]-known[winner]),turn=float(np.mean(pred!=old)),age=(r['time']-when)/3600.)
    assert tuple(g)==FIELDS
    return dict(t=r['t'],i=i,j=j,id=r['id'],time=r['time'],s=s,pos=pos,source=origin,at=when,
                measurement=value,baseline=known.tolist(),alternate=q.mean(0).tolist(),
                votes=np.bincount(old,minlength=len(known)).tolist(),
                new_votes=np.bincount(pred,minlength=len(known)).tolist(),**g)


def batch(t,s):
    m=responses(t,s)
    w=amounts(ingredient(t,0));fields=names(t)
    if s==TRAIN:
        z,d=elapsed(t)
        u=d['shift'];h=d['hit']
    else:
        assert s==CLOSE
        z=prior(t,s);d=load(t,0)
        u=d['x'];h=d['seen']
    np.testing.assert_array_equal(m['ids'],z['ids'])
    jobs=[];returns=[]
    for pos,r in enumerate(catalog(s)):
        if r['t']!=t:continue
        a=record(r,s,z,m,u,h,w,fields,pos)
        if a is None:continue
        jobs.append(a)
        if s==TRAIN:
            i=a['i'];j=a['j']
            assert d['through'][i]<z['times'][i]<z['end'][i]
            gain,net=reward(*action(z,i,u[i,j]),z['y'][i])
            np.testing.assert_allclose([gain,net],[d['brier'][i,j],d['net'][i,j]],rtol=1.e-7,atol=1.e-10)
            returns.append(dict(deadline=int(z['end'][i]),gain=gain,net=net))
    return jobs,returns


def ridge(train,y,w,test):
    # Fit only an intercept and the nine post-receipt variables, weighting each date equally.
    mu=np.average(train,weights=w,axis=0)
    sd=np.sqrt(np.average((train-mu)**2,weights=w,axis=0))
    def scaled(v):return (v-mu)/np.where(sd>1.e-10,sd,1.)
    X=scaled(train);m=np.average(y,weights=w)
    beta=np.linalg.solve(X.T@(w[:,None]*X)+TAX*np.eye(X.shape[1]),X.T@(w*(y-m)))
    return m+scaled(test)@beta


def data(rows):return np.array([[v[k]for k in FIELDS]for v in rows],float)


def prediction(samples,realized,plans):
    train=data(samples[TRAIN]);test=data(samples[CLOSE])
    v=np.full(len(test),np.nan)
    for d in plans:
        iy=d['forecast'];it=d['actions']
        w=np.concatenate([np.full(len(g),1./len(g))for g in d['episodes']])
        y,unit=targets(d,realized,GAIN,SEEDS[0])
        v[iy]=ridge(train[it],y[it],w,test[iy])
    assert np.isfinite(v).all()
    return v.tolist()


def run():
    if CREDIT.exists():current();return
    tic=monotonic();readback();check()
    jobs={};values=[];spec=inputs()
    for s in STAGES:
        rows=[]
        for t in TASKS:
            if not any(r['t']==t for r in catalog(s)):continue
            u,k=batch(t,s)
            rows.extend(u);values.extend(k)
            print(utc(),s,t,len(u),len(k),sum(v['turn']>0 for v in u),flush=True)
        n=Counter((r['t'],r['id'])for r in rows)
        jobs[s]=[r|dict(count=n[(r['t'],r['id'])])for r in rows]
        assert [r['pos']for r in rows]==sorted({r['pos']for r in rows})
    assert len(values)==len(jobs[TRAIN])
    d=schedules(jobs[TRAIN],jobs[CLOSE],values,{t:int(min(prior(t,CLOSE)['times']))for t in TASKS})
    for u,v in zip(d,readback()['plans'],strict=True):
        assert u['cut']==v['cut']and set(u['tasks'])==set(v['tasks'])
        assert set(jobs[TRAIN][j]['pos']for j in u['actions'])<=set(v['actions'])
        print(utc(),u['cut'],len(u['episodes']),len(u['actions']),len(u['forecast']),flush=True)
    v=prediction(jobs,values,d)
    release=dict(entries=jobs,plans=d,control=v,returns=values)
    publish(CREDIT,dict(spec=spec,data=release,hash=digest(release),seconds=monotonic()-tic,utc=utc()))


@lru_cache(1)
def current():
    d=read(CREDIT)
    assert d['spec']==inputs()and d['hash']==digest(d['data'])
    return d['data']


def prompt(state,r,mode,context):
    assert mode in MODES and r['id']==state['id']and r['j']==state['j']and state['at']<r['time']
    if mode==MAIN:
        text=['Requested field: '+r['request']+'.','Publication: '+r['content'],
              'Returned value %+.6g, public %.2f hours before cutoff.'%(state['measurement'],state['age'])]
    else:text=['Details of the returned field withheld.']
    classes=SPEC[r['t']]['classes']
    def distribution(k):
        return ', '.join(c+' %.2f%%'%(100*p)for c,p in zip(classes,state[k],strict=True))
    def votes(k):
        return ', '.join(c+' %d'%n for c,n in zip(classes,state[k],strict=True)if n)
    text+=['Previously usable fraction for this type of update %.4f. It can be inaccurate.'%state['fraction'],
           'Compare the bounded update to keeping the original. Choose the lower expected probability error. '
           'Do not trust an additional observation solely because it was requested.']
    keep='Keep '+distribution('baseline')+'. Decisions '+votes('votes')+'.'
    use='Apply '+distribution('alternate')+'. Decisions '+votes('new_votes')+'.'
    for a,b in ((use,keep),(keep,use)):
        yield '\n'.join([*context,*text,'A. '+a,'B. '+b,'Which is better? Give only the letter A or B.'])


def messages(s,mode):
    selected=catalog(s)
    for d in current()['entries'][s]:
        r=selected[d['pos']];c=cases(s)[d['t']][str(d['i'])]
        assert r['time']==c['cut']and r['id']==c['id']
        yield tuple(prompt(d,r,mode,c['intro'][:7]))


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
