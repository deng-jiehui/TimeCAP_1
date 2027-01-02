"""Prices of distinct verifiable facts conditional on the same regular forecast. History moves forward only."""
from value_boundarycards import (SEED,SEEDS,SETUP,TASKS,np,OUT,CACHE,Path,read,sha,publish,table,utc,
   monotonic,lru_cache,Counter,defaultdict,digest,ArgumentParser,DAY,data,HOUR,DELAY,NOTE,ROOT,BUFFERING,
   OBSERVER,REFERENCE,locations,manifest,packet,POINTS,VERTICAL)
from value_pairpulse import (SPEC,save_npz,EARLY,TRAIN,CLOSE,PHASES,FITSTAGES,informative,state,OBSERVED,
   indices,ENOUGH,MAXIMUM,TOL,EPSILON,REGULARIZATION,UNIT,PENALTY,PRIOR,PRIMARY,CLOUD,ROUTES,base,metadata,
   start,returns,metrics,timeblocks,balanced,fit,response,regression)
from value_data import training,stats,vote
from value_backcast import moved
from value_panel import posterior
from value_pairindex import cutoff
from scipy.special import ndtri
import value_boundarycards,value_pairpulse,value_data,value_articlecontrast

OUTPOST=ROOT/'read'
COMBINED='combined'
UNIQUE='individual'
TITLE='header'
INDEPENDENT='field'
NAMES=(COMBINED,UNIQUE,TITLE)
MAXLEN=2*max(map(len,OBSERVER.values()))
RAW=(0,1)
META=('overlap','full','points','dx','dy','radius','tenor')
CLOCKS=tuple(BUFFERING)


@lru_cache(8)
def availability(k,lag):
    by=defaultdict(list)
    for i,x in enumerate(packet(k)):
        if x['lag']==lag:by[x['cut']].append(i)
    return by


@lru_cache(28)
def eligible(t,s,lag):
    z=state(t,s);sel=indices(t)[s]if s in FITSTAGES else np.arange(len(z['times']))
    assert lag in CLOCKS and np.all(np.diff(sel)>0)
    scope=locations(t)
    slots=[[]for j in sel]
    if t in informative():
        for item in manifest()['receipts']:
            service=item['channel']
            current=availability(service,lag)
            for j,i in enumerate(sel):
                for addr in current.get(z['times'][i],()):
                    doc=packet(service)[addr]
                    if doc['region']and doc['region']not in scope:continue
                    if 'start'in doc and (doc['start']!=z['start'][i]or doc['end']!=z['end'][i]):continue
                    assert doc['at']<doc['cut']==z['times'][i]
                    assert doc['lag']==lag
                    slots[j].append((service,addr))
    return sel,slots


def observations(groups):
    series=[];source=[];when=[];quality=[];readings=[];ids=[]
    for active in groups:
        seen=set()
        for channel,i in active:
            d=packet(channel)[i]
            assert d['unit']not in seen
            seen.add(d['unit'])
            source.append(d['kind']);series.append(d['unit']);when.append(d['at'])
            ids.append(d['uid'])
            x=np.asarray(d['x'],float).ravel()
            assert len(x)==2*len(OBSERVER[d['kind']])
            readings.append(np.pad(x,(0,MAXLEN-len(x))))
            quality.append([(d['cut']-d['at'])/DAY]+[d['fields'].get(k,0.)for k in META])
    return dict(unit=np.asarray(series,dtype=str),style=np.asarray(source,dtype=str),when=np.asarray(when,np.int64),
        x=np.asarray(readings,float).reshape(-1,MAXLEN),key=np.asarray(ids,str),
        header=np.asarray(quality,float).reshape(-1,len(META)+1))


@lru_cache(35)
def inventory(t,s,lag):
    sel,parts=eligible(t,s,lag);z=state(t,s)
    a=observations(parts);q=np.asarray([len(u)for u in parts],int)
    p=z['p'][:,sel].mean(0)
    angle=2*np.pi*z['times'][sel]/(365.2425*DAY)
    c=np.column_stack([np.ones(len(sel)),p,p**2,np.cos(angle),np.sin(angle),(z['start'][sel]-z['times'][sel])/DAY])
    a.update(ix=sel,ids=z['ids'][sel],p=p,c=c,clocks=z['times'][sel],ends=z['end'][sel],
        ptr=np.r_[0,np.cumsum(q)],pos=np.repeat(np.arange(len(sel)),q))
    assert np.all(a['when']<a['clocks'][a['pos']])
    if s in FITSTAGES and t in informative():
        a['y']=training(t)[z['ix'][sel]]
    return a


def fitdata(t,s,lag):
    values=[]
    for r in (EARLY,)if s==EARLY else FITSTAGES:
        a=inventory(t,r,lag);j=a['pos']
        values.append(dict(**{k:a[k]for k in ('style','unit','x','header')},
             **{k:a[k][j]for k in ('p','y','ends','clocks','c')}))
    return {k:np.concatenate([a[k]for a in values])for k in values[0]}


def rank(origin,new):
    # A value constant throughout the history is not a learned correction.
    assert len(origin)>0
    def quantile(x):
        v=np.zeros_like(x,dtype=float)
        for j,y in enumerate(origin.T):
            if y.max()-y.min()<=TOL:continue
            ordered=np.sort(y)
            left=np.searchsorted(ordered,x[:,j])
            right=np.searchsorted(ordered,x[:,j],side='right')
            v[:,j]=ndtri((.5+.5*(left+right))/(1.+len(ordered)))
        return v
    return quantile(origin),quantile(new)


def separate(c,x,p,y,clock,q,v):
    # Same scalar Newton step for a literal single field as for the multivariate reader.
    w,n=balanced(clock);k=p.shape[-1]
    if n<ENOUGH:return np.zeros((len(q),x.shape[1],k))
    coef=regression(c,x,w)
    u=x-c@coef;raw=v-q@coef
    scale=np.sqrt(w@(u*u)/n)
    denom=np.where(scale>TOL,scale,1.)
    u=u/denom;raw=raw/denom
    u[:,scale<=TOL]=0.;raw[:,scale<=TOL]=0.
    error=np.eye(k)[y]-p;error-=c@regression(c,error,w)
    curvature=(1.-np.square(p).sum(1))/(k-1)
    factor=(u.T*w)@error/(((u*u).T@(w*curvature))+PENALTY)[:,None]
    factor-=factor.mean(1,keepdims=True)
    d=raw[:,:,None]*factor[None]
    return d/np.maximum(1.,np.max(abs(d),axis=-1,keepdims=True)/MAXIMUM)


def compute(t,s,lag):
    a=inventory(t,s,lag)
    dates=a['clocks'];pos=a['pos'];m=len(pos);k=a['p'].shape[-1]
    out={j:np.zeros((m,k))for j in NAMES}
    out.update({INDEPENDENT:np.zeros((m,MAXLEN,k))})
    out.update({j:a[j]for j in ('ix','ids','key','clocks','ends','ptr','pos','when','style','unit')})
    out.update(settled=np.full(len(dates),-1,int),paid=np.zeros(len(dates),bool))
    if m==0:return out
    h=fitdata(t,s,lag)
    for block in timeblocks(a,s):
        cut=dates[block].min();past=h['ends']<cut
        if past.any():out['settled'][block]=max(h['ends'][past])
        current=np.isin(pos,block)
        out['paid'][block]=True
        for unit,names in (('style',(COMBINED,TITLE,INDEPENDENT)),('unit',(UNIQUE,))):
            for family in np.unique(a[unit][current]):
                train=past&(h[unit]==family)
                if not train.any():continue
                now=current&(a[unit]==family)
                p,y,w=(h[j][train]for j in ('p','y','clocks'))
                c=h['c'][train];q=a['c'][pos[now]]
                header,control=rank(h['header'][train],a['header'][now])
                x,apply=rank(h['x'][train],a['x'][now])
                u=np.column_stack([c,header]);v=np.column_stack([q,control])
                for key in names:
                    if key==TITLE:d=response(fit(c,header,p,y,w),q,control,k)
                    elif key==INDEPENDENT:d=separate(u,x,p,y,w,v,apply)
                    else:d=response(fit(u,x,p,y,w),v,apply,k)
                    out[key][now]=d
    assert (out['settled']<dates).all()
    for key in (*NAMES,INDEPENDENT):
        assert np.isfinite(out[key]).all()and np.max(np.abs(out[key]))<=MAXIMUM+EPSILON
    return out


def assess(t,s,lag,d):
    if not len(d['pos'])or s not in FITSTAGES:return []
    from value_presspolicy import score,correct
    z=state(t,s);w=inventory(t,s,lag)
    used=d['paid'];rows=[];ix=d['ix'][used];y=w['y'][used];p=z['p'][:,ix]
    original=stats(y,z['pred'][:,ix],p).mean(0)
    def describe(name,arm,step):
        v=correct(p,step,np.ones(len(ix)))
        pred=(z['off'][:,ix]+z['slope'][:,ix]*v).argmax(-1)
        g,n=score(dict(ix=ix,y=y,z=z),pred,v)
        m=stats(y,pred,v).mean(0)
        rows.append(dict(task=t,phase=s,delay=lag,unit=name,arm=arm,dates=len(y),
            amount=int(np.any(step,axis=1).sum()),net=float(n.sum()),gain=float(g.sum()),
            f1=float(m[0]),df1=float(m[0]-original[0]),auc=float(m[4]),dauc=float(m[4]-original[4])))
    pos=d['pos']
    for name in sorted(set(d['unit'])):
        a=np.flatnonzero(d['unit']==name);j=pos[a]
        assert len(j)==len(set(j))
        for key in NAMES:
            delta=np.zeros((len(used),p.shape[-1]));delta[j]=d[key][a]
            describe(name,key,delta[used])
    for style in np.unique(d['style']):
        active=d['style']==style
        count=np.bincount(pos[active],minlength=len(used))
        for key in NAMES:
            delta=np.zeros((len(used),p.shape[-1]))
            np.add.at(delta,pos[active],d[key][active])
            describe('all '+style,key,(delta/np.maximum(1,count)[:,None])[used])
    return rows


def note(s,lag):return OUTPOST/str(lag)/s/'complete.json'


def config(s,lag):
    return dict(seed=SEED,seeds=list(SEEDS),phase=s,delay=lag,archive=sha(NOTE),units=UNIT,
         regularization=REGULARIZATION,penalty=PENALTY,minimum=ENOUGH,bound=MAXIMUM,source=sha(Path(__file__)),
         libraries=[sha(Path(m.__file__))for m in (value_boundarycards,value_pairpulse,value_data,value_articlecontrast)])


@lru_cache(28)
def result(t,s,lag=0):
    f=note(s,lag);p=f.parent/(t+'.json');dest=p.with_suffix('.npz');header=read(f);meta=read(p)
    assert meta['config']==header['config']==config(s,lag)
    assert header['tasks'][t]==sha(p)and meta['file']==sha(dest)
    with np.load(dest,allow_pickle=False)as u:return dict(u)


def run(s,lag):
    tic=monotonic();f=note(s,lag);cfg=config(s,lag)
    if f.exists():
        for t in TASKS:result(t,s,lag)
        return
    files={};records=[]
    for t in TASKS:
        p=f.parent/(t+'.json');q=p.with_suffix('.npz')
        if not p.exists():
            d=compute(t,s,lag);r=assess(t,s,lag,d)
            if q.exists():
                with np.load(q,allow_pickle=False)as o:
                    for k,v in d.items():np.testing.assert_array_equal(v,o[k])
            else:save_npz(q,**d)
            publish(p,dict(file=sha(q),config=cfg,summary=r))
        a=read(p)
        assert a['config']==cfg and a['file']==sha(q)
        records+=a['summary'];files[t]=sha(p)
        print(utc(),s,lag,t,len(a['summary']),round(monotonic()-tic,1),flush=True)
    publish(f,dict(config=cfg,tasks=files,diagnosis=table(f.with_suffix('.csv'),records)if records else None,
        seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phase',choices=OBSERVED)
    p.add_argument('delay',type=int,choices=CLOCKS)
    a=p.parse_args();run(a.phase,a.delay)
