"""On matched discussion receipts only, replace the keywords by timestamp neighbours.
Diagnostic controlled swaps, not a policy: age and stance availability are known only on receipt.
"""
from value_changedreceipts import (TASKS,OUT,SEED,SEEDS,DAY,digest,read,publish,table,sha,Path,np,
       Counter,monotonic,utc,ArgumentParser,load_,mark,CROWD,DESK,open_terms,result,pick,PAIR,
       FOLDER,CLOSE,EXCHANGE,JOINT,EQUAL,MECHANICAL,SOURCE,message)
from value_trials import freeze,review_calibration,strict
from value_switchreader import context,take,post_value,infer,delivery,EPSILON
from value_streamtext import scope
from value_topicviews import panel
from value_family import evaluate
from value_topicunion import PRIMARY,PRIOR
from value_data import stats,training,save_npz
from functools import lru_cache
import value_switchreader,value_changedreceipts,value_streamtext,value_actionloss

STUDY='matchingclock'
DIR=FOLDER/'time'
COST=DIR/'calibration.json'
NEAR='nearest'
TAG='availability'
TIME='exchange'
KNOWN='conditional'
MODE=(NEAR,TAG,TIME,KNOWN)
READERS={'agent':(EQUAL,'one_aa','one_ma'),'auto':(MECHANICAL,'one_am','one_mm')}
LIMIT=32
DRAWS=255


def spec():
    return dict(script=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),arms=list(MODE),
        exact='nearest non-returned item without replacement per order; stance flag only for availability',
        stochastic='random unique item among 32 nearest available, within the same lookback',window=DAY,
        draws=DRAWS,neighbours=LIMIT,orders=sha(FOLDER/'complete.json'),
        source=[sha(mark(m,CLOSE))for m in (JOINT,SOURCE,EXCHANGE)],
        code=[sha(Path(m.__file__))for m in
            (value_switchreader,value_changedreceipts,value_streamtext,value_actionloss)])


def sample(at,stance,bounds,idx,tag,rng,n):
    start,stop=bounds
    assert len(idx)>0 and np.all((idx>=start)&(idx<stop))
    assert len(set(idx))==len(idx)and n>=1
    choices=np.arange(start,stop)
    choices=choices[~np.isin(choices,idx)]
    used=np.zeros((n,len(idx)),int)
    for j,i in enumerate(idx):
        valid=choices if not tag else choices[(stance[choices]!=0)==(stance[i]!=0)]
        if not len(valid):return None
        # Prefer more recent on ties. Only read times and, optionally, whether a label exists.
        dist=np.abs(at[valid]-at[i])
        ranked=valid[np.lexsort((-valid,dist))[:LIMIT+len(idx)]]
        row=np.broadcast_to(ranked,(n,len(ranked)))
        taken=np.any(row[:,:,None]==used[:,None,:j],axis=2)
        count=(~taken).sum(1)
        if count.min()<1:return None
        rank=np.zeros(n,int)if rng is None else rng.integers(0,np.minimum(LIMIT,count))
        used[:,j]=ranked[((~taken).cumsum(1)>rank[:,None]).argmax(1)]
    assert not np.any(np.isin(used,idx))and np.all(np.diff(np.sort(used,1),axis=1)>0)
    if tag:assert np.all((stance[used]!=0)==(stance[idx]!=0))
    return used


def tilt(v):
    return v.sum(axis=-1)/((v!=0).sum(axis=-1)+3.)


def orders(db,info,t,rng):
    catalog=load_(CLOSE);entries=catalog['record']
    tags=[catalog['orders'][t][k]for k in PAIR]
    active=[];reports=[];measured=[];v=info['vote'];at=info['at']
    for i,(a,b)in enumerate(zip(*tags,strict=True)):
        assert bool(a)==bool(b)
        if not a or entries[a]['service']!=CROWD:continue
        left=entries[a];right=entries[b]
        if left['receipt']==right['receipt']:continue
        assert left['length']==right['length'] and left['cutoff']==right['cutoff']
        target=left['cutoff'];bounds=scope(info,target,DAY)
        x=message(db,info,left);y=message(db,info,right)
        readout=[tilt(v[x]),tilt(v[y])]
        for k in MODE:
            tag=k in (TAG,KNOWN);exact=k in (NEAR,TAG);n=1 if exact else DRAWS
            hit=sample(at,v,bounds,x,tag,None if exact else rng,n)
            fail=hit is None
            if fail:hit=np.tile(x,(n,1))
            difference=np.abs(at[hit]-at[x])
            assert np.all((at[hit]>=target-DAY)&(at[hit]<target))
            reports.append(dict(task=t,row=i,kind=k,n=len(x),views=n,unchanged_due_to_shortage=int(fail),
                    mean_error_sec=float(difference.mean()),max_error_sec=int(difference.max()),
                    mean_difference_in_tagged_count=float((v[hit]!=0).sum(axis=1).mean()-(v[x]!=0).sum()),
                    ids=digest(hit.tolist())))
            readout.extend(tilt(v[hit]))
        active.append(i);measured.append(readout)
    return dict(active=np.array(active,int),measured=np.array(measured,float)),reports


def lock():
    settings=spec()
    if not COST.exists():
        tic=monotonic();logs=[];files={}
        with open_terms()as(db,info):
            for j,t in enumerate(TASKS):
                f=DIR/(t+'.npz');m=f.with_suffix('.json')
                if not m.exists():
                    values,r=orders(db,info,t,np.random.default_rng([SEED,j]))
                    save_npz(f,**values)
                    publish(m,dict(config=settings,log=r,file=sha(f)))
                u=read(m);assert u['config']==settings and u['file']==sha(f)
                logs+=u['log'];files[t]=sha(m)
        publish(COST,dict(settings=settings,files=files,log=table(COST.with_suffix('.csv'),logs),
                          utc=utc(),seconds=monotonic()-tic))
    u=read(COST);assert u['settings']==settings and sha(COST.with_suffix('.csv'))==u['log']
    return u


def read_once(t):
    f=DIR/(t+'.npz');m=f.with_suffix('.json')
    assert sha(m)==read(COST)['files'][t]and sha(f)==read(m)['file']
    with np.load(f,allow_pickle=False)as contents:return dict(contents)


def prediction(u,idx,piece,obs):
    z=u['z'];h=u['prior'];j=idx[obs];size=piece.shape[1]
    measurements=np.full((len(obs),size,len(u['keys'])),np.nan)
    measurements[np.arange(len(obs)),:,j]=piece
    assert (j>=0).all()
    # The archived reader only uses the scalar at the requested position.
    x,ok=infer(h['pre'],h['truth'],h['readings'],np.repeat(z['p'][:,obs].mean(0),size,axis=0),
               measurements.reshape(len(obs)*size,-1))
    req=np.repeat(j,size);v=take(x,req)
    use=post_value(dict(memo=h,keys=u['keys']),dict(w=np.repeat(u['weight'][obs],size,axis=0)),req,v)>EPSILON
    step=np.where((take(ok,req)&use)[:,None],v,0.).reshape(len(obs),size,-1)
    # Call existing delivery one branch at a time for exact zero-step handling.
    out=[]
    for m in range(size):
        shift=np.zeros_like(z['p'][0]);shift[obs]=step[:,m]
        out.append(delivery(z,idx,idx>=0,idx>=0,shift))
    return out


def labels(mode):
    return [mode+'_'+q for q in ('selected','latest','nearest','availability')]


def comparisons():
    return [','.join(labels(h))for h in READERS]


def compose(t,s):
    assert s==CLOSE
    q=result(JOINT,t,s);r=result(EXCHANGE,t,s)
    np.testing.assert_array_equal(q['ids'],r['ids'])
    records=read_once(t);ix=records['active'];reader=context(t,s)if len(ix)else None
    out={k:pick(q,k)for k in (PRIMARY,PRIOR)}
    simulation={'ix':ix}
    for mode,(a,b,c)in READERS.items():
        base=pick(q,a);f=pick(r,b);g=pick(r,c)
        for key in ('p','pred'):
            source=f if mode=='agent'else g
            np.testing.assert_allclose(base[key][:,ix],source[key][:,ix],rtol=0.,atol=1.e-12)
        if not len(ix):
            for label in labels(mode):out[label]=base
            continue
        assert np.all(f['observed'][:,ix])and np.all(g['observed'][:,ix])
        idx=f['request'][0];values=records['measured']
        assert values.shape==(len(ix),4+2*DRAWS)
        simulations=[]
        for block in range(0,values.shape[1],16):
            group=prediction(reader,idx,values[:,block:block+16],ix)
            for row in group:simulations.append({k:row[k][:,ix]for k in ('p','pred')})
        for key in ('p','pred'):
            z=np.stack([m[key]for m in simulations])
            np.testing.assert_allclose(z[0],f[key][:,ix],rtol=0.,atol=1.e-12)
            np.testing.assert_allclose(z[1],g[key][:,ix],rtol=0.,atol=1.e-12)
            simulation[mode+'_'+key]=z[4:]
        for j,label in enumerate(labels(mode)):
            entry={k:v.copy()for k,v in base.items()}
            for k in ('p','pred'):entry[k][:,ix]=simulations[j][k]
            # These request indicators describe positions in the last step only.
            out[label]=entry
    f=DIR/(t+'_random.npz')
    if not f.exists():save_npz(f,**simulation)
    with np.load(f,allow_pickle=False)as d:
        for k,v in simulation.items():np.testing.assert_array_equal(v,d[k])
    return out

def simulate():
    tic=monotonic();f=DIR/'random.json'
    cfg=dict(predictions=sha(mark(STUDY,CLOSE)),script=sha(Path(__file__)),
      swaps={t:sha(DIR/(t+'_random.npz'))for t in TASKS})
    if f.exists():
        m=read(f);assert m['spec']==cfg and m['audit']==sha(f.with_suffix('.csv'));return
    rows=[]
    for mode in READERS:
        samples=[]
        for t in TASKS:
            q=result(STUDY,t,CLOSE);y=training(t)[q['ix']]
            base=pick(q,mode+'_selected')
            with np.load(DIR/(t+'_random.npz'),allow_pickle=False)as d:
                j=d['ix']
                if not len(j):
                    x=stats(y,base['pred'],base['p'])[:,0].mean()
                    scores=np.full(1+2*DRAWS,x)
                else:
                    pred=np.stack([base['pred']]*(1+2*DRAWS))
                    p=np.stack([base['p']]*(1+2*DRAWS))
                    pred[1:][:,:,j]=d[mode+'_pred']
                    p[1:][:,:,j]=d[mode+'_p']
                    n=len(y);k=p.shape[-1]
                    scores=stats(y,pred.reshape(-1,n),p.reshape(-1,n,k))[:,0].reshape(-1,len(SEEDS)).mean(1)
            samples.append(scores)
        for t,x in zip((*TASKS,'equal7'),[*samples,np.mean(samples,0)],strict=True):
            for k,part in zip((TIME,KNOWN),np.split(x[1:],2),strict=True):
                low,mid,high=np.quantile(part,[.025,.5,.975])
                rows.append(dict(task=t,reader=mode,variant=k,actual=x[0],mean=float(np.mean(part)),
                       lower=low,median=mid,upper=high,as_good=int((part>=x[0]-1.e-12).sum()),draws=len(part)))
                if t=='equal7':print(rows[-1])
    publish(f,dict(spec=cfg,audit=table(f.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))


def run(stage):
    lock()
    if stage=='orders':return
    if stage=='compare':evaluate(STUDY,'matched',comparisons());simulate();return
    source=spec()|dict(measurements=sha(COST),comparisons=comparisons())
    freeze(STUDY,CLOSE,source,compose,False)
    review_calibration(STUDY)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('mode',choices=('orders',CLOSE,'compare'))
    run(p.parse_args().mode)
