"""Counterfactual snapshots. Hold both the prior state and the reader parameters fixed when replacing a release."""
from value_changes import (TASKS,SEEDS,SEED,SETUP,OUT,Path,REG,MIN,EPS,sha,digest,np,save_npz,
            monotonic,utc,publish,read,history,complete,fit,center,domain,timeline,defaultdict,
            inputs,reports,records,posterior,batch,phases,condition,revision,prior,ArgumentParser,lru_cache)
from value_updates import note,EDITION
from value_data import training,table,data
from value_views import projected,BASE,mark as docmark
from value_memory import lookup
from value_contrast import logcontrast
from value_check import brier
from value_schemas import basis
from value_panel import TITLE,TEXT
import value_changes

ROOT=OUT/'catalogue/current'
CONTROL='within-day forecast revision'
AXES=('direction','innovation')
SUBSETS=('fit','cal','review')


def before(t,step):
    z=batch(t,step)
    if step!='fit':return 0
    clocks=np.unique(z['times'])
    advance=clocks[3*len(clocks)//5]
    return int(np.searchsorted(z['times'],advance))


def limit(t,step):
    return int(batch(t,step)['times'][before(t,step)])


def earlier(t,source):
    cutoff=limit(t,'fit')
    rows=history(t,'cal',source)
    if not rows:return None
    visible=rows['end']<cutoff
    if visible.sum()<MIN:return None
    return {k:(v if k=='fields'else v[visible])for k,v in rows.items()}


def linked(earlier_,current):
    """Two evaluations of an identical, frozen likelihood under different document versions."""
    train=earlier_['x']
    test=current['x']
    n=len(test)
    # The two editions must have the same schema, but missing fields may differ.
    x,u=inputs(train,np.concatenate((test,test[:,::-1]),axis=0),'new')
    p,y=earlier_['p'],earlier_['y']
    freq=np.bincount(y,minlength=p.shape[-1])+1.
    flat=np.broadcast_to(freq/freq.sum(),p.shape)
    coeff=fit(x,y,flat,REG)
    risk=fit(x,y,p,REG)
    base=basis(p)
    known=np.linalg.solve(base.T@base+np.diag([0.]+[2.]*(base.shape[1]-1)),base.T@x@risk)
    offset=basis(current['p'])@known
    absolute=np.stack(np.split(center(u@coeff),2),1)
    conditional=np.stack(np.split(center(u@risk),2),1)-center(offset)[:,None]
    assert len(absolute)==n and np.isfinite(absolute).all() and np.isfinite(conditional).all()
    return dict(direction=absolute,innovation=conditional)


def head(t,step,source):
    at=before(t,step)
    n=len(batch(t,step)['ids'])
    current=timeline(t,step,source,np.arange(at,n))
    sample=earlier(t,source) if step=='fit'else history(t,step,source)
    if sample is None or len(sample['ids'])<MIN:return None
    assert sample['end'].max()<current['clock'].min()
    fields=linked(sample,current)
    observed,changed=complete(current['x'])
    entry=dict(ids=current['ids'],clock=current['clock'],observed=observed,active=changed,
               older=current['availability'][:,0],available=current['availability'][:,1],**fields)
    return entry,dict(n=len(sample['y']),seen=digest(sample['ids'].tolist()),last=int(sample['end'].max()),
            earliest=int(current['clock'].min()),names=digest(sample['fields'].tolist()))


def receipt(step):return ROOT/step/'complete.json'


def setup(step):
    return dict(code=sha(Path(__file__)),read=sha(Path(value_changes.__file__)),inputs=sha(note()),
             documentation=sha(docmark(step,BASE)),prefix=step,l2=REG,min_count=MIN,seeds=list(SEEDS))


def make(step):
    path=receipt(step)
    cfg=setup(step)
    if path.exists():
        assert read(path)['spec']==cfg
        return
    begin=monotonic()
    assert not (OUT/'frozen.json').exists()
    all_={}
    for t in TASKS:
        files={}
        for source in reports(t):
            state=head(t,step,source)
            if state is None:continue
            payload,metadata=state
            dest=path.parent/t/(digest(source)[:12]+'.npz')
            if dest.exists():
                with np.load(dest,allow_pickle=False)as h:
                    for k,v in payload.items():np.testing.assert_array_equal(h[k],v)
                value=sha(dest)
            else:value=save_npz(dest,**payload)
            files[source]=dict(metadata,file=dest.name,sha=value)
        print(utc(),step,t,len(files),len(batch(t,step)['ids'])-before(t,step),round(monotonic()-begin,1))
        all_[t]=files
    publish(path,dict(spec=cfg,by_task=all_,utc=utc(),seconds=monotonic()-begin))


@lru_cache(24)
def load(t,step):
    path=receipt(step)
    book=read(path)
    assert book['spec']==setup(step)
    bank={}
    for source,v in book['by_task'][t].items():
        f=path.parent/t/v['file']
        assert v['last']<v['earliest'] and sha(f)==v['sha']
        with np.load(f,allow_pickle=False)as pack:
            d=dict(pack)
            np.testing.assert_array_equal(d['ids'],batch(t,step)['ids'][before(t,step):])
            assert np.all(d['available']<=d['clock'])
            bank[source]=d
    return bank


def fixed_state(t,step):
    i=before(t,step)
    z=batch(t,step)
    return {k:(v[:,i:]if k in ('p','off','slope','pred')else v[i:]) for k,v in z.items()
             if k in ('p','off','slope','pred','ids','ix','times','start','end','dates')}


def source_free(t,step,name='first',power=1.5):
    """No external release required. Apply the first background re-reader when the feed can be isolated."""
    z=prior(fixed_state(t,step),power)
    if name=='regular':return z
    assert name=='first'
    if CONTROL not in load(t,step):return z
    # Opening this control must depend on neither change status nor previous-edition availability.
    # The reader itself is learned from historical public pairs. Its input here is the original fixed field.
    flow=load(t,step)[CONTROL]['direction'][:,0]
    seen=records(t,CONTROL)['values'][z['ix'],1]
    p=condition(z['p'],revision(z['p'],flow,1.),np.isfinite(seen).any(1).astype(float))
    return dict(z,p=p,pred=posterior(z,p))


def as_document(t,step,channel):
    z=projected(t,step)
    where=read(docmark(step,BASE))['arms'].index(channel)
    at=before(t,step)
    idx=np.full_like(z['pred'],where)
    ok,bias,delta,old=lookup(z,idx)
    return dict(observed=ok[0,at:],current=delta[0,at:],previous=old[0,at:],baseline=bias[0,at:])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=SUBSETS)
    make(p.parse_args().stage)
