"""Descriptive audit, not an eligible selector. Compare all recurring families on the whole assigned sample."""
from value_transfer import (SEED,SEEDS,TASKS,BASE,OUT,Path,read,sha,publish,table,monotonic,utc,ArgumentParser,
             Counter,lru_cache,np,effects,stamp,VERSION,training)
from value_contracts import condition,posterior,EPS
from value_data import vote,stats
import value_transfer

AUDIT=BASE/'descriptive'
MODES=('domestic','common','peers','raw','year','random')


def rows(t,s):
    z,a,defs,d,m=effects(t,s)
    y=training(t)[z['ix']]
    p=z['p'];pred=z['pred']
    n=len(y);k=p.shape[-1]
    truth=np.eye(k)[y]
    before=stats(y,pred,p).mean(0)
    routine=vote(pred,k)==y
    data=[]
    for g in sorted(set(m['family'])-{''}):
        j=np.flatnonzero(m['family']==g)
        # Price the same latest article for any formulation that found it.
        pos=np.full(n,-1,int)
        for x in sorted(j,key=lambda j:(d['time'][j],d['key'][j],d['body'][j])):pos[d['i'][x]]=x
        for mode in MODES:
            delta=m[mode][pos]
            signal=np.where((pos>=0)[:,None],delta,0.)
            if not np.any(signal):continue
            q=condition(p,signal)
            new=posterior(z,q)
            result=stats(y,new,q).mean(0)-before
            correct=vote(new,k)==y
            loss=.5*(np.square(p-truth)-np.square(q-truth)).sum(-1).mean(0)
            assert (loss[pos<0]==0).all()
            event=signal-np.sum(p*signal,axis=-1,keepdims=True)
            grad=((truth-p)*event).sum(-1).mean(0)
            noise=np.sum(event**2*p,axis=-1).mean(0)
            data.append(dict(task=t,stage=s,family=g,mode=mode,n=n,seen=int(sum(pos>=0)),effective=int(sum(
                 np.any(signal!=0.,axis=1))),brier=float(loss.sum()),gradient=float(grad.sum()),
                 curvature=float(noise.sum()),z=float(grad.sum()/np.sqrt(noise.sum()+EPS)),
                 f1=float(result[0]),auc=float(result[4])if np.isfinite(result[4])else '',
                 fixes=int(sum(correct&~routine)),harms=int(sum(~correct&routine))))
    return data


def main():
    tic=monotonic()
    dest=AUDIT/'summary.json'
    cfg=dict(inputs=[sha(stamp(s))for s in ('fit','cal')],reader=sha(Path(value_transfer.__file__)),
             code=sha(Path(__file__)),seed=SEED,order='latest then greatest stable ID')
    if dest.exists():
        assert read(dest)['configuration']==cfg
        return
    records=[]
    for t in TASKS:
        for s in ('fit','cal'):records+=rows(t,s)
        print(utc(),t,len(records),round(monotonic()-tic,2))
    publish(dest,dict(configuration=cfg,summary=table(dest.with_suffix('.csv'),records),
                    utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':main()
