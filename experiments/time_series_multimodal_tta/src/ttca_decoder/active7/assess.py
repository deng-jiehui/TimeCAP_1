"""One historical score. All inference works on locked decisions, without model selection."""
from collections import defaultdict
from pathlib import Path
import argparse,hashlib
from time import monotonic
import numpy as np
from scipy.stats import binomtest
from protocol import (TASKS, SEEDS, DEFAULT, RUNS, prefix, paths, read, write, table,
                      verify, sha, stamp, seed_all)
from trial import ARMS, PRIMARY, EXTRA, check_lock

LABEL_BANK=RUNS/'timecap_replay_bert_d64_lr-1e4_bs-16_k5_s2022-26'
INDEX={name:i for i,name in enumerate(ARMS)}
METRICS=('macro_f1','kappa','ba','accuracy')


def inputs(out,records):
    receipt=read(out/'predictions.lock.json')
    assert sha(out/'design.lock.json')==receipt['design'] and sha(out/'access.csv')==receipt['access']
    docs=read(LABEL_BANK/'split.json')['tasks']
    result={}; sources={}
    assert len(set(ARMS))==len(ARMS)
    for pair in (*PRIMARY,*EXTRA):
        a,b=pair.split('-');assert a in ARMS and b in ARMS and a!=b
    for t in TASKS:
        v=records[t]; a=receipt['files'][t]; f=LABEL_BANK/'encoder'/(t+'.npz')
        # The earlier chronology restored 13 weeks preceding the old mortality origin.
        offset=13 if t=='healthcare_mortality' else 0
        m,c,n=[v[key] for key in ('m','c','n')]
        assert sha(f)==docs[t]['input_sha256'] and n-offset<=docs[t]['windows']['train'][0]
        for key,end in [('ids',n),('dates',n),('train_y',m)]:
            np.testing.assert_array_equal(prefix(f,key,end-offset),prefix(paths(t)['encoder'],key,end)[offset:])
        sources[t]=(f,c-offset,n-offset)
        days=prefix(f,'dates',n-offset)[c-offset:]
        ids=prefix(f,'ids',n-offset)[c-offset:]
        assert len(set(ids))==n-c and a['ids']==v['ids']==hashlib.sha256('\n'.join(ids).encode()).hexdigest()
        pred=[];k=3 if t.startswith('finance') else 2
        for seed,r in zip(SEEDS,a['files'],strict=True):
            p=out/a['subdir']/f's{seed}_issued.npz'
            assert sha(p)==r['issued'] and seed==r['seed']
            assert sha(p.parent/f's{seed}.npz')==r['model']
            with np.load(p) as z:
                np.testing.assert_array_equal(z['ids'],ids)
                np.testing.assert_array_equal(z['dates'],days)
                assert z['classes']==k and z['actions'].shape==(len(ARMS),n-c)
                pred.append(z['actions'])
        act=np.stack(pred,axis=1)
        assert np.isin(act,np.arange(k)).all()
        with np.load(paths(t)['base']) as z:np.testing.assert_array_equal(act[0],z['label_timecap'])
        result[t]=(days,act,k)
    return result,sources


def calendar_weights(data,blocks,factor,reps):
    rng=np.random.default_rng(2026+104729*factor)
    shared={};result={}
    for t,(dates,_,_) in data.items():
        domain=t.split('_')[0];key=(domain,tuple(dates));n=len(dates)
        if key not in shared:
            assert all(g!=domain or not set(x).intersection(dates) for g,x in shared)
            b=min(blocks[domain]*factor,n)
            start=rng.integers(0,n,(reps,(n+b-1)//b))
            rows=((start[:,:,None]+np.arange(b))%n).reshape(reps,-1)[:,:n]
            draws=np.bincount((rows+np.arange(reps)[:,None]*n).ravel(),minlength=n*reps).reshape(reps,n)
            shared[key]=np.vstack((np.ones((1,n)),draws))
        result[t]=shared[key]
    return result


def metrics(conf):
    actual=conf.sum(-1);assigned=conf.sum(-2);n=actual.sum(-1)
    hits=np.diagonal(conf,axis1=-2,axis2=-1)
    f=(2.*hits/(actual+assigned).clip(1)).mean(-1)
    ba=(hits/actual.clip(1)).sum(-1)/(actual>0).sum(-1).clip(1)
    chance=(actual*assigned).sum(-1)
    kappa=(n*hits.sum(-1)-chance)/(n**2-chance).clip(1)
    return np.stack([f,kappa,ba,hits.sum(-1)/n],axis=-1)


def compute(y,act,k,w):
    # One vectorized weighted confusion table per method and fitting seed, same draws across all arms.
    m,s,n=act.shape
    assert n==len(y) and w.shape[1]==n
    flat=np.eye(k*k)[y[None,None]*k+act].transpose(2,0,1,3).reshape(n,-1)
    point=metrics(flat.sum(0).reshape(m,s,k,k))
    means=[]
    for j in range(0,len(w),512):
        cells=(w[j:j+512]@flat).reshape(-1,m,s,k,k)
        means.append(metrics(cells).mean(2))
    draws=np.concatenate(means)
    np.testing.assert_allclose(point.mean(1),draws[0],atol=1.e-12)
    return point,draws


def majority(pred,k):
    return (np.eye(k)[pred].sum(1)+.1*np.eye(k)[pred[:,0]]).argmax(-1)


def mcnemar(a,b):
    pos=int((a&~b).sum()); neg=int((b&~a).sum())
    return dict(fixes=pos,harms=neg,mcnemar_p=float(binomtest(pos,pos+neg).pvalue) if pos+neg else 1.)


def stats(data,ys,lock,dest):
    points=[]; seeds=[]; comparisons=[]; mc=[]; support=[];cm=[]
    correct={};by_seed={}
    for t,(dates,act,k) in data.items():
        y=ys[t]
        assert np.isin(y,np.arange(k)).all() and len(y)==len(dates)
        correct[t]=majority(act,k)==y
        by_seed[t]=act==y
        support.append(dict(task=t,n=len(y),counts=np.bincount(y,minlength=k).tolist(),
                            start=dates[0],end=dates[-1]))
        for name,j in INDEX.items():
            for seed,p in zip(SEEDS,act[j]):
                counts=np.bincount(y*k+p,minlength=k*k).reshape(k,k)
                cm.append(dict(task=t,method=name,seed=seed,confusion=counts.tolist()))
    for x in (correct,by_seed):x['equal7']=np.concatenate(list(x.values()),axis=-1)
    for factor in lock['factors']:
        w=calendar_weights(data,lock['blocks'],factor,lock['reps'])
        score={};draws={}
        for t,(_,act,k) in data.items():score[t],draws[t]=compute(ys[t],act,k,w[t])
        for a in (score,draws):a['equal7']=sum(a.values())/len(TASKS)
        for t,x in score.items():
            if factor==1:
                for name,j in INDEX.items():
                    row=dict(task=t,method=name,n=correct[t].shape[-1])
                    for i,key in enumerate(METRICS):
                        row[key]=x[j,:,i].mean();row[key+'_sd']=x[j,:,i].std(ddof=1)
                    points.append(row)
                    for seed,val in zip(SEEDS,x[j]):
                        seeds.append(dict(task=t,method=name,seed=seed,**dict(zip(METRICS,val))))
            for pair in (*PRIMARY,*EXTRA):
                a,b=[INDEX[u] for u in pair.split('-')]
                base=dict(task=t,contrast=pair)
                if factor==1:
                    for j,seed in enumerate(SEEDS):
                        mc.append(dict(**base,seed=seed,**mcnemar(by_seed[t][a,j],by_seed[t][b,j])))
                result=dict(**base,block_factor=factor,**mcnemar(correct[t][a],correct[t][b]))
                v=draws[t][:,a]-draws[t][:,b]
                for col,name in enumerate(METRICS):
                    result[name]=v[0,col]
                    result[name+'_lo'],result[name+'_hi']=np.quantile(v[1:,col],[.025,.975])
                result['family']=('primary' if pair in PRIMARY else 'secondary')
                size=len(PRIMARY) if pair in PRIMARY else len(EXTRA)
                result['sim_lo'],result['sim_hi']=np.quantile(v[1:,0],[.025/size,1-.025/size])
                result['task_lower']=np.quantile(v[1:,0],.05/len(TASKS)) if t!='equal7' else ''
                comparisons.append(result)
    for name,rows in [('metrics',points),('seeds',seeds),('effects',comparisons),('mcnemar_seed',mc),
                      ('support',support),('confusion',cm)]:table(dest/(name+'.csv'),rows)
    return {r['method']:r['macro_f1'] for r in points if r['task']=='equal7'}


def run(out):
    tic=monotonic();seed_all();lock=check_lock(out)
    data,sources=inputs(out,verify(out))
    calendar_weights(data,lock['blocks'],1,2)
    dest=out/'score'; dest.mkdir(exist_ok=False)
    write(dest/'opened.json',dict(time=stamp(),predictions=sha(out/'predictions.lock.json'),
          training_bank=sha(LABEL_BANK/'split.json'),source='train_y prefix only, ID and date aligned'))
    ys={t:prefix(p,'train_y',n)[c:].astype(int) for t,(p,c,n) in sources.items()}
    scores=stats(data,ys,lock,dest)
    write(dest/'complete.json',dict(time=stamp(),seconds=monotonic()-tic,n=sum(map(len,ys.values())),
          hashes={p.name:sha(p) for p in dest.iterdir()},equal7=scores))
    for arm,score in scores.items():print(arm,round(score*100,3))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=DEFAULT)
    run(**vars(ap.parse_args()))
