"""Test on a separate calibration tail whether confident early exits preserve both classification metrics."""
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from ablation_stats import choose_block, read, sha, skill, write
from forecast_revision_reader import OUT, REGIONS, SEED_NAMES, STAGED, cut, draws, load, samples, weights


def fit(y,p):
    t=cut(y,p)
    cls=(p>=t).astype(int)
    g=np.where(cls,(p-t)/(1-t),(t-p)/t)
    gates=[np.quantile(g[cls==k],2/3) if np.any(cls==k) else 2. for k in range(2)]
    return t,gates


def candidates(p,t,gates):
    cls=(p>=t).astype(int); gap=np.where(cls,(p-t)/(1-t),(t-p)/t)
    accepted=gap>=np.asarray(gates)[cls]
    return cls,{'dry':accepted&(cls==0),'rain':accepted&(cls==1),'both':accepted}


def check(out):
    start=time.monotonic();out.mkdir(exist_ok=False)
    write(out/'protocol.json',dict(source=sha(__file__),basis='Exploratory risk check on existing calibration days only. Model was fit previously on earlier dates. First 60% of calibration minus two days fits macro-F1 cutoff and top third per predicted class; remaining 40% (less final day) is reserved to compare with the reader. No later or test label read.',
          arms=['dry','rain','both'],criteria='Base encoder and reader require skill on prefix. For each arm use one-sided exact sign test for additional correct decisions and one-sided paired block percentile lower limits for both accuracy and macro-F1. Alpha=0.05/3 per candidate; limits must exceed or equal zero, sign test must pass. Time block rule estimated on prefix only. Descriptive selection screen, not a coverage guarantee for temporally dependent outcomes.'))
    rows=[]
    for reg,group in REGIONS.items():
        for ds in group:
            ids,y,r,_,pack=samples(STAGED,reg,ds,'cal');end=int(.6*len(y))
            base=load(OUT,reg,ds,'cal',ids)['aligned'];prefix=slice(None,end-2);tail=slice(end,-1)
            preds=[r,pack['ensemble'][1].argmax(1),(base['ensemble'][0]>=.5).astype(int)]
            checks=[skill(y[prefix],v[prefix],2,2026) for v in preds]
            enabled=all(v['kappa']>0 and v['kappa_permutation_p']<.05 for v in checks)
            b=max(choose_block(y[prefix],v[prefix]) for v in preds)
            truth=y[tail];llm=r[tail]
            w=weights(len(truth),b,np.random.default_rng(2026),5000)
            ref=draws(truth,llm,2,w)['macro_f1']
            for seed in SEED_NAMES:
                p=base[seed][0];t,gates=fit(y[prefix],p[prefix])
                cls,options=candidates(p[tail],t,gates)
                for arm,mask in options.items():
                    candidate=np.where(mask,cls,llm)
                    ok,old=candidate==truth,llm==truth
                    wins=int((ok&~old).sum());losses=int((~ok&old).sum())
                    sign=binomtest(wins,wins+losses,alternative='greater').pvalue if wins+losses else 1.
                    accuracy=(w@(ok.astype(float)-old))/w.sum(1)
                    f1=draws(truth,candidate,2,w)['macro_f1']-ref
                    lower=np.quantile([accuracy[1:],f1[1:]],.05/3,axis=1)
                    passed=enabled and sign<=.05/3 and min(lower)>=0
                    rows.append(dict(region=reg,dataset=ds,seed=seed,base_eligible=enabled,arm=arm,n=len(truth),exits=int(mask.sum()),
                             corrected=wins,spoiled=losses,sign_p=sign,delta_accuracy=accuracy[0],delta_f1=f1[0],
                             lower_accuracy=lower[0],lower_f1=lower[1],passed=passed,block=b,
                             reader_kappa=checks[0]['kappa'],reader_ba=checks[0]['balanced_accuracy'],reader_p=checks[0]['kappa_permutation_p']))
    tab=pd.DataFrame(rows);tab.to_csv(out/'calibration.csv',index=False)
    write(out/'audit.json',dict(seconds=time.monotonic()-start,select_used=False,test_used=False))
    print(tab.query("seed=='ensemble' and base_eligible")[['region','dataset','arm','exits','corrected','spoiled','sign_p','passed']].to_string(index=False))


if __name__=='__main__':
    check(OUT/'risk_check')
