"""Full-information diagnostic. Correction for missing/expired evidence measured against matched past publications."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_atlas import HOUSE,BOOK,bank
from value_last import receipt as records
from value_backcast import absent
from hashlib import sha256
import value_atlas,value_assimilate,value_trials
from value_partition import (FOLDER,DESCRIPTOR,MEASURE,AXES,SMOOTH,EPS,CAP,MEAN,
             MARGINAL,MINIMUM,matrix,partitions,proportions,move,load,mark as indexed,signal,inventory)
from value_assimilate import limit
from value_repoll import INCUMBENTS,benchmark
from value_check import brier
from scipy.special import expit,logit,softmax,ndtr
from value_backcast import delivery,moved
import value_partition,value_repoll
from value_spine import load as support,stamp as native
from value_data import CACHE
from scipy.spatial.distance import cdist
import sys
EXT=CACHE/'cpu/lgb-4.6.0'
if EXT.is_dir():sys.path.insert(0,str(EXT))
import lightgbm as gb
import value_spine
from value_gradient import (ROOT,ARGS,ROUNDS,STRIDE,SHOW,PRINTED,MOMENTS,FIRST,PHASES,EPSILON,TARGET,
  matrix_,filter_,assemble,logbase,train,parameters,donors,forward,folder,file_,settings,mark_,forecasts_)
import value_gradient

REPORT='probe'
PRIOR='prior'
CONVENTIONAL='regular'
REFERENCE='none'
CUTOFF=2.


def expand(q,shift):
    cap=np.maximum(1.,np.max(abs(shift),-1,keepdims=True)/CUTOFF)
    return np.where(np.max(abs(shift),axis=-1,keepdims=True)<1.e-10,q,
            softmax(logbase(q)+shift/cap,-1))


def proposals(packs):
    for g in SHOW:
        delta=packs[g+'_estimate']
        now,old,empty,mean=delta.swapaxes(0,1)
        yield g+'_all',now
        if g in (PRIOR,CONVENTIONAL):continue
        ref=CONVENTIONAL if g=='joint'else PRIOR
        yield g+'_back',old
        yield g+'_shift',now-old
        yield g+'_innovation',now-mean
        yield g+'_control',mean
        yield g+'_contrast',now-packs[ref+'_estimate'][:,0]
        yield g+'_residual',now-empty


def calculate(t,s):
    z=state(t,s);p=z['p'];y=training(t)[z['ix']]
    if t in informative():
        pack=forecasts_(t,s)
        q={key:expand(p,v) for key,v in proposals(pack)}
    else:
        a=np.zeros((len(SEEDS),len(MOMENTS),1,1))
        q={key:p for key,v in proposals({g+'_estimate':a for g in SHOW})}
    regular=posterior(z,p)
    assert np.array_equal(regular,z['pred'])
    correct=vote(regular,p.shape[-1])==y
    for label,probs in {REFERENCE:p,**q}.items():
        pred=posterior(z,probs)
        yes=vote(pred,p.shape[-1])==y
        yield dict(task=t,label=label,n=len(y),**metrics(z,y,pred,probs),
               fixed=int(np.sum(~correct&yes)),harmed=int(np.sum(correct&~yes)))


def task(s):
    assert s in PHASES[:2]
    f=folder(s)/(REPORT+'.json');tic=monotonic()
    cfg=dict(stage=s,script=sha(Path(__file__)),model=sha(mark_(s)),scope='training probe, multiple sources',
           seed=SEED,seeds=list(SEEDS),limit=CUTOFF)
    if f.exists():
        note=read(f);assert note['cfg']==cfg and sha(f.with_suffix('.csv'))==note['table']
        return
    assert not (OUT/'frozen.json').exists()
    rows=[];agg=defaultdict(list)
    for t in TASKS:
        for row in calculate(t,s):
            rows.append(row)
            agg[row['label']].append([row[k]for k in ('macro_f1','auroc','brier','fixed','harmed')])
    for key,values in agg.items():
        score=np.nanmean(values,0)
        print(s,key,*(round(v*100.,3)for v in score[:3]),*(int(q)for q in np.sum(values,0)[-2:]))
    publish(f,dict(cfg=cfg,table=table(f.with_suffix('.csv'),rows),seconds=monotonic()-tic,utc=utc()))


if __name__=='__main__':
    parser=ArgumentParser();parser.add_argument('stages',choices=PHASES[:2],nargs='+')
    for s in parser.parse_args().stages:task(s)
