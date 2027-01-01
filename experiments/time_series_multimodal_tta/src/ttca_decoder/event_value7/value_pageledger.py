"""Which timely answers really distinguished an error? Scores only from forward predictions within fitting."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,
      training,vote,stats,monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_entrant import informative,STAMP
from value_assimilate import history,state,previous,controls,posterior,normal,residual
from value_trials import freeze,mark as snapshot,pick,result,strict,review_calibration
from value_check import metrics
from value_last import receipt as records
from value_backcast import absent,delivery,moved
from value_repoll import benchmark
from value_actionloss import (TRAIN,PHASES,CLOSE,UNIT,MAXIMUM,EPSILON,training_log,mark as payoff,infer,evaluate)
from value_partition import (load as terms,mark as inventory,inventory as sources,brief)
from value_purchasestudy import TRIAL as OLDER
from value_stipulate import TRIAL as AUTOMATIC
from value_skills import logits
from scipy.special import softmax
from itertools import product,chain
import value_assimilate,value_trials,value_last,value_partition,value_repoll,value_backcast
from value_firmness import WORK,PRIMARY,INCUMBENT,PRIOR,origin,box,NOTE
from value_topicviews import load as returns,mark as searched,CROWD,DESK,DIGITS,PLAIN,HEADER_ONLY
from value_actionloss import measure,partitions,apply as as_is
from value_purchases import (weights,value,plans,act,schedule,post_value,RAW,WRITTEN,BETTER,
     DYNAMIC,POST,FREE,AUTO,SEPARATE,COLD,SHUFFLED,ENOUGH,paired)
from value_purchasestudy import (proposals_,check_controls,FEE,ROLE)
from scipy.optimize import brentq
import value_actionloss,value_topicviews,value_purchases,value_purchasestudy,value_firmness
from value_units import temperature,calibrated
from value_atlas import BOOK
from value_sensors import INVENTORY
from value_speechbank import SIGN
from scipy.optimize import minimize
from scipy.special import logsumexp
import value_units,value_sensors,value_atlas,value_speechbank
from value_pagefit import (HOME,MODEL,HORIZONS,BATCH,RIDGE,CLIP,TOL,TRACK,mark as stamp,reading)
from value_neweditions import past_clock
from value_firmness import origin as baseline
from value_skills import logits
import value_pagefit

LOCATION=HOME/'earned'
NOTE_=LOCATION/'complete.json'
LOG='log'
DIFF='difference'
RATIO='inverse'
FLIP='pivotal'
PRESERVE='guarded'
LABEL='replacement'
CALIBRATE='blind'
DIRECT='ordinary'
MODES=(LOG,DIFF,RATIO,FLIP,PRESERVE,LABEL,CALIBRATE)
GRID=('new','old')
FLOOR=1.e-9
RULE=LOG


def classes(z,p):
    offset=z['off'][:,:,None,:];weight=z['slope'][:,:,None,:]
    return (offset+weight*p).argmax(-1)


def terms_(z,change,beta,mode):
    # change has shape [forecast, issue, class]. Execute the same posterior transport for each seed.
    p=z['p'][:,:,None,:];log=logits(p)
    b=beta[None,:,None,None]
    shift=change[None]
    plain=p
    if mode==LOG:return softmax(log+shift,-1)
    if mode==RATIO:return softmax(log+shift/b,-1)
    base=softmax(log*b,-1)
    if mode==CALIBRATE:return np.broadcast_to(base,(p.shape[0],*change.shape))
    full=softmax(log*b+shift,-1)
    if mode==LABEL:return full
    if mode==DIFF:
        diff=np.maximum(FLOOR,p+(full-base))
        return diff/diff.sum(-1,keepdims=True)
    if mode==FLIP or mode==PRESERVE:
        kept=classes(z,base)==z['pred'][:,:,None]
        new=classes(z,full)!=classes(z,base)
        # A decision-changing move is allowed only when identical recalibration without the page
        # keeps the current class; thus the extra evidence must be pivotal.
        if mode==FLIP:return np.where((new&kept)[...,None],full,plain)
        return np.where(kept[...,None],full,plain)
    raise KeyError(mode)


def revised(z,delta,beta,mode):
    silent=np.max(abs(delta),axis=-1)<=TOL
    q=terms_(z,delta,beta,mode)
    out=np.where(silent[None,:,:,None],z['p'][:,:,None,:],q)
    return out,classes(z,out)


def score(z,y,p,q):
    y=np.asarray(y)
    k=p.shape[-1]
    truth=np.eye(k)[y][None,:,None,:];base=z['p'][:,:,None,:]
    delta=.5*((base-truth)**2-(p-truth)**2).sum(-1)
    score_=(truth*(np.log(p.clip(min=FLOOR))-np.log(base.clip(min=FLOOR)))).sum(-1)
    old=(z['pred']==y[None,:])[:,:,None]
    new=q==y[None,:,None]
    net=new.astype(int)-old.astype(int)
    changed=z['pred'][:,:,None]!=q
    return dict(brier=delta.mean(0),logloss=score_.mean(0),net=net.mean(0),
             fixes=np.maximum(net,0).mean(0),harms=np.maximum(-net,0).mean(0),moved=changed.mean(0))


def shifted(t,z,d,prior):
    base=d['change']
    if prior=='old':return d['previous']
    if prior!='new':raise ValueError(prior)
    return base


def make(t):
    z=state(t,TRAIN);meta,d=reading(t,TRAIN)
    cutoff=state(t,CLOSE)['times'].min()
    pos=np.flatnonzero(z['end']<cutoff)
    assert len(pos)>0 and np.all(z['end'][pos]<cutoff)
    q=dict(ix=pos,ids=z['ids'][pos],time=z['times'][pos],end=z['end'][pos])
    if not meta:return q,[]
    labels=training(t)[z['ix'][pos]]
    active={k:z[k][:,pos]for k in ('off','slope','pred','p')}
    pred=active['p'].mean(0)
    base=active['pred']
    beta=d['scale'][pos]
    q.update(prob=pred,truth=labels,prior=base,usable=d['usable'][pos],seen=d['observed'][pos],
            evidence=d['change'][pos],receipt=d['id'][pos],beta=beta)
    rows=[]
    for mode in MODES:
        for usage in GRID:
            delta=shifted(t,z,d,usage)[pos]
            delta=np.where(q['usable'][...,None],delta,0.)
            updates,c=revised(active,delta,beta,mode)
            earned=score(active,labels,updates,c)
            assert not np.any(earned['brier'][~q['usable']])
            q.update({mode+'_'+usage+'_'+k:v for k,v in earned.items()})
            if usage!='new':continue
            for j,site in enumerate(meta):
                u=q['usable'][:,j]
                rows.append(dict(task=t,unit=j,method=mode,n=len(u),seen=int(u.sum()),
                    versions=len(set(q['receipt'][u,j])),issuer=site['issuer'],horizon=site['axis'],
                    expense=site['expense'],**{k:float(v[:,j].sum())for k,v in earned.items()}))
    return q,rows


def config():
    return dict(program=sha(Path(__file__)),source=sha(stamp(TRAIN)),seed=SEED,seeds=list(SEEDS),
                   modes=list(MODES),controls=list(GRID),limit=sha(records(CLOSE)),scale=sha(Path(value_pagefit.__file__)))


def build():
    tic=monotonic();f=NOTE_;cfg=config()
    if f.exists():
        assert read(f)['spec']==cfg
        return
    assert not (OUT/'frozen.json').exists()
    files={};all_rows=[]
    for t in TASKS:
        q=LOCATION/(t+'.npz');note=q.with_suffix('.json')
        if not note.is_file():
            start=monotonic()
            pack,rows=make(t)
            if not q.exists():save_npz(q,**pack)
            else:
                with np.load(q,allow_pickle=False)as prior:
                    for k,v in pack.items():np.testing.assert_array_equal(v,prior[k])
            publish(note,dict(spec=cfg,sha=sha(q),rows=rows,utc=utc(),seconds=monotonic()-start))
        doc=read(note)
        assert doc['spec']==cfg and doc['sha']==sha(q)
        files[t]=sha(note);all_rows+=doc['rows']
        print(utc(),t,[sum(a['method']==k and a['net']>TOL and a['brier']>TOL and a['logloss']>TOL for a in doc['rows'])
              for k in MODES],round(monotonic()-tic,1))
    publish(f,dict(spec=cfg,files=files,table=table(f.with_suffix('.csv'),all_rows),utc=utc(),seconds=monotonic()-tic))


@lru_cache(7)
def history_(t):
    q=LOCATION/(t+'.npz');note=q.with_suffix('.json')
    ledger=read(NOTE_);d=read(note)
    assert config()==ledger['spec']==d['spec']and ledger['files'][t]==sha(note)and d['sha']==sha(q)
    with np.load(q,allow_pickle=False)as raw:a=dict(raw)
    assert np.all(a['end']<state(t,CLOSE)['times'].min())
    return a


if __name__=='__main__':ArgumentParser().parse_args();build()
