"""For each question, certify before lookup whether any of its possible readings could change a decision."""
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
from value_data import CACHE
from value_sources import SESSION,save,hashkey
from urllib.parse import urlsplit
from zipfile import ZipFile
from contextlib import contextmanager
from fcntl import flock,LOCK_EX,LOCK_NB
from datetime import datetime,timezone
import csv,json,re,os,time,io
from value_public_tape import AREA,LOCAL,HOME,PART,SOURCES,archive,signature,stream
from value_tickbook import timeline,aligned,load as tape,OFFSET,RESOLUTION,LAG,MINUTE,PAUSE,file as tape_file
from value_teacherlog import feed as quotes
from zoneinfo import ZoneInfo
import value_public_tape,value_tickbook,sqlite3
from datetime import timedelta
from value_tapetime import (DAYS,MINIMUM,H,LENGTH,LAGGED,RESERVE,LOCAL_ZONE,REFERENCE,TAG,CLOCK,
    clock,minute,load_ as series)
from value_forumposts import (FINAL,DATABASE,SIGNED,QUALIFIED,DELAY,connection,reports as posts)
from value_partition import load as features,mark as aligned_stamp
import value_forumposts,value_tapetime
from value_screens import open_source,NOTE
import value_screens,pandas as pd
from value_barview import open_,date_,data_ as volumes
import value_barview
from value_snaptime import (verified,KEEP,ARCHIVE,ELAPSED,BUFFER,FAST)
from value_barview import TICKERS,MENU,DEST as PUBLISHED
import value_snaptime
from value_baskets import catalog,NOTEBOOK
from value_seek import write,w,REVISION,SYSTEM,LIMIT,request
from value_recipe import verify as decode
from value_streamtext import open_terms,scope,match,MARK as SOCIAL,tokenized,lexical
from value_speechbank import source as press,layout,channels,SIGN as RELEASES,BLOCK
from value_repoll import benchmark
import value_streamtext,value_speechbank,value_seek,value_baskets
from value_beats import (ROOT,FIND,ISSUE,DESK,CROWD,DIGITS,AGENDA,DIRECTIONS,REMARKS,book,
    hypotheses as proposals, label as initial)
import value_beats
from value_streamtext import verify as word_index
from value_partition import matrix,move,proportions
from value_backcast import delivery
from itertools import chain
from value_briefing import candidates,ticket,SPACE,language,good,frequent
from value_baskets import (CHANGE,PCTL,CATEGORIES,EXTRA,SUBSETS,SCREENS)
from value_barview import PHRASE
import value_briefing
from scipy.sparse import csr_matrix
from value_topicviews import (STORE,FIELDS,USUAL,VIEW,PLAIN,HEADER_ONLY,ALL,
      load as returns,mark as searched)
from value_assimilate import fit_step,shift
import value_topicviews
from scipy.special import softmax
from value_actionloss import (PHASES,TRAIN,CLOSE,EPSILON,UNIT,COHORT,setup,mark as payoff,training_log,apply,infer,evaluate)
from value_repoll import INCUMBENTS
import value_actionloss,value_repoll
from scipy.special import expit
from itertools import product
from value_purchases import (KERNEL,ENOUGH,EQUALIZATION,DYNAMIC,AUTO,COLD,FIRST,SECOND,RAW,WRITTEN,BETTER,
        DIRECT,OLDER,BOTH,SHUFFLED,POST,FREE,SEPARATE,PRIOR,plans,schedule,act,historical_age,paired)
import value_purchases
from value_purchasestudy import (TRIAL as SOURCE,DEST as BOOKED,ROLE,FEE,PHASES)
from value_backcast import moved
from value_actionloss import control,MAXIMUM
from value_skills import logits as prior_logits
import value_purchasestudy,value_backcast,value_skills

ROOT_=BOOKED.parent/'potential'
M=8
TOL=1.e-9
DRAWS=33
WORK=12
INACTIVE='none'


def band(h,p):
    # The midrank of any finite answer lies between these two endpoint ranks. Saturation is monotone
    # in this single scalar, even after the shared norm cap. No unknown time/receipt enters.
    x=h['readings']
    assert np.all(np.isfinite(x[np.isfinite(x)]))and not np.isinf(x).any()
    dims=(len(p),x.shape[1])
    lo,hi=(np.full(dims,c)for c in (-np.finfo(float).max,np.finfo(float).max))
    return tuple(infer(h['pre'],h['truth'],x,p,u)[0] for u in (lo,hi))


def possible(z,lo,hi,subintervals=M):
    """Enclose the softmax on each subinterval, then bound each affine class score independently.

    For numerator j the quantity exp(logit_i - logit_j) is monotone in the interpolation
    parameter. Thus each denominator is bounded by the sum of the per-term endpoint bounds.
    An omitted query cannot affect any of the three decisions; probabilities are not certified equal.
    """
    assert lo.shape==hi.shape and subintervals>0
    ns,n,k=z['p'].shape
    assert (lo.shape[0],lo.shape[2])==(n,k)
    q=prior_logits(z['p'])[:,:,None,:]
    v=z['off'][:,:,None,:];w=z['slope'][:,:,None,:]
    base=np.eye(k,dtype=bool)[z['pred']][:,:,None,:]
    active=np.zeros((ns,n,lo.shape[1]),bool)
    def differences(d):
        x=q+d[None]
        return np.exp(x[...,None,:]-x[..., :,None])
    a=differences(lo)
    for step in range(1,subintervals+1):
        current=lo+(hi-lo)*(step/subintervals)
        b=differences(current)
        low=1./np.maximum(a,b).sum(-1);high=1./np.minimum(a,b).sum(-1)
        a=b
        floor=np.where(base,v+np.minimum(w*low,w*high),0.).sum(-1)
        upper=np.where(base,-np.inf,v+np.maximum(w*low,w*high)).max(-1)
        assert np.isfinite(floor).all()and np.isfinite(upper).all()
        active|=upper>=floor-TOL
    return active.any(0)


def outcomes(h,p):
    # Deterministic quantiles of older issue-time readings. Missingness is integrated separately.
    baseline=h['readings']
    future=np.full((DRAWS,baseline.shape[1]),np.nan)
    ranks=(.5+np.arange(DRAWS))/DRAWS
    for j,col in enumerate(baseline.T):
        known=np.sort(col[np.isfinite(col)])
        if len(known):future[:,j]=known[np.floor(len(known)*ranks).astype(int)]
    full=np.repeat(p,DRAWS,axis=0)
    readouts=np.tile(future,(len(p),1))
    v,_=infer(h['pre'],h['truth'],baseline,full,readouts)
    return v.reshape(len(p),DRAWS,baseline.shape[1],p.shape[1])


def probed(h,z,reachable):
    p=z['p'].mean(0)
    chance=np.zeros(reachable.shape,float);benefit=chance.copy()
    coverage=np.isfinite(h['readings']).mean(0)
    for j in range(0,len(p),WORK):
        sl=slice(j,min(j+WORK,len(p)))
        if not np.any(reachable[sl]):continue
        delta=outcomes(h,p[sl])
        offered=moved(z['p'][:,sl,None,None,:],delta[None])
        score=z['off'][:,sl,None,None,:]+z['slope'][:,sl,None,None,:]*offered
        current=z['pred'][:,sl,None,None]
        reward=score.max(-1)-np.take_along_axis(score,current[...,None],axis=-1)[...,0]
        changed=score.argmax(-1)!=current
        assert not np.any(changed.any(axis=(0,2))&~reachable[sl])
        chance[sl]=changed.any(0).mean(1)*coverage[None]
        benefit[sl]=reward.mean(axis=(0,2))*coverage[None]
    return chance,benefit


def potential(h,z):
    lower,upper=band(h,z['p'].mean(0))
    reachable=possible(z,lower,upper)
    chance,value=probed(h,z,reachable)
    return dict(low=lower,high=upper,reachable=reachable,chance=chance,benefit=value)


def confirmed(z,d,h):
    # A deployment audit after selection; these observations do not enter the bound.
    v,m=d['moves'],d['active']
    off,scale=z['off'],z['slope']
    probes=moved(z['p'][:,:,None,:],v[None])
    alt=(off[:,:,None,:]+scale[:,:,None,:]*probes).argmax(-1)
    changed=(alt!=z['pred'][:,:,None]).any(0)
    assert not np.any(changed&~h['reachable'])
    lo,hi=h['low'],h['high']
    assert np.all(v[m]>=np.minimum(lo,hi)[m]-TOL)
    assert np.all(v[m]<=np.maximum(lo,hi)[m]+TOL)
    return changed


def seal(s,v):return ROOT_/s/v/'complete.json'


def setup_(s,v):
    return dict(stage=s,incumbent=v,episodes=sha(payoff()),train=sha(searched(TRAIN)),initial=sha(records(s)),
              benchmark=sha(snapshot(INCUMBENTS[v][0],s)) if v!=PRIOR else sha(records(s)),
              code=sha(Path(__file__)),grid=M,tolerance=TOL,regular=MAXIMUM,draws=DRAWS,seed=SEED,seeds=list(SEEDS),
              modules=[sha(Path(m.__file__))for m in (value_backcast,value_assimilate,value_skills,value_actionloss)])


def build(s,v):
    start=monotonic();key=seal(s,v);cfg=setup_(s,v)
    if key.exists():
        for t in TASKS:read_(t,s,v)
        return
    assert not (OUT/'frozen.json').exists()
    files={}
    for t in TASKS:
        f=key.parent/(t+'.json');g=f.with_suffix('.npz')
        if not f.exists():
            tic=monotonic()
            z=benchmark(t,s,v)
            h=training_log(t)
            x=potential(h,z)
            if not g.exists():save_npz(g,**x)
            else:
                with np.load(g,allow_pickle=False)as old:
                    for k,l in x.items():np.testing.assert_array_equal(old[k],l)
            changes=confirmed(z,apply(t,s,z),x)
            summary=dict(total=int(x['reachable'].size),could=int(x['reachable'].sum()),
                     reached=int(changes.sum()),opportunity=int(x['reachable'].any(1).sum()),
                     changed=int(changes.any(1).sum()))
            publish(f,dict(spec=cfg,sha=sha(g),actual=sha(searched(s)),checks=summary,utc=utc(),seconds=monotonic()-tic))
        a=read(f)
        assert a['spec']==cfg and a['actual']==sha(searched(s))and a['sha']==sha(g)
        files[t]=sha(f)
        print(utc(),v,t,a['checks'])
    publish(key,dict(spec=cfg,files=files,seconds=monotonic()-start,utc=utc()))


@lru_cache(24)
def read_(t,s,v):
    key=seal(s,v);cfg=setup_(s,v)
    a=read(key);f=key.parent/(t+'.json');p=f.with_suffix('.npz')
    b=read(f)
    assert a['spec']==b['spec']==cfg and sha(f)==a['files'][t]and sha(p)==b['sha']
    assert b['actual']==sha(searched(s))
    with np.load(p,allow_pickle=False)as d:return dict(d)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=PHASES)
    p.add_argument('prior',choices=(PRIOR,'calendar','strict'),nargs='+')
    a=p.parse_args()
    for v in a.prior:build(a.stage,v)
