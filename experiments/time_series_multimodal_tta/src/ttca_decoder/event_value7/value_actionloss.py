"""Chronological replay of every unique action. The no-query and unchanged-forecast alternatives both earn zero."""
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

COHORT=SPACE/'payoff'
CLOSE='cal'
TRAIN='fit'
PHASES=('cal','review')
EPSILON=1.e-10
TRAIN_WIDTH=5
START=2
UNIT=16
ZOOM=2.
REGULARIZATION=6.
MAXIMUM=np.log(2.)
STRENGTH=0
VOTE=2
CONTEXT=7
MAIN='value'
BATCH=1


def measure(d,keys):
    i=np.arange(len(keys))
    chosen=np.array([VOTE if r['channel']==CROWD else STRENGTH for r in keys],int)
    return d['raw'][:,i,chosen]


def partitions(z,keep):
    # Each loss is out-of-time and computed from a growing prefix. No future episode is folded back in.
    n=len(keep);assert n==0 or np.all(np.diff(keep)==1)
    for j in range(n*START//TRAIN_WIDTH,n,UNIT):
        dates=keep[j:j+UNIT]
        origin=int(z['times'][dates[0]])
        older=keep[z['end'][keep]<origin]
        assert len(older)<len(keep)and np.all(z['end'][older]<origin)
        if len(older)>=UNIT:yield older,dates


def condition(p):
    a=2.*p-1.
    return np.column_stack((np.ones(len(a)),a,a**2))


def control(train,apply,x,ok):
    c=condition(train);u=condition(apply)
    md=len(c);k=c.shape[1]
    target=c.T@(ok[:md]*x[:md])
    precision=ok[:md].astype(float).T@((c[:,:,None]*c[:,None,:]).reshape(md,-1))
    penalty=np.diag([EPSILON]+[REGULARIZATION]*(k-1))
    beta=np.linalg.solve(precision.reshape(-1,k,k)+penalty,target.T[...,None])[...,0]
    forecast=np.concatenate([c,u])@beta.T
    return np.where(ok,(x-forecast).clip(-ZOOM,ZOOM),0.)


def infer(train,y,cards,apply,readings):
    n=len(y);k=train.shape[1]
    if not readings.shape[1]:return np.zeros((*readings.shape,k)),np.zeros(readings.shape,bool)
    x,active=normal(cards,readings)
    scores=control(train,apply,x,active)
    beta=fit_step(train,scores[:n],y)
    update=shift(scores[n:],beta)
    update=update/np.maximum(1.,np.abs(update).max(-1,keepdims=True)/MAXIMUM)
    assert np.all(update[~active[n:]]==0.)
    return update,active[n:]


def evaluate(z,ids,change,y):
    base=z['p'][:,ids,None,:]
    p=softmax(np.log(base.clip(min=1.e-20))+change[None],axis=-1)
    silent=(change==0.).all(-1)
    p=np.where(silent[None,:,:,None],base,p)
    q=(z['off'][:,ids,None,:]+z['slope'][:,ids,None,:]*p).argmax(-1)
    first=z['pred'][:,ids,None]
    vector=np.eye(p.shape[-1])[y[ids]][None,:,None,:]
    g=.5*((np.square(base-vector)-np.square(p-vector)).sum(-1)).mean(0)
    f=((q==y[ids][None,:,None]).astype(float)-(first==y[ids][None,:,None]).astype(float)).mean(0)
    assert np.all(g[silent]==0.) and np.all(f[silent]==0.)
    return g,f


def model(t):
    arms,keys,d=returns(t,TRAIN)
    z=state(t,TRAIN)
    cutoff=state(t,CLOSE)['times'].min()
    ix=np.flatnonzero(z['end']<cutoff)
    assert np.max(z['end'][ix])<cutoff
    values=measure(d,keys);p=z['p'].mean(0)
    x=values[ix];votes=p[ix]
    y=np.full(len(values),-1,int)
    if t in informative():y[ix]=training(t)[z['ix'][ix]]
    assert (np.min(y[ix])>=0)==(t in informative())
    packet=dict(episodes=ix,readings=x,pre=votes,truth=y[ix],dates=z['times'][ix])
    positions=[];logs=[]
    if len(keys):assert t in informative()
    for before,rows in partitions(z,ix):
        change,seen=infer(p[before],y[before],values[before],p[rows],values[rows])
        if len(keys):g,f=evaluate(z,rows,change,y)
        else:g=f=np.zeros(seen.shape)
        assert not np.any(seen&~d['hit'][rows])
        logs.append(dict(example=rows,prob=p[rows],delta=change,active=seen,brier=g,net=f,
             hits=d['hit'][rows],clock=z['times'][rows],settled=z['end'][rows],train=np.full(len(rows),len(before)),
             through=np.full(len(rows),z['end'][before].max())))
        positions.extend(rows)
    packet.update({k:np.concatenate([row[k]for row in logs],axis=0)for k in logs[0]})
    assert np.all(packet['through']<packet['clock'])and np.all(packet['settled']<cutoff)
    assert len(set(positions))==len(positions)
    return packet


def setup():
    return dict(history=sha(searched(TRAIN)),release=sha(records(TRAIN)),preflight=sha(STAMP),code=sha(Path(__file__)),
           reference=sha(SETUP),earliest=sha(records(CLOSE)),seed=SEED,seeds=list(SEEDS),batch=UNIT,parts=TRAIN_WIDTH,
           start=START,clip=MAXIMUM,ridge=REGULARIZATION,rank_scale=ZOOM,features=list(FIELDS),
           modules=[sha(Path(x.__file__))for x in (value_assimilate,value_topicviews)])


def mark():return COHORT/'complete.json'


def build():
    f=mark();spec=setup();now=monotonic()
    if f.is_file():
        for t in TASKS:training_log(t)
        return
    assert not (OUT/'frozen.json').exists()
    hashes={}
    for t in TASKS:
        q=COHORT/(t+'.npz');note=q.with_suffix('.json')
        if not note.exists():
            start=monotonic()
            d=model(t)
            if not q.exists():save_npz(q,**d)
            else:
                with np.load(q,allow_pickle=False)as prior:
                    for k,v in d.items():np.testing.assert_array_equal(v,prior[k])
            publish(note,dict(spec=spec,digest=sha(q),seconds=monotonic()-start,utc=utc()))
            h=d['brier'].sum(0);net=d['net'].sum(0)
            print(utc(),t,len(d['example']),d['active'].shape[1],int((h>EPSILON).sum()),
                'also positive decisions',int(((h>EPSILON)&(net>EPSILON)).sum()))
        a=read(note)
        assert a['spec']==spec and a['digest']==sha(q)
        hashes[t]=sha(note)
    publish(f,dict(spec=spec,files=hashes,seconds=monotonic()-now,utc=utc()))


@lru_cache(7)
def training_log(t):
    a=read(mark());f=COHORT/(t+'.json');b=read(f);p=f.with_suffix('.npz')
    assert a['files'][t]==sha(f)and a['spec']==b['spec']==setup() and b['digest']==sha(p)
    with np.load(p,allow_pickle=False)as state_:return dict(state_)


def apply(t,s,z):
    h=training_log(t);a,k,d=returns(t,s);left,names,_=returns(t,TRAIN)
    assert s in PHASES and a==left and all((x['channel'],x['words'],x['side'])==(y['channel'],y['words'],y['side'])
                            for x,y in zip(k,names,strict=True))
    assert h['settled'].max()<z['times'].min()
    p=z['p'].mean(0)
    x=measure(d,k)
    delta,seen=infer(h['pre'],h['truth'],h['readings'],p,x)
    assert np.all(delta[~seen]==0.)and not np.any(seen&~d['hit'])
    # Fixed-support controls. A one-episode delay includes the same earlier missingness, never the current value.
    all_times=np.r_[h['dates'],z['times']]
    assert np.all(np.diff(all_times)>=0)
    pos=all_times.searchsorted(z['times'],'left')-1
    delayed=np.vstack([h['readings'],x])[pos]
    past,_=infer(h['pre'],h['truth'],h['readings'],p,delayed)
    return dict(memo=h,cases=a,keys=k,x=x,moves=delta,active=seen,evidence=d,delayed=past)


if __name__=='__main__':ArgumentParser().parse_args();build()
