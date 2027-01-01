"""Price a dated claim by its realized incremental value in settled prefixes.
The action critic has exactly one nonnegative coefficient per query, estimated against the routine prior.
"""
from value_data import (OUT,CACHE,SEED,SEEDS,TASKS,SPEC,SETUP,np,sha,Path,read,publish,table,
    monotonic,utc,ArgumentParser,digest,lru_cache,Counter,defaultdict,save_npz,training,vote,DAY,
    input_path,limits,prefix,data,stats)
from value_entrant import informative,STAMP
from value_assimilate import state,posterior
from value_firmness import origin,PRIMARY,PRIOR
from value_livebid import TRIAL as PREMIUM,GRANDFATHER,RESEARCH
from value_measurement import (base as incumbent,CLOUD,MODE)
from value_liveissue import versions,SERIAL
from value_trials import freeze,mark as snapshot,pick,result,review_calibration,strict
from value_actionloss import (UNIT,MAXIMUM,infer,evaluate,EPSILON,START,TRAIN_WIDTH)
from value_wager import joined,frames
from value_pricedesk import EARLY,TRAIN,CLOSE,PHASES
from value_backcast import delivery,absent,moved
from value_speechbank import (source as articles,articles as recover,ids as visible,signature,BLOCK,SIGN)
from value_topicviews import stemming
from value_seek import write,request,w,REVISION,SYSTEM,LIMIT
from value_recipe import verify
from replay_data import Model,hardware,stamp,flock,LOCK_EX,LOCK_NB
from replay_read import add_neutral
import value_seek,value_speechbank,value_liveissue,value_assimilate
import gzip,re,json,os,sqlite3
from datetime import datetime,timezone
from contextlib import ExitStack,closing
from itertools import product,chain
from hashlib import sha256
from scipy.special import softmax
from scipy.sparse import csr_matrix
from value_passagebank import (ROOT,SECRET,INVENTORY,ARCHIVE,INDEX,CEILING,READER,STARTS,MAX_AGE,
       tokens,key,terms,records,book,docrows,segment,retrieve)
import value_passagebank
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from value_phraseplanseq import (FIRST,LESSONS,WRITER,SIGNED,ASK,MISTAKE,SHAM,COLD,ACTOR,MECHANICAL,RAW,STANDARD,
       OPTIONS,USE,DISPLAY,EXAMPLE,NEEDS,focus,lessons,phrases,early,residual,targets,resolve)
import value_phraseplanseq
from value_directquote import (FILES,CLAIM,CATEGORIES,PARTS,K1,B,WINDOW,WORK,scope,assigned,query_matrix,
          issues,validate,mark as found,load as loaded)
import value_directquote
from replay_data import clean
from value_witnessline import (FOLDER,MODEL_CACHE,LOCK,BODY,SENTENCE,COVER,LENGTH,TITLE,ALL,REMOVED,
       deletion,describe,prompt,prepare as prompts,jobs,stamp_for,validate_values,inference,run,final,unpack)
from unittest.mock import patch
import value_witnessline
from value_directquote import active,scores,allocate
from value_phraseplanseq import SYMBOL,binary,useful,top
from value_actionloss import partitions
from value_firmness import box
from value_purchases import weights,value,ENOUGH
import value_firmness,value_purchases,value_actionloss
from value_addresscue import (SECOND,TRACE,ATTEMPT,ORDERS,CODES,REPAIR,FALSE,NONE,NODRAFT,MENTOR,FREE,
          LIST,BASIC,NAIVE,SUBJECT,TYPED,CONTENT,GUIDES,SIZE,LABEL,prefix_rows,materials,offers,program,names,literal)
from value_deletions import OMISSION,MUTEX
import value_addresscue
from value_telegraph import (PAGE,WIDE,AGENDA,LEADS,UNION,enabled,listing,fetch,check,source_passages)
from value_skills import logits
from value_trials import validate as valid_trial
import value_telegraph

DIARY=ROOT/'accounting'
VOLUME=1.
FIRM='explicit'
ALLREAD='continuous'
NOVEL='essential'
DIFFERENCE='lift'
DISPLACED='displaced'
CLOSED='occluded'
DESIGNS=(FIRM,ALLREAD,NOVEL,DIFFERENCE,CLOSED)
LEARN='settled'
FIX='fixed'
WASTE='always'
GLOBAL='global'
NOHOLD='use'
REROUTE='shuffle'
OPEN='always_open'
GUARDS=(LEARN,FIX,WASTE,GLOBAL,NOHOLD,REROUTE,OPEN)
PERSON='autonomous'
ROBOT='statistical'
DIRECT='initial'
TYPE='address'
CURRENCY=(DIRECT,TYPE)
JITTER=1.e-10


def take(h,j):
    assert len(h)==len(j)and np.all(j<h.shape[1])
    out=np.zeros((len(j),*h.shape[2:]),h.dtype)
    i=np.flatnonzero(j>=0)
    out[i]=h[i,j[i]]
    return out


def voice(p,explicit):
    # Center the reported outcome probabilities, retaining their joint mass. Insufficient = zero voice.
    assert np.isfinite(p).all()and np.allclose(p.sum(-1),1.)
    x=p[...,:-1]
    a=x-x.mean(-1,keepdims=True)
    if explicit:a=np.where((x.max(-1)>p[...,-1])[...,None],a,0.)
    return a


def report(p,m,kind):
    if kind==FIRM:return voice(p,True)
    if kind==ALLREAD:return voice(p,False)
    if kind==CLOSED:return voice(m,True)
    q=voice(p,True);b=voice(m,True)
    if kind==NOVEL:
        gone=(m.argmax(-1)!=p.argmax(-1))|(m[...,-1]>=m[...,:-1].max(-1))
        return np.where(gone[...,None],q,0.)
    if kind==DIFFERENCE:
        # Only the component of increased support in the direction actually stated can be credited.
        length=np.sum(q*q,-1,keepdims=True)
        marginal=np.sum(q*(q-b),-1,keepdims=True)
        return q*np.clip(marginal/(length+EPSILON),0.,1.)
    raise KeyError(kind)


def fit(p,y,x,prior=VOLUME):
    assert x.shape[0]==len(p)==len(y)and x.shape[-1]==p.shape[1]and prior>0.
    assert np.all(y>=0)
    # Estimate support for the voice *beyond* a constant and the prior. A constant direction cannot
    # earn the right to correct the prior on its own. Do not deploy the nuisance fit on silent rows.
    centred=x-x.mean(axis=0)
    weights_=p-p.mean(axis=0)
    gram=weights_.T@weights_+prior*np.eye(p.shape[1])
    tilt=np.linalg.solve(gram,weights_.T@centred.reshape(len(p),-1))
    innovative=centred-(weights_@tilt).reshape(x.shape)
    expected=(p[:,None,:]*innovative).sum(-1)
    actual=np.take_along_axis(innovative,y[:,None,None],axis=2)[:,:,0]
    gain=(actual-expected).sum(0)
    information=((p[:,None,:]*np.square(innovative)).sum(-1)-expected**2).sum(0)
    gain=np.where(np.max(np.abs(innovative),axis=(0,2))<=JITTER,0.,gain)
    assert (information>=-JITTER).all()
    return np.maximum(0.,gain)/(prior+np.maximum(information,0.))


def adjust(x,b):
    d=x*b[None,:,None]
    return d/np.maximum(1.,np.max(np.abs(d),axis=-1,keepdims=True)/MAXIMUM)


def value_(z,ids,delta,y):
    # Exact same logit floor, unchanged-row branch and affine decision rule as used at deployment.
    prior=z['p'][:,ids]
    corrected=moved(prior[:,:,None,:],delta[None])
    before=z['pred'][:,ids,None]
    after=(z['off'][:,ids,None]+z['slope'][:,ids,None]*corrected).argmax(-1)
    target=np.eye(prior.shape[-1])[y[ids]][None,:,None,:]
    old=(prior[:,:,None,:]-target)**2
    new=(corrected-target)**2
    g=.5*(old-new).sum(-1).mean(0)
    f=((after==y[ids][None,:,None]).astype(float)-(before==y[ids][None,:,None]).astype(float)).mean(0)
    quiet=np.max(abs(delta),axis=-1)<EPSILON
    assert np.all(np.abs(g[quiet])<JITTER)and np.all(f[quiet]==0.)
    return g,f


def direction(p,x):
    order=np.take_along_axis(x,p.argmax(-1)[:,None,None],axis=-1)[...,0]
    return np.sign(order)


def consent(h,kind):
    n=h['net'];r=h['brier']
    approval=[]
    for side in (-1,1):
        selected=(h['direction']==side)
        earned=(selected*r).sum(0)>0.
        safe=(selected*n).sum(0)>=-EPSILON
        approval.append(earned&safe)
    return np.stack(approval)


def price(z,ix,y,signal,kind):
    prior=z['p'].mean(0);active=signal.copy()
    out=[]
    for hist,rows in partitions(z,ix):
        assert max(z['end'][hist])<min(z['times'][rows])
        b=fit(prior[hist],y[hist],active[hist])
        step=adjust(active[rows],b)
        g,f=value_(z,rows,step,y)
        out.append(dict(brier=g,net=f,active=np.max(np.abs(step),axis=2)>JITTER,
            direction=direction(prior[rows],step),ix=rows,p=prior[rows],first=z['times'][rows],
            mature=z['end'][rows],available=np.full(len(rows),max(z['end'][hist]))))
    hist={k:np.concatenate([r[k]for r in out],axis=0)for k in out[0]}
    assert (hist['available']<hist['first']).all()
    hist['beta']=fit(prior[ix],y[ix],signal[ix])
    hist['allow']=consent(hist,kind)
    return hist


def credit(t,kind,a,b):
    z=state(t,TRAIN)
    ix=np.flatnonzero(z['end']<state(t,CLOSE)['times'].min())
    y=np.full(len(z['ix']),-1,int)
    if t in informative():y[ix]=targets(t,z,ix)
    signal=report(a,b,kind)
    if not signal.shape[1]:
        assert t not in informative()
        return {}
    assert np.all(y[ix]>=0)
    return price(z,ix,y,signal,kind)


def bids(old,p,policy=LEARN):
    if not old:return np.zeros((len(p),0))
    true=old['brier'],old['net'],old['active']
    if policy==REROUTE:true=tuple(np.roll(q,len(q)//2,axis=0)for q in true)
    w=weights(p,old['p'])
    a,fixed=value(*true,np.ones((1,w.shape[1])))
    b,relative=value(*true,w)
    if policy==GLOBAL:return np.broadcast_to(a,b.shape)
    if policy in (FIX,WASTE,OPEN):
        # Raw ranking for the force-search controls; accepted policies never use this tie-break as a price.
        return .5*(fixed+relative)
    return np.sqrt(a*b)


def possible(z):
    return np.any(box(z,MAXIMUM).sum(-1)>1,axis=0)


def select(z,history,columns,policy=LEARN,eligible=None):
    p=z['p'].mean(0)
    missing=np.full(len(p),-1,int)
    if not len(columns):return missing
    j=np.array(columns,int)
    rank=bids(history,p,LEARN if policy in (FIX,WASTE,OPEN)else policy)[:,j]
    choose=np.argmax(rank,axis=-1)
    permitted=rank.max(1)>0.
    if policy in (FIX,WASTE,OPEN):
        fallback=bids(history,p,policy)[:,j].argmax(1)
        choose=np.where(permitted,choose,fallback)
        permitted[:]=True
    if policy!=OPEN:permitted&=possible(z)if eligible is None else eligible
    return np.where(permitted,j[choose],-1)


def counter(requests,indices,arm):
    mapping={(q['topic'],q['arm']):j for j,q in enumerate(requests)}
    out=np.full(len(indices),-1,int)
    for i in np.flatnonzero(indices>=0):
        r=requests[indices[i]]
        j=mapping.get((r['topic'],arm))
        if j is not None and enabled(requests[j]):out[i]=j
    return out


def dispatch(z,idx,answer,ok,h,policy=LEARN,teacher=None):
    assert not np.any(idx>=answer.shape[1])
    if not h:
        assert np.all(idx<0)
        return absent(z)
    order=idx>=0
    observed=order&take(ok,idx)
    mentor=idx if teacher is None else teacher
    assert not np.any(order&(mentor<0))
    x=take(answer,idx)
    v=h['beta'][mentor].copy()
    if policy==WASTE:v[:]=2.*MAXIMUM
    delta=adjust(x[None],v)[0]
    sign=direction(z['p'].mean(0),delta[:,None])[:,0]
    allow=h['allow'][(sign>0.).astype(int),mentor]&(sign!=0.)
    if policy in (WASTE,NOHOLD):allow[:]=True
    d=np.where((allow&observed)[:,None],delta,0.)
    assert np.max(np.abs(d))<=MAXIMUM+JITTER
    return delivery(z,idx,order,observed,d)

