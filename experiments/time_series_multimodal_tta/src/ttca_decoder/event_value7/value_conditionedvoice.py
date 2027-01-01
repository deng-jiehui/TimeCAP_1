"""Train how reported facts move the forecast; the report reader never sets the outcome coefficient."""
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
from value_linecredit import (DIARY,VOLUME,FIRM,ALLREAD,NOVEL,DIFFERENCE,DISPLACED,CLOSED,DESIGNS,
   LEARN,FIX,WASTE,GLOBAL,NOHOLD,REROUTE,OPEN,GUARDS,PERSON,ROBOT,DIRECT,TYPE,CURRENCY,JITTER,
   take,voice,report,fit,adjust,value_,direction,consent,price,credit,bids,possible,select,counter,dispatch)
import value_linecredit,value_deletions
from value_linebatch import (ROUTES,PLAIN,RESERVED,INTERVENTIONS,PATHS,base,envelope,metadata,ledger,
     tag,references,ballots,answered,do,study,accounts,settle,old)
import value_linebatch
from value_linetrial import (JOINT,PEER,HISTORY,EXPOSURE,ERASE,CHOICE,RETAIN,RAWTERMS,ONLY,READINGS,
        AUTOMATIC,RELATED,ALTERNATIVE,group,on_days,TRIAL as PARENT)
from value_actionloss import control
from value_assimilate import normal,fit_step,shift
import value_linetrial
from value_proposition import (OBSERVER,PROTOCOL,SENTENCES,FACTS,KEYS,SIGNED_,WHAT,AUTHORED,UNCHANGED,
    STYLES,AIMS,roster)
from value_telegraph import remaining,rank,guard
import value_proposition
from value_factfinder import (BUNDLE,READINGS_,SUPPORT,IMPOSSIBLE,BASE as TRUESET,REDO,TREAT,SCOPE,
       tickets,charge,load_ as witness,path as testimony,note as journal,readout as substantiated)
import value_factfinder

CASHBOX=OBSERVER/'utility'
PROPOSITION='proposition'
GAMES=(DIRECT,TYPE,PROPOSITION)
VISIBLE='declared'
TONE='grade'
MASKED='masked'
DIAGNOSTICS=(VISIBLE,TONE)
NO_PRICE='uninformed'
ON='active'
LEVEL='plain'
WITHDRAW='no_change'
PRIMARY_VIEW=VISIBLE
TOL=1.e-10


def participants(method):
    return (BODY,COVER) if method!=PROPOSITION else (BODY,)


def paths(s,method):
    if method==PROPOSITION:
        return [testimony(s,group_,view)for group_ in TREAT for view in participants(method)]
    return [references(method,s,v)for v in participants(method)]


def hypotheses(method,t,s):
    if method!=PROPOSITION:
        plan,d=ledger(t,s,method)
        return [r|dict(form=r['arm'])for r in plan],d
    return tickets(t,s)


@lru_cache(40)
def account(method,t,s,intervention=BODY):
    if method==PROPOSITION:
        a,h=substantiated(t,s,intervention)
        # Support versus explicit counterevidence, in the language of the proposition.
        value_=a[...,0]-a[...,1]
        certain=a[...,:2].max(-1)>a[...,2]
    else:
        a,h=answered(t,s,intervention,method)
        plans,_=hypotheses(method,t,s)
        v=np.array([r['focus']for r in plans],int)
        # The publication-level automatic controls have no designated target. Use a fixed symmetric
        # convention matching the only focal class for binary tasks. Ternary reports remain target-blind.
        v=np.where(v>=0,v,1)
        assert np.all(v<a.shape[-1]-1)
        w=np.take_along_axis(a,v[None,:,None],axis=2)[...,0]
        value_=w-(1.-a[...,-1]-w)/(a.shape[-1]-2)
        certain=a[...,:-1].max(-1)>a[...,-1]
    assert not (certain&~h).any()
    return h,certain,value_


def values(method,t,s,style=VISIBLE,intervention=BODY):
    ok,voiced,x=account(method,t,s,intervention)
    if style==VISIBLE:return np.where(voiced,x,np.nan),ok
    if style==TONE:return np.where(ok,x,np.nan),ok
    raise KeyError(style)


def prior(t):
    z=state(t,TRAIN)
    ix=np.flatnonzero(z['end']<state(t,CLOSE)['times'].min())
    y=np.full(len(z['ix']),-1,int)
    if t in informative():y[ix]=targets(t,z,ix)
    return z,ix,y


def learn(t,measure):
    if not measure.shape[1]:
        assert t not in informative()
        return {}
    z,ix,y=prior(t);p=z['p'].mean(0)
    assert min(y[ix])>=0
    batches=[]
    for hist,rows in partitions(z,ix):
        assert z['end'][hist].max()<min(z['times'][rows])
        d,v=infer(p[hist],y[hist],measure[hist],p[rows],measure[rows])
        gain,net=value_(z,rows,d,y)
        moving=np.max(abs(d),axis=-1)>TOL
        assert not (moving&~np.isfinite(measure[rows])).any()
        batches.append(dict(ix=rows,p=p[rows],active=moving,direction=direction(p[rows],d),
             brier=gain,net=net,reported=np.isfinite(measure[rows]),first=z['times'][rows],
             mature=z['end'][rows],available=np.full(len(rows),max(z['end'][hist]))))
    logs={k:np.concatenate([b[k]for b in batches])for k in batches[0]}
    logs['allow']=consent(logs,LEARN)
    _,_,fence=prefix_rows(t)
    assert min(logs['first'])>=fence and max(logs['mature'])<min(state(t,CLOSE)['times'])
    assert (logs['available']<logs['first']).all()
    return logs


def file_(method):return CASHBOX/method/'prices.json'


def settings(method):
    return dict(method=method,views=list(DIAGNOSTICS),script=sha(Path(__file__)),paths=[sha(p)for p in paths(TRAIN,method)],
             source=sha(SETUP),roles=sha(STAMP),seed=SEED,seeds=list(SEEDS),penalty=value_assimilate.RIDGE,
             limit=MAXIMUM,width=UNIT,initial=START,parts=TRAIN_WIDTH,minimum=ENOUGH,
             code=[sha(Path(m.__file__))for m in (value_actionloss,value_assimilate,value_purchases,
                        value_linecredit,value_factfinder,value_linetrial)])


def histories(method):
    tic=monotonic();cfg=settings(method);f=file_(method)
    if f.exists():assert read(f)['spec']==cfg;return
    files={};rows=[]
    for t in TASKS:
        g=f.parent/(t+'.json');p=g.with_suffix('.npz')
        if not g.exists():
            items,_=hypotheses(method,t,TRAIN)
            pack={};summary=[]
            for v in DIAGNOSTICS:
                x,ok=values(method,t,TRAIN,v)
                logs=learn(t,x)
                pack.update({v+'_'+k:a for k,a in logs.items()})
                if not logs:continue
                gain=logs['brier'];net=logs['net']
                fee=value(gain,net,logs['active'],np.ones((1,len(net))))[0][0]
                for j,r in enumerate(items):
                    summary.append(dict(task=t,style=v,topic=r['topic'],author=r['arm'],method=r['form'],
                       status=r['status'],query=r['query'],n=len(net),hits=int(ok[logs['ix'],j].sum()),
                       voiced=int(logs['reported'][:,j].sum()),nonzero=int(logs['active'][:,j].sum()),
                       gain=float(gain[:,j].sum()),net=float(net[:,j].sum()),price=float(fee[j]),
                       plus=bool(logs['allow'][1,j]),minus=bool(logs['allow'][0,j])))
            if p.exists():
                with np.load(p,allow_pickle=False)as q:
                    assert set(pack)==set(q.files)
                    for k,a in pack.items():np.testing.assert_array_equal(a,q[k])
            else:save_npz(p,**pack)
            publish(g,dict(spec=cfg,cache=sha(p),rows=summary))
        meta=read(g);assert meta['spec']==cfg and meta['cache']==sha(p)
        rows+=meta['rows'];files[t]=sha(g)
        print(utc(),method,t,len(meta['rows']),round(monotonic()-tic,2),flush=True)
    publish(f,dict(spec=cfg,tasks=files,report=table(f.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-tic))


@lru_cache(42)
def paid(method,t,v):
    f=file_(method);h=read(f);g=f.parent/(t+'.json');p=g.with_suffix('.npz')
    assert h['spec']==settings(method)and h['tasks'][t]==sha(g)and read(g)['cache']==sha(p)
    with np.load(p,allow_pickle=False)as source:
        return {k[len(v)+1:]:source[k]for k in source.files if k.startswith(v+'_')}


def apply(train,y,x,p,u):
    if not u.shape[1]:return np.zeros((*u.shape,p.shape[-1]))
    d,ok=infer(train,y,x,p,u)
    assert np.max(abs(d))<=MAXIMUM+TOL and not np.any(d[~np.isfinite(u)])
    return d


@lru_cache(64)
def responses(method,t,s,v,intervention=BODY):
    # Apply the innovation learned against the routine forecast, including to the two stronger priors.
    z,ix,y=prior(t)
    learner=state(t,s)
    assert z['end'][ix].max()<learner['times'].min()
    a,h=values(method,t,TRAIN,v)
    x,ok=values(method,t,s,v,intervention)
    return apply(z['p'][:,ix].mean(0),y[ix],a[ix],learner['p'].mean(0),x),ok


def accept(z,idx,observed,delta,h,policy=LEARN):
    if not h:
        assert (idx<0).all()
        return absent(z)
    pulled=idx>=0
    ok=pulled&take(observed,idx)
    d=take(delta,idx)
    sign=direction(z['p'].mean(0),d[:,None])[:,0]
    keep=h['allow'][(sign>0.).astype(int),idx]&(sign!=0.)
    if policy==NOHOLD:keep[:]=True
    d=np.where((keep&ok)[:,None],d,0.)
    return delivery(z,idx,pulled,ok,d)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('method',choices=GAMES)
    histories(p.parse_args().method)
