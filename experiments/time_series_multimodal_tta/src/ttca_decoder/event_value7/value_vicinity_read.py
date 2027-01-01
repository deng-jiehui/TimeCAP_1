"""Make the new and incumbent candidate observations use the very same prequential reader."""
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
from value_vicinity import (INDEX,ROOM,load as extensions,RULES,ORIGINAL,OLDER as BUFFER,
   NAME as METAR,TFX)
from value_outreach import FILE,CASES,PLAN,plans_ as enquiries,VERSUS
from value_pagefit import (reading as existing,mark as fitted,block,rolling,old_state,before,
    HORIZONS,TRACK,CLIP as CLAMP)
from value_pageledger import revised,score,LOG
from value_sensors import merge
import value_vicinity,value_pagefit,value_pageledger,value_outreach
import value_sensors
from value_data import fixed
from collections import OrderedDict
from hashlib import sha256
import re

DIRECTORY=ROOM/'positions'
LOTS=(ORIGINAL,BUFFER)
FORWARD='previous'


def dossier(s):return DIRECTORY/s/'complete.json'


def setting(s):
    return dict(archives=sha(INDEX),stage=s,initial=sha(records(TRAIN)),future=sha(records(s)),base=sha(SETUP),
        screen=sha(STAMP),seed=SEED,seeds=list(SEEDS),source=sha(Path(__file__)),
        logic=[sha(Path(k.__file__))for k in (value_vicinity,value_pagefit,value_assimilate)])


def produce(t,s):
    meta,raw=extensions(t);other,delay=extensions(t,BUFFER)
    assert meta==other
    z=state(t,s);output=dict(ids=z['ids'])
    if not meta or t not in informative():return [],output,[]
    p,c=old_state(t);old=before(t,z);y=training(t)
    grid=defaultdict(list);used=[];d=data(t)
    for ids,row in rolling(t,s):
        assert ids.max()<len(y)
        # No tuning on delayed observations. Reapply the same coefficients and normalization by
        # replacing only current input rows. The fitting prefix must stay intact.
        args=(t,z,ids,row,meta)
        a,_=block(*args,raw,p,c,y,old)
        # Previous identifiers can overlap training. Only read the delayed current projection.
        # No delayed previous output is used.
        new=z['ix'][row]
        assert not set(ids).intersection(new)
        changed=dict(raw)
        for name in ('x','at','receipt'):
            q=raw[name].copy()
            q[new]=delay[name][new]
            changed[name]=q
        b,_=block(*args,changed,p,c,y,old)
        np.testing.assert_array_equal(a['scale'],b['scale'])
        grid['scale'].append(a['scale'])
        grid['previous'].append(a['previous'])
        for tag,out in zip(LOTS,(a,b),strict=True):
            for name in ('change','stamp','id','observed','usable','age'):
                grid[tag+'_'+name].append(out[name])
        used.append(dict(n=len(ids),end=int(d['end'][ids].max()),first=int(z['times'][row].min()),held=len(row)))
    output.update({k:np.concatenate(w)for k,w in grid.items()})
    return meta,output,used


def run(phases):
    for s in phases:
        dest=dossier(s);tic=monotonic();params=setting(s)
        if dest.exists():
            assert read(dest)['spec']==params
            continue
        assert not(OUT/'frozen.json').exists()
        files={}
        for t in TASKS:
            q=dest.parent/(t+'.json');f=q.with_suffix('.npz')
            if not q.exists():
                now=monotonic();m,d,steps=produce(t,s)
                publish(q,dict(spec=params,sha=save_npz(f,**d),menu=digest(m),count=len(m),
                        steps=steps,utc=utc(),seconds=monotonic()-now))
            a=read(q)
            assert sha(f)==a['sha']and a['spec']==params
            files[t]=sha(q)
            print(utc(),s,t,a['count'],len(a['steps']),round(monotonic()-tic,2),flush=True)
        publish(dest,dict(spec=params,files=files,seconds=monotonic()-tic,utc=utc()))


@lru_cache(21)
def extra(t,s):
    dest=dossier(s);cfg=read(dest)
    q=dest.parent/(t+'.json');f=q.with_suffix('.npz')
    assert cfg['spec']==setting(s)and cfg['files'][t]==sha(q)
    a=read(q)
    assert a['spec']==cfg['spec']and a['sha']==sha(f)
    m,_=extensions(t)if t in informative()else ([],{})
    assert a['menu']==digest(m)
    with np.load(f,allow_pickle=False)as state_:d=dict(state_)
    np.testing.assert_array_equal(d['ids'],state(t,s)['ids'])
    return m,d


@lru_cache(21)
def full(t,s):
    meta,d=existing(t,s)
    add,q=extra(t,s)
    names=('change','stamp','id','observed','usable','age')
    a={k:d[k]for k in (*names,'previous')}
    if add:
        np.testing.assert_array_equal(d['scale'],q['scale'])
        for k in a:
            a[k]=np.concatenate([a[k],q[k if k=='previous'else ORIGINAL+'_'+k]],axis=1)
    a['delayed']=a['change'].copy()
    if add:a['delayed'][:,len(meta):]=q[BUFFER+'_change']
    a['scale']=d['scale']
    a['ids']=d['ids']
    if not meta and not add:
        for k in ('change','delayed','previous'):
            a[k]=np.zeros((len(d['ids']),0,state(t,s)['p'].shape[-1]))
    return meta+add,a


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('phases',nargs='+',choices=HORIZONS)
    run(p.parse_args().phases)
