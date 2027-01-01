"""Isolate pre-search feedback, query edits, and post-search retention at the same precommitted clocks."""
from value_revision import (TASKS,SEED,SEEDS,sha,Path,task,lookup,replies,ROOT,
       DEPLOY,np,LEVELS,CHALLENGE,ArgumentParser,FAMILIES)
from value_anchor import (act,choice,prepare,publication,absent,freeze,review_calibration,match,strict)
from value_contracts import RATES,REG,EPS
from value_trials import mark
import value_contracts,value_nooffer

TRIAL='apprentice'
PLANS=('informed','new','trained','agent')
EDITS=(*LEVELS,*CHALLENGE,'specific','write','informed','unrestricted','trained')


def swap(ctx,col,name):
    # Compare wording while holding fixed the original price paid for a chosen issue and the
    # credit earned for its prior predictions. A free choice may leave the subject altogether.
    labels=ctx['defs']
    cols={d['arm']:j for j,d in enumerate(labels)}
    out=col.copy()
    for i,j in enumerate(col):
        if j<0:continue
        d=labels[j]
        if name in (*CHALLENGE,'unrestricted','trained'):out[i]=cols[name]
        elif d['topic']is not None:out[i]=cols[name+'@'+str(d['goal'])]
    return out


def read_as(ctx,target,col,ask,mode='normal'):
    """One chosen request per clock. No rerouting after seeing a reply."""
    n=len(col);i=np.arange(n)
    assert (target[ask]>=0).all()and (col[ask]>=0).all()
    clone=dict(ctx,a={k:v.copy()for k,v in ctx['a'].items()},ok=ctx['ok'].copy(),signal=ctx['signal'].copy())
    for key in ('ok','signal'):clone[key][i,col]=ctx[key][i,target]
    for k,v in ctx['a'].items():clone['a'][k][i,col]=v[i,target]
    item=act(clone,col,ask,mode)
    item['request']=np.where(item['request']>=0,target,-1)
    strict(ctx['z'],item)
    return item


def suite(t,s):
    ctx=prepare(t,s,loader=lookup)
    out=dict(routine=absent(ctx['z']))
    auto=choice(ctx,'auto')[0]
    for k in ('auto','script','specific','prior','former','joint'):
        out[k]=act(ctx,*choice(ctx,k))
    for k in PLANS:
        col,ask=choice(ctx,k)
        out[k]=act(ctx,col,ask)
        for name in EDITS:
            changed=swap(ctx,col,name)
            ideal=k+'_'+name
            trial=read_as(ctx,changed,col,ask)
            out[ideal]=trial
            if name in ('teach','agenda','disproof'):
                paid=trial['request'][0]>=0
                out[ideal+'_auto']=act(ctx,auto,match(ctx,changed,ask,auto))
                out[ideal+'_origin']=act(ctx,col,paid)
                out[ideal+'_force']=read_as(ctx,changed,col,col>=0)
                out[ideal+'_accept']=read_as(ctx,changed,col,ask,'no_decline')
                out[ideal+'_previous']=read_as(ctx,changed,col,ask,'previous')
                out[ideal+'_paired']=read_as(ctx,changed,col,ask,'paired')
    return out


def run(s):
    record=dict(program=sha(Path(__file__)),revision=[sha(task(t,s))for t in TASKS],
              parents=[sha(Path(v.__file__))for v in (value_contracts,value_nooffer)],seed=SEED,
              actions=list(PLANS),edits=list(EDITS),rate=RATES.tolist(),regularization=REG)
    freeze(TRIAL,s,record,suite,restrict=False)
    if s=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    run(p.parse_args().stage)
