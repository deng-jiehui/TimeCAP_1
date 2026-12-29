"""Constrained offline actions. Gaining access to an optional second source requires a new decision."""
import copy
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import os
from paper_common import (Path, TASKS, PHYSICAL, DEFAULT, MT, H, seed_all, sha, read, stamp, write, table,
                          np, monotonic)
from paper_train import JOBS, RAW
from paper_release import prepared
from density import Quotes, Rules
from memory import Settings, Value
from acquire import Ranker, interact
from trial import policies

RULES=Rules()
V1=Settings()
PURPOSE={
    'weather_ny':'next day rain in New York',
    'weather_sf':'next day rain in San Francisco',
    'weather_hs':'next day rain in Houston',
    'finance_sp500':'next S&P 500 index return, below -1%, within +/-1%, or above 1%',
    'finance_nikkei':'next Nikkei index return, below -1%, within +/-1%, or above 1%',
    'healthcare_mortality':'whether next week mortality from pneumonia and influenza exceeds 7.84%',
    'healthcare_positive':'whether next week influenza positivity exceeds 6.26%'
}
MAIN=('active','value','unguided')
VERSION='posterior'
LEGACY='legacy'
GROUPS=('public','local')


class Blank:
    """Replace ONLY the first retrieval's observed values in the decision loop."""
    def __init__(self,tool):
        self.support=tool.support

    def open(self,rows):
        return np.zeros((len(rows),self.support.shape[1]))


def concealed(state):
    c=copy.copy(state)
    c.live=copy.copy(c.live)
    c.live.tools=[Blank(v) for v in c.live.tools]
    c.live.cache={}
    return c


def restrict(d):
    # Remove MOS products with a conservative lag but no dissemination receipt.
    if d.group!='weather':
        return tuple(range(len(d.names))),d
    subset=(2,3,4)
    s=copy.copy(d)
    s.names=[d.names[i] for i in subset]
    s.tools=[d.tools[i] for i in subset]
    return subset,s


def one(d,ranker,version):
    clock=monotonic()
    d=copy.copy(d)
    cfg=V1 if version==LEGACY else RULES
    if version==VERSION:
        d.task=PURPOSE[d.ds]
    value=Value(d,cfg) if version==LEGACY else Quotes(d,cfg)
    record=dict(task=d.ds,purpose=d.task,ids=d.ids[d.c:],dates=d.dates[d.c:],names=d.names,
                fixed=value.fixed,config=asdict(cfg),paths={},trace={},costs={})
    def issue(tag,z,controller,mode,remap=None):
        n=ranker.tokens
        now=monotonic()
        plans,trace=interact(z,controller,ranker,mode)
        if remap is not None:
            plans=[tuple(remap[i] for i in a) for a in plans]
        record['paths'][tag]=plans
        record['trace'][tag]=trace
        record['costs'][tag]=dict(seconds=monotonic()-now,tokens=ranker.tokens-n,
                                  requests=2*len(plans) if mode!='value' else 0,reads=sum(map(len,plans)))
    for mode in MAIN:
        issue(mode,d,value,mode)
    if version==VERSION:
        # The ranking model sees a typical first return. Prediction still gets real selected values.
        issue('blind_second',d,concealed(value),'active')
        for x,y in zip(record['paths']['active'],record['paths']['blind_second']):
            assert x[0]==y[0]
        if d.group=='weather':
            ix,r=restrict(d)
            record['restricted_names']=r.names
            issue('verified',r,Quotes(r,cfg),'active',ix)
        else:
            record['paths']['verified']=record['paths']['active']
        record['expected_gain']={str(k):v for k,v in value.prices.items()}
    record['seconds']=monotonic()-clock
    return record


def planfile(out,group,version,t):
    return out/'plans'/group/version/(t+'.json')


def sequences(d,record):
    prior=dict(record,paths={k:record['paths'][k] for k in MAIN})
    seq=policies(d,prior)
    for key in ('verified','blind_second'):
        if key in record['paths']:
            seq[key]=[tuple(v) for v in record['paths'][key]]
    return seq


def summary(t,group,version,record):
    paths={k:[tuple(v) for v in x] for k,x in record['paths'].items()}
    a=paths['active']
    def different(tag):
        return sum(x!=y for x,y in zip(a,paths[tag])) if tag in paths else None
    return dict(task=t,group=group,version=version,n=len(a),firsts=len(set(x[0] for x in a)),
                paths=len(set(a)),counts=sorted(Counter(a).items()),fixed=record['fixed'],
                one=sum(len(x)==1 for x in a),reads=sum(map(len,a)),all=len(record['names'])*len(a),
                second_changed=different('blind_second'),unguided_changed=different('unguided'),
                value_changed=different('value'),first_diff=sum(x[0]!=record['fixed'][0] for x in a),
                seconds=record['seconds'],active_tokens=record['costs']['active']['tokens'])


def run(a):
    from paper_lock import verify_design
    design=verify_design(a.out)
    assert design['batch']==a.batch
    assert PHYSICAL=={0:2,1:3,2:0,3:1}
    os.environ['CUDA_VISIBLE_DEVICES']=str(PHYSICAL[a.physical])
    seed_all()
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Require the prefix diagnostics for every reader before any new tool selection.
    diag=read(a.out/'reader_preflight.json')
    assert all(diag['diagnostics'].values())
    ranker=Ranker(a.physical,a.batch)
    start=monotonic()
    folder=a.out/'plans'
    folder.mkdir(exist_ok=True)
    params=dict(design=sha(a.out/'design.json'),check=sha(a.out/'reader_preflight.json'),
                agent=ranker.meta)
    config=folder/'model.json'
    if not config.exists():
        write(config,params)
    assert read(config)==params
    times=[]
    records={}
    for group in GROUPS:
        public=group=='public'
        for t in (JOBS if public else TASKS):
            d=prepared(t,a.out,public)
            for version in (VERSION,LEGACY):
                f=planfile(a.out,group,version,t)
                if not f.exists():
                    entry=one(d,ranker,version)
                    entry.update(time=stamp(),params=sha(config),public=public)
                    write(f,entry)
                v=read(f)
                assert v['params']==sha(config)
                assert v['config']==asdict(RULES if version==VERSION else V1)
                np.testing.assert_array_equal(v['dates'],d.dates[d.c:])
                sequences(d,v)
                row=summary(t,group,version,v)
                times.append(row)
                records[str(f.relative_to(folder))]=sha(f)
                print(group,version,t,row['n'],row['reads'],round(v['seconds'],1),flush=True)
    table(folder/'access.csv',times)
    write(folder/'complete.json',dict(time=stamp(),files=records,access=sha(folder/'access.csv'),
          agent=sha(config),total_seconds=monotonic()-start,remote_calls=0))


def load_paths(d,out,group,version):
    folder=out/'plans'
    t=RAW if d.native else d.ds
    f=planfile(out,group,version,t)
    rec=read(folder/'complete.json')
    assert rec['files'][str(f.relative_to(folder))]==sha(f)
    v=read(f)
    assert v['params']==rec['agent']==sha(folder/'model.json')
    return sequences(d,v)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--physical',type=int,choices=PHYSICAL,default=1)
    p.add_argument('--batch',type=int,default=12)
    run(p.parse_args())
