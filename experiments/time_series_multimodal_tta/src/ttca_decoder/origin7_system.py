"""TimeCAP reference + two toggles. Diagnostics never determine terminal predictions."""
import torch
import numpy as np
from types import SimpleNamespace
from time import monotonic
from origin7_inputs import gd
from origin7_market import weekly,transform
from origin7_exposure import weather,evidence
from origin7_law import reference,solve,RIDGE
from origin7_utility import exact,mean_counts
from origin7_controls import raw_features,classifier,old_inputs,prior

MAIN=('base','a','b','full')
CHECKS=('no_language','no_zfp','no_amount','numeric','direct','raw',
        'a_rule','no_summary','no_issued_words','no_taf','mos_only','stale','gap',
        'plus_vote','plain','exact','mean','gradient','no_shrink','unconstrained',
        'labels_only','rank_prior','domain','previous','numeric_rule','direct_rule',
        'raw_a','base_rule','encoder','reader')
METHODS=MAIN+CHECKS


def choice(d):
    # Only the pre-registered dual-skill calibration task used the parameter grid.
    # Never use the identity of a terminal sample to route it. Negative controls
    # receive one fixed rule. A source with no temporal lead cannot cast a vote.
    if d.eligible and d.group=='finance' and d.delayed:
        return dict(ridge=64.,mode='no_late',decision='map',calibrated=True)
    return dict(ridge=RIDGE,mode='no_late',decision='exact',calibrated=False)


def context(d):
    f=raw_features(d)
    archive=old_inputs(d)
    keep={}
    if d.group=='weather':
        for mode in ['main','raw','no_language','no_zfp','no_amount','no_taf','mos_only','stale']:
            keep[mode]=evidence(d,mode)
    return f,archive,keep


def scalar_state(solution):
    row={'fit':solution.scalar}
    if solution.text_weights is not None:
        row['text_coef']=solution.text_weights
    return row


def compute(d,block,idx,ctx):
    tic=monotonic()
    f,arch,keep=ctx
    cfg=choice(d)
    seed=gd.SEEDS[idx]
    c=d.c
    covered=bool(d.group=='weather' or (d.group=='finance' and d.delayed))
    probs={}
    overrides={}
    state={}
    aliases={}
    cache={}
    def field(mode):
        if d.group=='weather':
            tag=mode if mode!='gap' else 'main'
        elif d.group=='healthcare' or not d.delayed:
            tag='empty'
        elif mode in ('raw','stale','empty','gap'):
            tag=mode
        else:
            tag=cfg['mode']
        if tag not in cache:
            if d.group=='weather':
                a=weather(d,tag,seed,keep.get(tag))
            elif d.group=='healthcare':
                a=weekly(d)
            else:
                a=transform(d,tag)
            cache[tag]=reference(d,a)
        return cache[tag]
    def decode(name,laws,**kwargs):
        pars=dict(ridge=cfg['ridge'],**kwargs)
        sol=solve(d,laws,seed,block,**pars)
        state[name]=scalar_state(sol)
        probs[name]=sol.p[c:]
        return sol
    def link(name,old):
        if name==old:return
        aliases[name]=old
        probs[name]=probs[old]
    x=field('main')
    primary=decode('full',x)
    if covered:
        decode('b',field('empty'))
    else:
        link('b','full')
    # The A-only reader uses the release projection if there is a new
    # measurement, otherwise falls back to the matched original TimeCAP.
    probs['base']=d.base[idx].softmax(-1)
    probs['a']=x.p[c:] if covered else probs['base']
    probs['raw_a']=field('raw').p[c:] if covered else probs['base']
    for name in ('raw','no_zfp','no_amount','no_taf','stale','gap','mos_only'):
        v=field(name)
        if v is x:
            link(name,'full')
        else:
            decode(name,v)
    probs['no_summary']=primary.numeric[c:]
    u=field('no_language')
    if u is x:
        link('no_issued_words','full')
        link('no_language','no_summary')
    else:
        allt=decode('no_issued_words',u)
        probs['no_language']=allt.numeric[c:]
    decode('no_shrink',x,shrink=False)
    decode('unconstrained',x,remove=False,shrink=False)
    if d.group!='weather':
        decode('labels_only',x,by_class=True)
    else:
        link('labels_only','full')
    decode('rank_prior',x,marginal=True,text=False)
    probs['plus_vote']=(probs['full'].clamp_min(1.e-14).log()+
              torch.nn.functional.one_hot(d.llm[idx],d.k)).softmax(-1)
    probs['reader']=torch.nn.functional.one_hot(d.llm[idx],d.k).double()
    probs['encoder']=d.logits[idx].softmax(-1)
    for name,v in f.items():
        p,state[name]=classifier(d,v,seed)
        probs[name]=p[c:]
    probs['previous'],overrides['previous'],state['previous']=prior(d,arch,seed)
    for name,ref in [('a_rule','a'),('base_rule','base'),('numeric_rule','numeric'),
                    ('direct_rule','direct'),('plain','full'),('exact','full'),
                    ('mean','full'),('gradient','full')]:
        link(name,ref)
    assert set(probs)==set(METHODS)
    overrides['base']=d.baseline[idx]
    overrides['encoder']=d.logits[idx].argmax(-1)
    overrides['reader']=d.llm[idx]
    return probs,overrides,dict(models=state,aliases=aliases,seed=seed,cfg=cfg,
                 issue_covered=covered,seconds=monotonic()-tic)


def select(d,probs,overrides):
    pol=choice(d)['decision']
    names=list(METHODS)
    p=torch.stack([probs[key] for key in names])  # arms x seeds x time x class
    assert torch.isfinite(p).all() and p.min()>=0.
    torch.testing.assert_close(p.sum(-1),torch.ones_like(p[...,0]),rtol=0.,atol=2.e-7)
    scores=exact(p)
    q=probs['full']
    overrides.update(mean=mean_counts(q),gradient=mean_counts(q,True))
    plain=('a','raw_a','plain','domain','numeric','direct')
    out={}
    for j,name in enumerate(names):
        if name in overrides:
            a=overrides[name]
        elif name=='exact' or (pol=='exact' and name not in plain):
            a=scores[j]
        else:
            a=p[j].argmax(-1)
        assert a.shape==(len(gd.SEEDS),d.n-d.c)
        out[name]=a
    if d.group=='healthcare' or (d.group=='finance' and not d.delayed):
        torch.testing.assert_close(out['a'],out['base'])
        torch.testing.assert_close(out['full'],out['b'])
    return out


def forward(d,block):
    tic=monotonic()
    ctx=context(d)
    results=[compute(d,block,i,ctx) for i in range(len(gd.SEEDS))]
    def combine(j):
        return {k:torch.stack([v[j][k] for v in results]) for k in results[0][j]}
    probs=combine(0)
    out=select(d,probs,combine(1))
    forecasts={k:v.cpu().numpy() for k,v in out.items()}
    p={k:v.cpu().numpy() for k,v in probs.items()}
    info=dict(runs=[r[2] for r in results],seconds=monotonic()-tic)
    return forecasts,p,info
