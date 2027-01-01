"""Explicit absence of a feasible topic. No fallback to a different question or delegated uncharged search."""
from value_contracts import (np,DEPLOY,TRIAL,ArgumentParser,read,sha,Path,publish,utc,CANDIDATES,
                             freeze,config,choose,apply,same_cost,review_calibration,suite)
from value_trials import mark
from value_response import load,TASKS
from unittest.mock import patch
import value_contracts as core


def has(ctx,key):
    modes=CANDIDATES.get(key,(key,))
    return any(d['mode']in modes for d in ctx['defs'])


def choice(ctx,key):
    if has(ctx,key):return choose(ctx,key)
    assert key in ('new','script','informed','write','specific','technical','catalogue')
    n=len(ctx['z']['ids'])
    return np.full(n,-1,int),np.zeros(n,bool)


def act(ctx,col,ask,mode='normal'):
    return apply(ctx,col,ask&(col>=0),mode)


def match(ctx,col,ask,candidate):
    return same_cost(ctx,col,ask&(candidate>=0),candidate)


def run(s):
    # The original per-task files and their original code checksums are kept intact.
    with patch.multiple(core,choose=choice,apply=act,same_cost=match):
        freeze(TRIAL,s,config(s),suite,restrict=False)
    f=mark(TRIAL,s)
    missing={t:[key for key in core.POLICIES if not has(dict(defs=load(t,s)[2]),key)]for t in TASKS}
    audit=f.parent/'unsupported.json'
    record=dict(program=sha(Path(__file__)),inputs=sha(f),missing=missing)
    if audit.is_file():assert read(audit)==record
    else:publish(audit,record)
    print(missing)
    if s=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEPLOY)
    run(p.parse_args().stage)
