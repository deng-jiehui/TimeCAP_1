"""Repeated development within original train only. No interface for the paper or locked tail."""
import sys
from pathlib import Path
from time import monotonic
from argparse import ArgumentParser
from functools import lru_cache
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fcntl import flock, LOCK_EX, LOCK_NB
import json
import os
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/'event_evolve7'))
import news_entry
news_entry.required(news_entry.source_check())
from delta_config import OUT as LEGACY, HISTORY, TASKS, SPEC, SEED, SEEDS, ROOT, sha, utc, read, publish, digest
from delta_config import save_npz, time_indices, matrix, split, receipt, WINDOWS
from batch_decision import Engine
from check_base import vote, stats
from scores import permutation, table
from audit_fit import prefix
from inputs import LIMIT, REVISION, clean
from inference import hardware, Model
from events import SYSTEM

OUT = ROOT/'timecap_event_replay7_qwen35_9b_lora_r8_lr2e4_b2_tok48_s2022-26'
CACHE = Path('/disk/dengjiehui/.cache/timecap-research/replay_v1')
SETUP = OUT/'baseline/complete.json'
BASE = OUT/'baseline'
PARTS = ('fit','calibrate','replay')
COUNTS = dict(fit=631,calibrate=643,replay=1067)
FROZEN = OUT/'frozen.json'
DAY = 86400
HOUR = 3600


def stamp(ts):
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime('%a %Y-%m-%d %H:%M UTC')


def ready(path, spec):
    if not path.is_file():
        return False
    assert read(path)['spec'] == spec, str(path)
    return True


def indices(t, part):
    assert t in TASKS and part in PARTS
    if part=='replay':
        with receipt('cal',t) as z:
            return np.arange(len(z['ids']))
    return time_indices(t, 'learn' if part=='fit' else 'check')


def data_file(t,part):
    assert t in TASKS and part in PARTS
    return BASE/part/(t+'.npz')


@lru_cache(None)
def data(t,part):
    path=data_file(t,part)
    assert read(SETUP)['files'][part+'/'+t]==sha(path)
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def each(part):
    assert part in PARTS
    for t in TASKS:
        for i in range(len(data(t,part)['ids'])):
            yield t,i


def policy_truth(t, part):
    """Read exactly the permitted training prefix. The final replay has its own sealed reader."""
    assert part in ('fit','calibrate')
    path=WINDOWS/'encoder'/(t+'.npz')
    assert sha(path)==read(WINDOWS/'preflight.json')['tasks'][t]['sha256']
    ix=indices(t,part)
    a,b,n=split(t)
    upper=a+int(ix[-1])+1
    assert upper==(b-1 if part=='fit' else n)
    with receipt('policy',t) as f:
        np.testing.assert_array_equal(prefix(path,'ids',upper).ravel()[a+ix],f['ids'][ix])
    return prefix(path,'train_y',upper).ravel()[a+ix].astype(int)


def prepare(t, part):
    key='cal' if part=='replay' else 'policy'
    ix=indices(t,part)
    z=matrix(key,t,'background')
    info=read(LEGACY/key/'background'/(t+'.json'))
    assert z['arms'][0]=='semantic' and z['seeds'].tolist()==list(SEEDS)
    with receipt(key,t) as f:
        p=z['p'][0][:,ix].copy()
        for tag in ('ids','dates','times'):
            np.testing.assert_array_equal(f[tag],z[tag])
        src={k:f[k][ix] for k in ('ids','dates','times','summary')}
        times=src['times']
        if key=='policy':
            end=f['reveal'][ix]-1
        else:
            # Only a schedule, not the next observation. Use the known regular horizon at the boundary.
            end=np.r_[times[1:],times[-1]+int(np.median(np.diff(times)))]
            if SPEC[t]['calendar']=='C1':
                # Some archive cutoffs precede the nominal target by a full day. Do not move a cutoff,
                # merge IDs or collapse the forecast horizon when consecutive rows have the same cutoff.
                start=src['dates'].astype('datetime64[D]').astype(np.int64)*DAY
                assert set(start-times)<={0, DAY}
                end=start+DAY
            np.testing.assert_array_equal(p,f['semantic'])
    assert np.all(times<end) and np.all(np.diff(times)>=0) and np.all(np.diff(end)>0)
    assert np.isfinite(p).all() and p.min()>=0
    np.testing.assert_allclose(p.sum(-1),1,rtol=0,atol=1e-9)
    warm=z['warm'] if part!='calibrate' else z['p'][0][:,time_indices(t,'learn')].mean(0)[-64:]
    yhat=Engine(warm,p).decide(p[None])[0]
    src.update(p=p,end=end,warm=warm,fields=np.array(info['fields']),pred=yhat)
    return src


@lru_cache(None)
def check():
    note=read(SETUP)
    assert note['code']==sha(Path(__file__)) and note['counts']==COUNTS
    assert note['screen']==sha(BASE/'preflight.csv')
    return note


def preflight():
    if SETUP.exists():
        print(check()['qualify'])
        print((BASE/'preflight.csv').read_text())
        return
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    started=monotonic()
    files,rows,qualify={},[],[]
    previous=read(LEGACY/'screen.json')
    assert previous['file']==sha(LEGACY/'screen.csv')
    totals=Counter()
    for t in TASKS:
        last=0
        seen=set()
        for part in PARTS:
            z=prepare(t,part)
            assert z['times'][0]>last
            assert not seen.intersection(z['ids'])
            seen.update(z['ids'])
            last=z['end'][-1]+1
            totals[part]+=len(z['ids'])
            files[part+'/'+t]=save_npz(data_file(t,part),**z)
            if part!='fit':
                continue
            y=policy_truth(t,part)
            k=len(SPEC[t]['classes'])
            pred=vote(z['pred'],k)
            p=z['p'].mean(0)
            f,kappa,ba,acc,auc=stats(y,pred[None],p[None])[0]
            skill=permutation(y,pred,k)
            ok=skill['role']=='informative' and kappa>0 and len(y)>30
            # New screen is earlier than both calibration and replay. Former screen is diagnostic only.
            if ok:
                qualify.append(t)
            rows.append(dict(task=t,n=len(y),first=z['dates'][0],last=z['dates'][-1],macro_f1=f,
                 kappa=kappa,balanced_accuracy=ba,auc=auc,**skill,qualify=bool(ok),
                 previous_screen=t in previous['eligible']))
            print(t,len(y),round(kappa,4),round(ba,4),round(skill['permutation_p'],5),ok,flush=True)
    assert dict(totals)==COUNTS
    screen=table(BASE/'preflight.csv',rows)
    publish(SETUP,dict(code=sha(Path(__file__)),files=files,screen=screen,counts=dict(totals),qualify=qualify,
       prior=previous['eligible'],seconds=monotonic()-started,seed=SEED,seeds=SEEDS,utc=utc(),
       protocol='Original train 60/20/20, final fifth and paper labels inaccessible. Nested 60/20/20 inside '
       'first 60%. Fit 631, embargo seven, calibrate 643, repeated historical comparison 1067. '
       'Keep early screening independent of calibration. No selection on negative controls.'))
    print(check()['counts'])


if __name__=='__main__':
    ArgumentParser().parse_args()
    preflight()
