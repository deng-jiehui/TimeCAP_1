"""Data contracts shared by the author-cohort replay. No endpoint-label access."""
from pathlib import Path
from time import monotonic
import hashlib
import numpy as np
from protocol import TASKS, RUNS, SEEDS, GPU, BASE, read, write, sha, seed_all, stamp, table

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
DATA = ROOT / 'dataset'
H = RUNS / 'timecap_origin7_history1782_zfp_emb06_d64_lr-1e4_bs16_s2022-26'
V = RUNS / 'timecap_origin7_zfp_emb06_d64_lr-1e4_bs16_s2022-26/validation_881'
NATIVE = RUNS / 'timecap_agent_original_k5_k32_s2022-26/encoder'
DEFAULT = RUNS / 'timecap_paper_active7_d64_lr-1e4_bs16_k5_h64_b2_s2022-26'
GT = (2022, 2024, 2026, 2023, 2025)  # First three aligned with archived training states.
MT, TP = TASKS[-2:]
F1 = dict(zip(TASKS, [.676, .632, .614, .398, .428, .947, .962]))
ROC = dict(zip(TASKS, [.745, .676, .675, .546, .640, 1., .995]))
SIZES = dict(zip(TASKS, [376, 376, 376, 247, 247, 75, 85]))
PHYSICAL = {0: 2, 1: 3, 2: 0, 3: 1}
assert GPU == PHYSICAL and sum(SIZES.values()) == 1782


def bundle(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        np.savez_compressed(f, **data)
    return sha(path)


def digest(x):
    a = np.ascontiguousarray(x)
    assert not a.dtype.hasobject
    return hashlib.sha256((str(a.dtype)+str(a.shape)).encode()+a.tobytes()).hexdigest()


def vote(pred, k):
    return (np.eye(k)[pred].sum(axis=0) + .1*np.eye(k)[pred[0]]).argmax(-1)


def history(t, prefix=False):
    root = V if prefix else H
    path = root/'encoder'/(t+'.npz')
    assert sha(path) == read(root/'preflight.json')['tasks'][t]['sha256']
    return np.load(path, allow_pickle=False)


def raw(t):
    # Do not request the validation-label field from the legacy archive.
    path = NATIVE/(t+'.npz')
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k] for k in ('x','ids','dates','train_y','tr','val','test')}


def fpath(t, uid, pred=False):
    group, key = t.split('_')
    assert uid.startswith(t+'_')
    i = uid[len(t)+1:]
    assert i.isdigit()
    if pred:
        filename = f'{key}_k5_{i}_ref' if group == 'weather' else f'k5_{i}_{key}_ref'
    else:
        filename = dict(weather=f'{key}_{i}', finance=i, healthcare=f'{i}_{key}')[group]
    return DATA/group/('gpt_predict_in-context' if pred else 'gpt_summary')/(filename+'.txt')


def aligned(t, ids, dates, x):
    """Pair author release and clean series by target date AND historical sequence."""
    d = raw(t)
    by_day = {day:i for i,day in enumerate(d['dates'])}
    assert len(by_day) == len(d['dates'])
    ix = np.array([by_day[day] for day in dates])
    ok = (d['x'][ix] == x).all((1, 2))
    if t != MT:
        assert ok.all() and np.array_equal(d['ids'][ix], ids)
    return d['ids'][ix], ok


def summaries(t, released, match):
    docs = []
    placeholder = '[No temporally aligned historical summary available.]'
    for uid, ok in zip(released, match):
        docs.append(fpath(t, uid).read_text(encoding='utf-8').strip() if ok else placeholder)
    assert len(docs)==len(released) and all(docs)
    return np.array(docs)


def preflight(out):
    import ground_data as gd
    seed_all()
    start = monotonic()
    meta = read(H/'preflight.json')
    assert meta['model']==BASE and tuple(meta['seeds']) == SEEDS
    rows = []
    for t in TASKS:
        with history(t, True) as v, history(t) as d:
            y = v['valid_y']
            n, k = len(y), d['logits'].shape[-1]
            for key in ('ids', 'dates', 'x', 'texts', 'train_y'):
                np.testing.assert_array_equal(v[key], d[key][:len(v[key])])
            for key in ('logits','votes','refs'):
                np.testing.assert_array_equal(v[key], d[key][:,:n])
            assert np.isin(v['refs'], v['tr']).all()
            assert len(d['test'])==SIZES[t] and d['dates'][len(v['ids'])-1] < d['dates'][d['test'][0]]
            r = (.5*(v['logits'].astype(float)+np.eye(k)[v['votes']])).argmax(-1)
            diag = gd.skill(y, vote(r,k), k, 2026, 10000)
            use = n>30 and (np.unique(y).size==k) and diag['kappa_permutation_p']<.05
            rows.append(dict(task=t, **diag, role='informative' if use else 'negative control',
                             start=v['dates'][-n],end=v['dates'][-1],sha256=sha(V/'encoder'/(t+'.npz'))))
            print(t, n, *[round(diag[key],5) for key in ('kappa','balanced_accuracy','kappa_permutation_p')],
                  rows[-1]['role'],flush=True)
    assert sum(r['n'] for r in rows)==881
    out.mkdir(exist_ok=True,parents=True)
    table(out/'preflight.csv',rows)
    write(out/'preflight.json',dict(time=stamp(), tasks=rows, seconds=monotonic()-start,
          permutation_seed=2026, seeds=SEEDS, params=BASE, weight=.5, blocks=meta['blocks'],
          history=sha(H/'preflight.json'),prefix=sha(V/'preflight.json'),test_labels_read=False,
          author_reference=dict(f1=F1,auroc=ROC,source='https://arxiv.org/pdf/2502.11418#page=6')))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEFAULT)
    preflight(parser.parse_args().out)
