"""Data boundary and run receipts. The only label exposed to a predictor is training y."""
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import json
import os
import random
import sys
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2]
RUNS = BENCH / "runs_timecap_ttca"
DEV = RUNS / "timecap_origin7_zfp_emb06_d64_lr-1e4_bs16_s2022-26" / "validation_881"
DEV_LOCK = "049ebd04a50b30b8dbea9ff36f379bec5978a062e65b16fb920ba24381aa3e65"
CACHE = Path("/disk/dengjiehui/.cache/timecap-research")
CK = CACHE / "TabICL-v2/tabicl-classifier-v2-20260212.ckpt"
EMB = BENCH / "models/Qwen3-Embedding-0.6B"
LM = CACHE / "Qwen2.5-7B-Instruct/a09a35458c702b33eeacc393d103063234e8bc28"
PHYSICAL_TO_LOGICAL = {0: 2, 1: 3, 2: 0, 3: 1}
SEEDS = (2022, 2024, 2026)
WINDOW = 64
N_ESTIMATORS = 4
SEARCHES = 2
DECODE = dict(temperature=0, top_p=1., seed=2026, max_new_tokens=48)
QUESTIONS = json.loads((HERE / "questions.json").read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def load(path):
    return Path(path).read_text(encoding='utf-8-sig')


def read(path):
    return json.loads(load(path))


def publish(path, value):
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    with path.open('x', encoding='utf8') as f:
        f.write(data)


def bundle(path, **values):
    assert all(not np.asarray(x).dtype.hasobject for x in values.values())
    with path.open('xb') as f:
        np.savez_compressed(f, **values)
    return sha(path)


def table(path, rows):
    with path.open('x', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return sha(path)


def receipt(start):
    return dict(utc=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic() - start)


def device(physical):
    if 'torch' in sys.modules:
        raise RuntimeError('Set physical GPU once, before importing torch')
    if physical is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(PHYSICAL_TO_LOGICAL[physical])
    else:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(DECODE['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    if physical is None:
        return 'cpu'
    assert torch.cuda.device_count() == 1
    print('physical', physical, 'logical', PHYSICAL_TO_LOGICAL[physical], torch.cuda.get_device_name(0), flush=True)
    return 'cuda:0'  # exactly one visible logical device


def seed():
    np.random.seed(2026)
    random.seed(2026)


@dataclass(frozen=True)
class Dataset:
    question: str
    classes: tuple
    ids: np.ndarray
    dates: np.ndarray
    cutoff: np.ndarray
    x: np.ndarray
    texts: np.ndarray
    vectors: np.ndarray
    y: np.ndarray

    @property
    def m(self):
        return len(self.y)

    @property
    def k(self):
        return len(self.classes)

    @property
    def n(self):
        return len(self.ids) - self.m


def cutoffs(spec, dates):
    days = pd.to_datetime(dates)
    if spec['previous']:
        # The initial date has no previously recorded session. Exclude external records there.
        days = days.insert(0, pd.Timestamp('1970-01-02'))[:-1]
    local = (days + pd.Timedelta(hours=spec['hour'])).tz_localize(spec['clock'])
    issued = local.tz_convert('UTC') - pd.Timedelta(hours=spec['embargo_hours'])
    assert issued.is_monotonic_increasing and not issued.has_duplicates
    return issued.asi8 // 10**9


def dataset(spec):
    key = spec['file']
    record = DEV / 'preflight.json'
    assert sha(record) == DEV_LOCK
    task = read(record)['tasks'][key]
    enc = DEV / 'encoder' / (key + '.npz')
    emb = DEV / 'vectors' / (key + '_history.npz')
    recipe = read(emb.with_suffix('.json'))
    assert sha(enc) == task['sha256'] == recipe['input']
    assert sha(emb) == recipe['output'] and recipe['model'] == EMB.name
    with np.load(enc, allow_pickle=False) as a, np.load(emb, allow_pickle=False) as b:
        ids, dates, tr = a['ids'], a['dates'], a['tr']
        np.testing.assert_array_equal(dates, b['dates'])
        np.testing.assert_array_equal(ids, b['ids'])
        np.testing.assert_array_equal(tr, np.arange(task['n_train']))
        assert (dates[1:] > dates[:-1]).all() and dates[-1] < task['excluded_from']
        assert dates[len(tr)] == task['first'] and dates[-1] == task['last']
        assert len(dates) == len(tr) + task['n_validation'] == len(set(ids))
        d = Dataset(spec['question'], tuple(spec['classes']), ids, dates, cutoffs(spec, dates),
                    a['x'].astype(float), a['texts'], b['vector'], a['train_y'].astype(int))
    assert d.m == len(tr) and np.array_equal(np.unique(d.y), np.arange(d.k))
    return d
