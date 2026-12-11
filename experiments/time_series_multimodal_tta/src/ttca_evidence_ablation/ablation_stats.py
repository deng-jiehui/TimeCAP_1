"""Shared metrics and deterministic temporal statistics; no data loading."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

DATASETS = ('finance_sp500', 'finance_nikkei', 'weather_ny', 'weather_sf',
            'weather_hs', 'healthcare_positive', 'healthcare_mortality')
SEEDS = (2022, 2024, 2026)
ROOT = Path(__file__).resolve().parents[4]
SRC = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'experiments/time_series_multimodal_tta/runs_timecap_ttca'
CANONICAL = RUNS / 'best_encoder_deepseek_v1/patch_daily_freq_d64_h4_l1_lr-3e4_bs-32_ep-30/canonical_backbone_manifest.json'
MANIFEST = RUNS / 'ttca_original_split_protocol/original_train_val_test_single_val_v1/split_manifest.json'
EMBEDDINGS = ROOT / 'experiments/time_series_multimodal_tta/data/timecap/deepseek_qwen3_summary_embeddings_record_aligned_v1.npz'
SUMMARY_ROOT = ROOT / 'experiments/time_series_multimodal_tta/runs_timecap_deepseek_summaries/original-seven_deepseek-v4-flash_temp-0.7_seed-2022'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def read(path):
    return json.loads(Path(path).read_text())


def metrics(y, pred, classes):
    cm = np.bincount(np.asarray(y)*classes+np.asarray(pred), minlength=classes**2).reshape(classes, classes)
    tp = cm.diagonal().astype(float)
    actual, predicted = cm.sum(1), cm.sum(0)
    f1 = np.divide(2*tp, actual+predicted, out=np.zeros(classes), where=actual+predicted>0)
    recall = np.divide(tp, actual, out=np.zeros(classes), where=actual>0)
    n = cm.sum()
    acc = tp.sum()/n
    chance = (actual*predicted).sum()/n**2
    return dict(macro_f1=float(f1.mean()), kappa=float((acc-chance)/(1-chance)) if chance<1 else 0.,
                balanced_accuracy=float(recall[actual>0].mean()), accuracy=float(acc), n=int(n),
                support=actual.tolist(), confusion=cm.tolist())


def skill(y, pred, classes, seed, reps=10000):
    rng = np.random.default_rng(seed)
    observed = metrics(y, pred, classes)
    # With fixed margins, kappa is monotone in the number of correct predictions.
    correct = int(np.sum(y == pred))
    exceed = sum(int(np.sum(y == rng.permutation(pred))) >= correct for _ in range(reps))
    return {**observed, 'permutation_reps': reps, 'kappa_permutation_p': (exceed+1)/(reps+1)}


def choose_block(y, predictions):
    """Calibration-only autocorrelation rule, capped at a quarter of calibration size."""
    residual = (np.asarray(y) != predictions).astype(float)
    cap = max(1, min(20, len(y)//4))
    if residual.std() == 0:
        return 1
    for lag in range(1, cap+1):
        a, b = residual[:-lag], residual[lag:]
        if min(a.std(), b.std()) == 0 or abs(np.corrcoef(a, b)[0, 1]) < 1/np.sqrt(len(y)):
            return lag
    return cap


def block_indices(n, length, rng):
    length = min(length, n)
    starts = rng.integers(0, n-length+1, size=int(np.ceil(n/length)))
    return (starts[:, None]+np.arange(length)).ravel()[:n]


def paired(arrays, blocks, seed, reps=5000):
    """Paired temporal uncertainty for one fixed prediction per sample (ensemble)."""
    rng = np.random.default_rng(seed)
    names = ('macro_f1', 'kappa', 'balanced_accuracy')
    draws = np.zeros((reps, 3))
    point = np.zeros(3)
    corrected = harmful = 0
    for ds, (y, base, cand, classes) in arrays.items():
        bm, cm = metrics(y, base, classes), metrics(y, cand, classes)
        point += np.array([cm[k]-bm[k] for k in names])/len(arrays)
        corrected += int(np.sum((base != y)&(cand == y)))
        harmful += int(np.sum((base == y)&(cand != y)))
        for rep in range(reps):
            ix = block_indices(len(y), blocks[ds], rng)
            bm, cm = metrics(y[ix], base[ix], classes), metrics(y[ix], cand[ix], classes)
            draws[rep] += np.array([cm[k]-bm[k] for k in names])/len(arrays)
    p = binomtest(corrected, corrected+harmful, .5).pvalue if corrected+harmful else 1.
    return dict(metrics={k: {'delta': float(point[j]), 'ci95': np.quantile(draws[:, j], [.025, .975]).tolist()}
                         for j, k in enumerate(names)}, corrected=corrected, harmful=harmful,
                mcnemar_exact_p=float(p), bootstrap_reps=reps, block_lengths={d:blocks[d] for d in arrays},
                note='McNemar is conventional exact binomial, not adjusted for temporal dependence; bootstrap is paired in time.')


def mean_metrics(rows):
    return {k:float(np.mean([r[k] for r in rows])) for k in ('macro_f1','kappa','balanced_accuracy','accuracy')}
