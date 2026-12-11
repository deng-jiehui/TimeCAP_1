"""Lock and score a paired, development-only TimeCAP architecture experiment."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from a0_final_train import FIXED, SOURCE
from a0_final_score import draws, weights
from ablation_stats import DATASETS, SEEDS, RUNS, choose_block, metrics, read, sha, skill, write
from architecture_fusion import ARMS, Fusion, HistoricalEvidence, margin, scores
from harness import jsonl
from scipy.stats import binomtest


METRICS = ('macro_f1', 'kappa', 'balanced_accuracy')
METHODS = tuple(arm for arm in ARMS if arm not in ('a0', 'baseline', 'shuffled_summary'))
SCRIPT = Path(__file__)
MODEL_CODE = SCRIPT.with_name('architecture_fusion.py')
READER = dict(requested_model='deepseek-v4-flash', temperature=0., top_p=1., seed=2026, max_tokens=600)
SEED = 2026
REPS = 5000
STRENGTHS = (.0625, .125, .25, .5, 1.)
READER_WEIGHT = .05  # Frozen project reference from a0_final_score, with the same P4 predictions.
A0_READER = RUNS / 'a0_retrieval_static_20261109_lr-3e4_bs-32_seed-2026'


def positions(ids):
    return np.asarray([int(identifier.rsplit('_', 1)[1]) for identifier in ids])


def reader_cache(paths):
    cache = {}
    versions = set()
    for path in paths:
        for row in jsonl(path):
            key = (row['dataset'], row['sample_id'])
            if key in cache or any(row[k] != v for k, v in READER.items()) or row['prediction'] is None:
                raise ValueError(f'Unmatched predictor response for {key}')
            cache[key] = row['prediction']
            versions.add(row['returned_model'])
    if len(versions) != 1 or not next(iter(versions)):
        raise ValueError(f'Expected a single predictor version, found {versions}')
    return cache, versions.pop()


def grid(arm, baseline):
    if arm == 'dynamic':
        limits = np.quantile(margin(baseline), [.5, .8, 1.])
        return [Fusion(arm, strength, support, float(limit)) for strength in STRENGTHS
                for support in (.25, 0.) for limit in limits]
    return [Fusion(arm, strength) for strength in STRENGTHS]


def calibrate(arm, y, baseline, evidence, classes):
    """Require no loss on the full calibration set or F1 loss in either chronological half."""
    base_pred = baseline.argmax(-1)
    reference = metrics(y, base_pred, classes)
    parts = [idx for idx in np.array_split(np.arange(len(y)), 2) if len(np.unique(y[idx])) == classes]
    half_reference = [metrics(y[idx], base_pred[idx], classes)['macro_f1'] for idx in parts]
    profile = Fusion()
    best = (reference['macro_f1'], reference['kappa'], reference['balanced_accuracy'])
    log = []
    for choice in grid(arm, baseline):
        prediction = choice.correct(baseline, evidence).argmax(-1)
        result = metrics(y, prediction, classes)
        half = [metrics(y[idx], prediction[idx], classes)['macro_f1'] for idx in parts]
        stable = all(a >= b - 1e-12 for a, b in zip(half, half_reference))
        candidate = tuple(result[key] for key in METRICS)
        passes = stable and all(a >= reference[key] - 1e-12 for a, key in zip(candidate, METRICS))
        if passes and candidate > best:
            best, profile = candidate, choice
        log.append(dict(parameters=asdict(choice), metrics=result, chronological_halves_f1=half,
                        changed=int((prediction != base_pred).sum()), passes=passes))
    return profile, log


def preflight(dataset, y, prob, vote, base):
    classes = prob.shape[-1]
    estimates = {name: skill(y, pred, classes, SEED) for name, pred in
                 [('a0', prob.argmax(-1)), ('reader', vote), ('baseline', base.argmax(-1))]}
    # The two clinical tasks have short, overlapping original development windows. The mortality
    # archive also contains windows with observations later than their nominal target week.
    # Keep the archived labels and baseline for seven-task coverage without fitting a clinical policy.
    if dataset.startswith('healthcare'):
        return estimates, 'clinical archive lacks a verified, sufficiently long time split'
    if len(y) < 60 or len(np.unique(y)) != classes:
        return estimates, 'calibration too short or lacks a class'
    if not all(item['kappa'] > 0 and item['kappa_permutation_p'] < .05 for item in estimates.values()):
        return estimates, 'failed fixed-marginal kappa test on calibration'
    return estimates, None


def output_predictions(probabilities, vote, evidence, profiles):
    # Axis 0 contains the three frozen training seeds followed by the probability ensemble.
    prob = np.concatenate([probabilities, probabilities.mean(0, keepdims=True)])
    base = scores(prob, vote, READER_WEIGHT)
    arrays = dict(a0=prob.argmax(-1), baseline=base.argmax(-1))
    for arm, profile in profiles.items():
        arrays[arm] = profile.correct(base, evidence).argmax(-1)
    # Exact call skip rates include the real vote, which must always keep the eager prediction.
    possible = []
    for label in range(prob.shape[-1]):
        alternative = scores(prob, label, READER_WEIGHT)
        possible.append((alternative.argmax(-1), profiles['dynamic'].correct(alternative, evidence).argmax(-1)))
    all_votes = np.asarray(possible)
    for index, arm in enumerate(('baseline', 'dynamic')):
        arrays[f'{arm}_skip'] = np.all(all_votes[:, index] == arrays[arm], axis=0)
    np.testing.assert_array_equal(all_votes[vote, 1, -1, np.arange(len(vote))], arrays['dynamic'][-1])
    return arrays


def lock(args):
    start = time.monotonic()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    if args.reader == 'r1':
        paths = [args.r1_source / f'{split}_responses.jsonl' for split in ('calibration', 'select')]
        metadata = read(args.r1_source / 'protocol.json')
        if Path(metadata['parent']).resolve() != args.source.resolve():
            raise ValueError('The archived R1 predictor must use the same underlying source')
    else:
        paths = [args.source / 'b_baseline_responses.jsonl']
    cache, version = reader_cache(paths)
    config = dict(source=str(args.source.resolve()), split_source=str(args.split_source.resolve()),
                  source_hashes={}, prediction_hashes={}, script=sha(SCRIPT), model_code=sha(MODEL_CODE),
                  reader=dict(**READER, returned_model=version, thinking='disabled',
                              summary='archived DeepSeek summaries with frozen Qwen3-Embedding-0.6B vectors'),
                  reader_arm=args.reader, reader_caches={str(p.resolve()): sha(p) for p in paths},
                  seeds=SEEDS, seed=SEED, k=args.k, reader_weight=READER_WEIGHT, bootstrap=REPS,
                  strengths=STRENGTHS, scope='Historical development replay on previously used validation dates. No official test.',
                  split='Original training bank with one window of embargo. Earlier validation for calibration and later validation for one paired score.',
                  main='Dynamic versus fixed A0 with the same cached reader. Use a calibration-locked profile on eligible tasks. Keep exact baseline elsewhere.',
                  tasks={})
    for ds in DATASETS:
        path = args.source / f'{ds}.npz'
        split_path = args.split_source / ds / 'split.npz'
        votes_path = (args.r1_source / f'{ds}_predictions.npz' if args.reader == 'r1'
                      else args.source / f'{ds}_b_predictions.npz')
        with np.load(path) as bank, np.load(split_path) as split, np.load(votes_path) as votes:
            ids = bank['val_ids']
            np.testing.assert_array_equal(ids, split['val_ids'])
            np.testing.assert_array_equal(ids, votes['val_ids'])
            tr, cal, sel = (split[k] for k in ('train', 'calibration', 'select'))
            np.testing.assert_array_equal(bank['train_ids'][tr], split['train_ids'])
            train_pos = positions(split['train_ids'])
            val_pos = positions(ids)
            windows = bank['val_windows']
            length = windows.shape[1]
            if min(len(tr), len(cal), len(sel)) == 0 or np.any(np.diff(val_pos) <= 0):
                raise ValueError(f'Empty or unordered chronological split: {ds}')
            if train_pos[-1] + length >= val_pos[cal[0]] or val_pos[cal[-1]] + length >= val_pos[sel[0]]:
                raise ValueError(f'Missing embargo: {ds}')
            vote = votes['R1' if args.reader == 'r1' else 'TimeCAP']
            used = np.r_[cal, sel]
            np.testing.assert_array_equal(vote[used], [cache[(ds, str(identifier))] for identifier in ids[used]])
            probs = bank['base'].astype(np.float64)
            np.testing.assert_allclose(probs.sum(-1), 1., atol=1e-6)
            classes = probs.shape[-1]
            if not np.isin(vote[used], np.arange(classes)).all() or not np.isfinite(probs).all() or (probs < 0).any():
                raise ValueError(f'Invalid archived expert output: {ds}')
            y = bank['val_y'][cal]
            p = probs.mean(0)[cal]
            base = scores(p, vote[cal], READER_WEIGHT)
            checks, reason = preflight(ds, y, p, vote[cal], base)
            task = dict(preflight=checks, disabled_reason=reason, classes=classes, train=len(tr),
                        calibration=len(cal), select=len(sel),
                        block=choose_block(y, base.argmax(-1)), files=dict(bank=sha(path), split=sha(split_path)),
                        calibration_range=ids[cal[[0, -1]]].tolist(), select_range=ids[sel[[0, -1]]].tolist())
            # Lock every parameter on earlier observations before computing later-query evidence.
            profiles = {arm: Fusion() for arm in (*METHODS, 'shuffled_summary')}
            evidence = None
            if reason is None:
                summary = bank['val_summary']
                history = HistoricalEvidence(bank['train_windows'][tr], bank['train_summary'][tr], train_pos,
                                             bank['train_y'][tr], classes, k=args.k, seed=SEED,
                                             circular=(4,) if ds.startswith('weather') else ())
                early = history.retrieve(windows[cal], summary[cal], val_pos[cal])
                for arm in METHODS:
                    profiles[arm], task.setdefault('grid', {})[arm] = calibrate(arm, y, base, early, classes)
                fixed = profiles['dual_structure']
                profiles['shuffled_summary'] = Fusion('shuffled_summary', fixed.strength)
                task['profiles'] = {name: asdict(profile) for name, profile in profiles.items()}
                write(out / f'{ds}_policy.json', task)
                evidence = history.retrieve(windows[sel], summary[sel], val_pos[sel], controls=True)
            else:
                task['profiles'] = {name: asdict(profile) for name, profile in profiles.items()}
                write(out / f'{ds}_policy.json', task)
            result = output_predictions(probs[:, sel], vote[sel], evidence, profiles)
            blind = out / f'{ds}_predictions.npz'
            # Case IDs are stored to audit the retrieval and reproduce examples, without query truth.
            retrieved = {f'cases_{view}': bank['train_ids'][tr][idx] for view, idx in evidence.cases.items()} if evidence else {}
            if evidence:
                retrieved['agreement'] = evidence.agreement
            np.savez_compressed(blind, ids=ids[sel], indices=sel, reader=vote[sel], **result, **retrieved)
        config['prediction_hashes'][ds] = sha(blind)
        config['source_hashes'][ds] = task['files']['bank']
        config['tasks'][ds] = sha(out / f'{ds}_policy.json')
        print(ds, reason or asdict(profiles['dynamic']), flush=True)
    config['seconds'] = time.monotonic() - start
    write(out / 'lock.json', config)


def csv_file(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_record(deltas, corrected, harmful):
    return dict(metrics={name: dict(delta=float(values[0]), ci95=np.quantile(values[1:], [.025, .975]).tolist())
                         for name, values in deltas.items()}, corrected=corrected, harmful=harmful,
                exact_mcnemar_p=float(binomtest(corrected, corrected + harmful).pvalue) if corrected + harmful else 1.)


def evaluate(out):
    start = time.monotonic()
    config = read(out / 'lock.json')
    if config['script'] != sha(SCRIPT) or config['model_code'] != sha(MODEL_CODE):
        raise ValueError('The frozen experiment code has changed')
    source = Path(config['source'])
    policies = {}
    for ds in DATASETS:
        paths = {source / f'{ds}.npz': config['source_hashes'][ds],
                 out / f'{ds}_predictions.npz': config['prediction_hashes'][ds],
                 out / f'{ds}_policy.json': config['tasks'][ds]}
        if any(sha(path) != digest for path, digest in paths.items()):
            raise ValueError(f'Frozen experiment inputs have changed: {ds}')
        policies[ds] = read(out / f'{ds}_policy.json')
    dst = out / 'evaluation'
    dst.mkdir(exist_ok=False)
    by_task, boot, absolute, rows, cost = {}, {}, [], [], {}
    pairs = [(arm, 'baseline') for arm in ARMS if arm != 'baseline']
    pairs += [('dual_structure', 'dual_shape'), ('dual_structure', 'shuffled_summary'), ('dynamic', 'dual_structure')]
    rng = np.random.default_rng(SEED)
    shared = {}
    for ds in DATASETS:
        task = policies[ds]
        classes = task['classes']
        with np.load(source / f'{ds}.npz') as bank, np.load(out / f'{ds}_predictions.npz') as blind:
            index, ids = blind['indices'], blind['ids']
            np.testing.assert_array_equal(ids, bank['val_ids'][index])
            y = bank['val_y'][index]
            domain = ds.split('_', 1)[0]
            group = (domain, tuple(positions(ids))) if domain != 'healthcare' else (ds,)
            block = max(policies[d]['block'] for d in DATASETS if d.startswith(domain)) if domain != 'healthcare' else task['block']
            if group not in shared:
                shared[group] = weights(len(y), block, rng, REPS)
            boot[ds] = dict(block=block, differences={})
            curves = {}
            for arm in ARMS:
                prediction = blind[arm]
                for seed, values in zip((*SEEDS, 'ensemble'), prediction):
                    m = metrics(y, values, classes)
                    absolute.append(dict(dataset=ds, seed=seed, method=arm, n=len(y), **{key: m[key] for key in METRICS}))
                curves[arm] = draws(y, prediction[-1], classes, shared[group])
            cost[ds] = {arm: int(blind[f'{arm}_skip'][-1].sum()) for arm in ('baseline', 'dynamic')}
            by_task[ds] = {}
            for a, b in pairs:
                name = f'{a}-{b}'
                d = {key: curves[a][key] - curves[b][key] for key in METRICS}
                better, earlier = blind[a][-1] == y, blind[b][-1] == y
                correct, spoiled = int((better & ~earlier).sum()), int((earlier & ~better).sum())
                boot[ds]['differences'][name] = (d, correct, spoiled)
                by_task[ds][name] = paired_record(d, correct, spoiled)
            pred = {a: blind[a][-1] for a in ARMS}
            rows.extend(dict(dataset=ds, sample_id=sid, truth=int(y[i]), **{a: int(pred[a][i]) for a in ARMS})
                        for i, sid in enumerate(ids))
    equal = {}
    for a, b in pairs:
        name = f'{a}-{b}'
        tasks = [v['differences'][name] for v in boot.values()]
        diff = {key: np.mean([v[0][key] for v in tasks], axis=0) for key in METRICS}
        equal[name] = paired_record(diff, sum(v[1] for v in tasks), sum(v[2] for v in tasks))
    aggregate = []
    for arm in ARMS:
        summary = [np.mean([[row[k] for k in METRICS] for row in absolute if row['method'] == arm and row['seed'] == seed], axis=0)
                   for seed in (*SEEDS, 'ensemble')]
        item = dict(method=arm)
        for i, name in enumerate(METRICS):
            item[name] = summary[-1][i]
            item[name + '_seed_mean'] = np.mean([s[i] for s in summary[:len(SEEDS)]])
            item[name + '_seed_std'] = np.std([s[i] for s in summary[:len(SEEDS)]], ddof=1)
        aggregate.append(item)
    csv_file(dst / 'metrics.csv', absolute)
    csv_file(dst / 'predictions.csv', rows)
    csv_file(dst / 'aggregate.csv', aggregate)
    write(dst / 'paired.json', dict(by_dataset=by_task, seven_equal=equal,
          blocks={ds: v['block'] for ds, v in boot.items()}, reps=REPS,
          note='Exact McNemar on paired correctness. Its p value does not account for temporal dependence. Bootstrap shares blocks within matching weather and finance timelines.'))
    write(dst / 'audit.json', dict(seconds=time.monotonic() - start, rows=len(rows), official_test_used=False,
          lock_sha256=sha(out / 'lock.json'), new_reader_calls=0, exact_call_skips=cost,
          primary_point_no_decline=all(v['dynamic-baseline']['metrics'][k]['delta'] >= -1e-12 for v in by_task.values() for k in METRICS),
          primary_ci_no_decline=all(v['dynamic-baseline']['metrics'][k]['ci95'][0] >= -1e-12 for v in by_task.values() for k in METRICS)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    stages = p.add_subparsers(dest='stage', required=True)
    prepare = stages.add_parser('lock')
    prepare.add_argument('--source', type=Path, default=SOURCE)
    prepare.add_argument('--split-source', type=Path, default=FIXED)
    prepare.add_argument('--reader', choices=('p4', 'r1'), default='r1')
    prepare.add_argument('--r1-source', type=Path, default=A0_READER)
    prepare.add_argument('--k', type=int, default=8)
    for sub in (prepare, stages.add_parser('score')):
        sub.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == 'lock':
            lock(args)
        else:
            evaluate(args.output)


if __name__ == '__main__':
    main()
