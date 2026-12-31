"""Explain reward signs and directional majority changes from existing records. No target access."""
from collections import Counter
from pathlib import Path
import numpy as np
from replay_data import OUT, TASKS, SPEC, FROZEN, read, sha, publish, table, ArgumentParser, SETUP
from replay_plan import INIT, ALT, MAIN, BASE
from replay_read import file
from replay_feedback import CREDIT
from replay_predict import STRENGTH
from replay_score import DONE, FINAL
from query_effects import frozen, REPORT
from query_report import records
from check_base import vote


def training_cost():
    history = read(CREDIT)
    answers = read(file('fit'))
    assert history['spec']['returned'] == sha(OUT / 'search/fit/returned.json')
    alphas = sorted({g['alpha']['shared'] for g in read(STRENGTH)['groups'].values()})
    assert all(w > 0 for w in alphas)
    prior = {}
    for task in TASKS:
        path = OUT / 'baseline/fit' / (task + '.npz')
        assert read(SETUP)['files']['fit/'+task] == sha(path)
        with np.load(path, allow_pickle=False) as saved:
            prior.update(zip(saved['ids'],saved['p'].transpose(1,0,2),strict=True))
    counts = Counter()
    for r, keys in zip(history['cases'], answers['rows'], strict=True):
        assert r['id'] == keys['id']
        if not r['direction']:
            continue
        p = prior[r['id']]
        curvature = []
        for tag in (INIT, ALT):
            q = np.asarray(answers['raw'][keys['keys'][tag]['body']])[:-1]
            direction = q-p*q.sum()
            curvature.append(np.mean(np.sum(direction**2, axis=-1)))
        reward = np.array([r['first'], r['second']])
        for w in alphas:
            delta = .5*(w*w*np.asarray(curvature)-w*reward)
            if max(reward) < 0:
                assert min(delta) > 0
            for group in (r['task'], 'all'):
                counts[group,w,'trained'] += 1
                counts[group,w,'negative'] += int(max(reward)<0)
                counts[group,w,'both_hurt'] += int(min(delta)>0)
                counts[group,w,'preferred_hurts'] += int(delta[int(r['direction']<0)]>0)
                counts[group,w,'rank_changed'] += int(np.sign(delta[1]-delta[0]) != r['direction'])
    for task in (*TASKS,'all'):
        for w in alphas:
            yield dict(task=task, weight=w, **{k:counts[task,w,k] for k in
                       ('trained','negative','both_hurt','preferred_hurts','rank_changed')})


def direction_counts():
    # Use only previously published correct/incorrect transition flags, never reconstruct labels.
    trace = {(r['task'],r['id']): r for r in records(FINAL,'trace') if r['left']==MAIN and r['right']==BASE}
    assert len(trace) == read(DONE)['positions']
    for task in TASKS:
        ids, bank = frozen(task)
        labels = SPEC[task]['classes']
        old, new = [vote(bank[a]['pred'],len(labels)) for a in (BASE,MAIN)]
        count = Counter()
        for uid, a, b in zip(ids,old,new,strict=True):
            r = trace[task,uid]
            assert int(r['vote_change']) == (a!=b)
            if a == b:
                continue
            count[a,b,'total'] += 1
            for k in ('fix','harm'):
                count[a,b,k] += int(r[k])
        for a, old_name in enumerate(labels):
            for b, new_name in enumerate(labels):
                if a == b:
                    continue
                yield dict(task=task, before=old_name, after=new_name, changes=count[a,b,'total'],
                           fixes=count[a,b,'fix'], harms=count[a,b,'harm'])


def run():
    saved = read(DONE)
    assert saved['training_only'] and not saved['original_test_accessed']
    assert saved['outputs']['trace.csv'] == sha(FINAL/'trace.csv')
    assert saved['calibration'] == sha(STRENGTH)
    assert saved['freeze'] == sha(FROZEN)
    assert read(REPORT/'verified.json')['credit'] == sha(CREDIT)
    assert read(CREDIT)['spec']['read'] == sha(file('fit'))
    files = {'cost.csv':list(training_cost()), 'directions.csv':list(direction_counts())}
    hashes = {k:table(REPORT/k,v) for k,v in files.items()}
    publish(REPORT/'feedback_review.json', dict(code=sha(Path(__file__)), scores=sha(DONE), files=hashes,
              training=sha(CREDIT), targets_read=False))
    print(files['cost.csv'][-1])


if __name__ == '__main__':
    ArgumentParser().parse_args()
    run()
