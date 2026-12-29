"""Open the historical evaluation prefix once, after the seven-way prediction lock."""
import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import softmax
from ground_data import DS, SEEDS, HERE, load, manifest, prefix_label, read, write, sha
from ground_lock import check
from ground_score import evaluate


def decisions(data):
    pred, primary = {}, {}
    for key, scores in data.items():
        if key in ('ids','dates'):
            continue
        pred[key] = scores.argmax(axis=2)
        primary[key] = softmax(scores.astype('float64'),axis=2).mean(0).argmax(1)
    return pred,primary


def holm(result, primary):
    pooled = result['pairs']['pooled']
    order = sorted(('-'.join(p) for p in primary),key=lambda k:pooled[k]['mcnemar']['primary']['p'])
    last = 0.
    for j,k in enumerate(order):
        rec = pooled[k]['mcnemar']['primary']
        last = max(last,min(1.,rec['p']*(len(order)-j)))
        rec['holm_p'] = last


def sensitivity(rows, primary, valid, blocks, plan):
    """Use the same locked predictions and observations. No estimates are refitted."""
    contrasts = [tuple(p) for p in plan['primary']]
    arms = sorted({k for pair in contrasts for k in pair})
    out = {}
    for name in ('six','matched','missing_mortality'):
        tasks, main = {}, {}
        for ds,d in rows.items():
            mortality = ds=='healthcare_mortality'
            if (name=='six' and mortality) or (name=='missing_mortality' and not mortality):
                continue
            idx = ~valid[ds] if name=='missing_mortality' else valid[ds]
            tasks[ds] = dict(n_classes=d['n_classes'],group=d['group'],dates=d['dates'][idx],
                          y=d['y'][idx],pred={a:d['pred'][a][:,idx] for a in arms})
            main[ds] = {a:primary[ds][a][idx] for a in arms}
        out[name] = evaluate(tasks,contrasts,blocks,reps=plan['bootstrap'],seed=plan['day_boot_seed'],
                             seeds=SEEDS,primary=main)
    return out


def score(out):
    start = monotonic()
    lock = read(out/'lock.json')
    assert lock['scoring']==sha(__file__) and lock['paired']==sha(HERE/'ground_score.py')
    for p,digest in lock['files'].items():
        assert sha(out/p)==digest
    check(out)
    audits = read(out/'audits/done.json')
    for ds in DS:
        assert sha(out/'audits'/(ds+'.json'))==audits['files'][ds+'.json']
    archive = read(out/'archive_audit.json')
    assert archive['by_split']['hold']['verified']==sum(
        read(out/'blind'/(ds+'.json'))['valid_text'] for ds in DS)
    assert archive['settings']['model']=='deepseek-v4-flash'
    trace = read(out/'trace/summary.json')
    for ds in DS:
        assert trace['tasks'][ds]['file']==sha(out/'trace'/(ds+'.jsonl.gz'))
    plan = read(out/'plan.json')
    pairs = list(dict.fromkeys(tuple(p) for p in plan['primary']+plan['diagnostic']))
    results = out/'scoring'
    assert not results.exists(), 'Use the existing report. Do not re-open outcomes.'
    rows, primary, valid = {},{},{}
    for ds in DS:
        d = load(ds)
        assert manifest(d)==read(out/'base'/ds/'split.json')
        with np.load(out/'blind'/(ds+'.npz')) as z:
            assert np.array_equal(z['ids'],d.ids[d.hold])
            assert np.array_equal(z['dates'],d.dates[d.hold])
            pred,main = decisions(dict(z))
        assert all(k in pred for pair in pairs for k in pair)
        assert all(x.shape==(len(SEEDS),len(d.hold)) for x in pred.values())
        rows[ds] = dict(pred=pred,dates=d.dates[d.hold],group=d.group,n_classes=d.k)
        primary[ds] = main
        valid[ds] = d.valid[d.hold]
        if ds!='healthcare_mortality':
            assert valid[ds].all()
        else:
            assert min(valid[ds].sum(),(~valid[ds]).sum())>=lock['blocks'][d.group]
    results.mkdir()
    write(results/'started.json',dict(lock=sha(out/'lock.json'),code=sha(__file__),
        archive=sha(out/'archive_audit.json'),audits=sha(out/'audits/done.json'),
        trace=sha(out/'trace/summary.json'),recovery=sha(out/'recovery.json')))
    for ds in DS:
        split = read(out/'base'/ds/'split.json')['splits']
        idx = np.array(split['hold']['indices'])
        y = prefix_label(ds,int(idx[-1])+1)[idx]
        assert len(y)==len(idx) and np.isin(y,range(rows[ds]['n_classes'])).all()
        rows[ds]['y'] = y
        np.savez_compressed(results/f'{ds}.npz',ids=split['hold']['ids'],y=y,valid_text=valid[ds],
                            **{'primary_'+k:v for k,v in primary[ds].items()})
    res = evaluate(rows,pairs,lock['blocks'],reps=plan['bootstrap'],seed=plan['day_boot_seed'],
                   seeds=SEEDS,primary=primary)
    holm(res,plan['primary'])
    write(results/'sensitivity.json',sensitivity(rows,primary,valid,lock['blocks'],plan))
    res['seconds'] = monotonic()-start
    write(results/'results.json',res)
    write(results/'receipt.json',{p.name:sha(p) for p in results.iterdir() if p.is_file()})
    for pair in plan['primary']:
        key = '-'.join(pair)
        point = res['pairs']['equal7'][key]['f1']
        print(key,round(point['mean']*100,3),np.round(np.array(point['ci'])*100,3),
              res['pairs']['pooled'][key]['mcnemar']['primary'],flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',required=True,type=Path)
    score(ap.parse_args().out)

