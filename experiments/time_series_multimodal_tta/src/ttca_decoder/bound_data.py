"""Early, disjoint historical replay. No original validation or test outcomes."""
import argparse
from pathlib import Path
import random
from types import SimpleNamespace
import numpy as np
from ground_reader import metadata, publish
from replay_prepare import split
from unify_data import _encoder, train_labels, gd, SRC, RUNS, CLEAN

PRIOR = RUNS/'timecap_replay_bert_d64_lr-1e4_bs-16_k5_s2022-26'
EVENT = RUNS/'timecap_eventcap_d32_lr-1e3_bs-64_ep10_k5_s2022-26'
EXTRA = 13


def labels(ds, n):
    """Prefix-limited supervision. The missing early weeks exist in the first old history."""
    if ds != gd.MORT:
        return train_labels(ds,n)
    with np.load(_encoder(ds)) as z:
        early=z['x'][0,-EXTRA:,3]
    assert n>EXTRA
    return np.r_[(early>7.84).astype(int),train_labels(ds,n-EXTRA)]


def calendar_prefix(data):
    """The first released positions were season sorted. Recover 13 earlier complete windows."""
    raw,days=gd.mortality()
    end=20+EXTRA
    raw=raw[:end]
    days=days[:end]
    x=raw[:,1:].astype(float)
    np.testing.assert_array_equal(x[EXTRA:].astype('float32'),data['x'][0])
    assert np.datetime64(days[-1])+7==np.datetime64(data['dates'][0])
    file=EVENT/'texts/healthcare_mortality.json'
    assert gd.sha(file)==gd.read(EVENT/'vectors'/file.name)['inputs']
    records=gd.read(file)['rows'][:EXTRA]
    assert [r['date'] for r in records]==list(days[20:])
    for i,r in enumerate(records):
        assert (r['start'],r['end'],r['ready'])==(i,i+19,i+20)
        assert r['history'] and r['id']==gd.MORT+'_'+r['date'].replace('-','')
        if r['source']<0:
            rec=gd.read(EVENT/'summaries/cache'/(r['repair_key']+'.json'))
            assert rec['text'].strip()==r['history'].strip()
            for f,p,t,v in x[i:i+20]:
                assert f"{f:g}, {p:g}, {t:g}, {v:.3f}" in rec['prompt']
    prefix=dict(x=np.stack([x[i:i+20] for i in range(EXTRA)]).astype('float32'),
                ids=np.array([r['id'] for r in records]), dates=days[20:],
                texts=np.array([r['history'].strip() for r in records]))
    return {k:np.concatenate([prefix[k],data[k]]) for k in data}


def prepare(out):
    random.seed(2026)
    np.random.seed(2026)
    dest=out/'encoder'
    dest.mkdir(parents=True,exist_ok=False)
    plan=dict(seed=2026,training_seeds=list(gd.SEEDS),
       population='All original training dates strictly before the old last-third replay, '
                  'including 13 earlier calendar-repaired mortality windows with existing summaries.',
       scope='New development split. Not an untouched prospective benchmark. Other old studies used these dates.',
       split='60/20/20 chronological. Middle fifth split at its midpoint into BERT early stopping '
             'and calibration. paper_bert.test stores unlabeled calibration and final rows.',
       target='equal7 macro F1 >= 0.70 and no task-level decrease vs original, agent, prior joint separately',
       methods=['original TimeCAP','TimeCAP + prior evidence Agent','TimeCAP + new decoder','both'],
       family='full vs original, agent, decoder; family-wise 95% block intervals. Interaction separately.',
       bases='Same BERT scores and 5-example DeepSeek responses per training seed. No repeated generation.',
       tasks={})
    for ds in gd.DS:
        source=_encoder(ds)
        with np.load(source) as z:
            n=2*len(z['tr'])//3
            np.testing.assert_array_equal(z['tr'][:n],np.arange(n))
            old_start=str(z['dates'][n])
            d={k:z[k][:n] for k in ('ids','x','texts','dates')}
        if ds==gd.MORT:
            d=calendar_prefix(d)
        n=len(d['ids'])
        a,c,b=split(n)
        day=d['dates']
        assert (day[1:]>day[:-1]).all() and day[-1]<old_start
        assert len(set(d['ids']))==n and all(t.strip() and t!=gd.MISSING for t in d['texts'])
        assert day[-1]<gd.read(PRIOR/'split.json')['tasks'][ds]['windows']['cal'][1]
        y=labels(ds,c)
        if ds.startswith('healthcare'):
            np.testing.assert_array_equal(y,d['x'][1:c+1,-1,3]>(7.84 if ds==gd.MORT else 6.26))
        p=dest/(ds+'.npz')
        publish(p,lambda f:np.savez_compressed(f,**d,tr=np.arange(a),val=np.arange(a,c),
               test=np.arange(c,n),cal=np.arange(c,b),holdout=np.arange(b,n),
               train_y=y[:a],val_y=y[a:]))
        windows={k:[r-l,str(day[l]),str(day[r-1])] for k,l,r in (
            ('train',0,a),('stop',a,c),('cal',c,b),('holdout',b,n))}
        plan['tasks'][ds]=dict(windows=windows,first_excluded=old_start,
                               input_sha256=gd.sha(p),source_sha256=gd.sha(source))
        print(ds,windows,flush=True)
    metadata(out/'split.json',plan)


def history(out,ds,limit=None):
    """No labels, no published test or select loader. Limit raw input rows for diagnostics."""
    with np.load(out/'encoder'/(ds+'.npz')) as z:
        n=limit if limit is not None else len(z['ids'])
        d=SimpleNamespace(ds=ds,group=ds.split('_')[0],tr=z['tr'],
                          k=3 if ds.startswith('finance') else 2,ids=z['ids'][:n],
                          x=z['x'][:n].astype(float),dates=z['dates'][:n])
    assert len(d.ids)==n and (d.dates[1:]>d.dates[:-1]).all()
    return d


def source(ds):
    """Use the task-only first response. All originally requested streams are retained."""
    from paper_evidence import sources
    from paper_agent import prompt
    folder=SRC/'agent'
    records=sources(folder,ds)
    first=gd.read(folder/ds/'round0.json')
    assert first['messages'][0]['content']==prompt(ds)
    assert first['choice']['requests']==[r for r,_ in records]
    assert not first['choice']['keep'] and len(first['messages'])==2
    assert first['request']['temperature']==0 and first['request']['seed']==2026
    return folder


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    prepare(p.parse_args().out)
