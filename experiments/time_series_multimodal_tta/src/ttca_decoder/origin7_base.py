"""One k=5 TimeCAP reference batch shared by all arms. No solver or expert routing here."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import monotonic
import numpy as np
from origin7_data import PRE, ORDER, S, gd, limits, metadata, labels, source
from bound_data import SRC, PRIOR
from bound_screen import diagnose, finance_prior
from paper_api import PARAM, URL, Client
from paper_readers import jobs
from paper_skill import GRID
from paper_evidence import align, load
from paper_decode import original
from guard_decode import majority
from replay_votes import collect

PRIMARY = ['full-base','a-base','b-base','full-a','full-b']
EXTRA = ['full-no_language','full-no_zfp','full-numeric','full-direct','full-raw','full-no_amount']
CODE = ['origin7_data','origin7_base','paper_api','paper_local','paper_evidence','paper_bert',
        'ground_baseline','bound_screen','paper_skill','paper_decode','replay_votes','paper_readers']


def imports():
    return {s:gd.sha(gd.HERE/(s+'.py')) for s in CODE}


def prompts(out):
    tic = monotonic()
    root = out/'votes'/'cache'
    root.mkdir(exist_ok=True, parents=True)
    assert not (out/'registration.json').exists() and not list((out/'votes').glob('*.npz'))
    keys = set()
    meta = {}
    for ds in ORDER:
        ids, payload, hashes, dep = jobs(out,ds,'bert','votes')
        with np.load(out/'encoder'/(ds+'.npz')) as f:
            a,c,b = limits(len(f['ids']))
            np.testing.assert_array_equal(f['ids'][c:],ids[c-a:])
            prompts = hashes[1:,c-a:]
            assert prompts.shape==(3,len(f['ids'])-c)
        unique = set(prompts.ravel())
        assert not keys.intersection(unique)
        keys.update(unique)
        used = 0
        for key in sorted(unique):
            for path in (PRE/'votes',PRIOR/'votes', SRC/'votes', SRC/'bert_run'/'votes'):
                p = path/'cache'/(key+'.json')
                if not p.exists():
                    continue
                rec = gd.read(p)
                assert rec['sha256']==key and rec['returned']==PARAM['model']
                dest = root/p.name
                if not dest.exists():
                    metadata(dest,rec)
                assert gd.read(dest)==rec
                used += 1
                break
        meta[ds] = dict(**dep,n=prompts.size,unique=len(unique),reused=used,
                        ordered=sha256(''.join(prompts.ravel()).encode()).hexdigest(),
                        characters=sum(sum(len(m['content']) for m in payload[h]['messages']) for h in unique))
        print(ds,prompts.size,len(unique),used,flush=True)
    reuse = sum(v['reused'] for v in meta.values())
    reg = dict(scope='Original seven only, training-prefix historical validation. Old held-out samples excluded.',
        split=gd.sha(out/'split.json'), codes=imports(), seed=2026, seeds=list(S),
        api=dict(model=PARAM, url=URL, n=len(keys), reused=reuse, new=len(keys)-reuse, queries=meta,
                 purpose='Only k=5 on newly trained neighbors, no external summary or planning calls. '
                         'Reuse one greedy reply per unique exact prompt, no method-dependent generation.'),
        preflight='Before intervention. Kappa>0, one-sided fixed-margin permutation p<.05, '
                  'at least 31 calibration rows, all classes. Require P4 and default TimeCAP for '
                  'multimodal tuning. Others only negative controls. Report trends on all 7. '
                  'Use no outcome feedback from terminal rows.',
        base='Unmodified BERT encoder, logits + k=5 DeepSeek vote. Original weight on the grid '
             'only for eligible anchors, .5 otherwise. Freeze once before implementing interventions.',
        grid=GRID, primary=PRIMARY, controls=EXTRA,
        hypothesis=dict(a='Convert external releases into evidence for the target interval, including '
                          'pre-issued local forecast prose only for the three weather tasks, net market '
                          'moves after the local close and observation vs release time for proxies.',
                       b='Predict in original units relative to the event boundary, account for residual scale '
                          'and condition updates on numerical evidence. No compulsory final language vote.',
                       base='Standard TimeCAP with matched DeepSeek summaries, encoder, retrieval and model.',
                       full='Joint model. Preserve all adverse and zero results. Also remove all language and '
                            'add the end vote back. Compare direct numerical and same-information baselines.'),
        inference='Shared dates within domain, circular paired time blocks selected from calibration, '
                  '20,000 draws. F1 on fixed label set, kappa and balanced accuracy. Simultaneous '
                  'Bonferroni CIs on 5 primary comparisons plus Holm centered two-sided bootstrap p. '
                  'Separate family of equal-information/text controls. Exact McNemar on seed-majority '
                  'correctness, per task and pooled. Show no-harm at 0 point and 1-sided seven-task '
                  'simultaneous bounds separately. No claim of success from small controls.',
        training='Fit on first 60% only. No held-out selection, no cross-fitting. '
                 'Model and conditional decision parameters fixed before final evaluation.',
        seconds=monotonic()-tic)
    metadata(out/'registration.json',reg)
    print('Exact prompts',len(keys),'cached',reuse,flush=True)


def check(out):
    r=gd.read(out/'registration.json')
    assert r['split']==gd.sha(out/'split.json') and r['api']['model']==PARAM and r['api']['url']==URL
    assert r['codes']==imports() and r['seeds']==list(S)
    return r


def predict(out,workers):
    reg=check(out)
    client=Client(out/'votes')
    for ds in ORDER:
        assert gd.sha(out/'bert'/(ds+'.npz'))==reg['api']['queries'][ds]['encoder']
        collect(out,ds,workers,client)


def anchor(out,ds,cal=True):
    reg=check(out)
    meta=reg['api']['queries'][ds]
    path=out/'bert'/(ds+'.npz')
    file=out/'votes'/path.name
    info=gd.read(path.with_suffix('.json'))
    receipt=gd.read(file.with_suffix('.json'))
    assert gd.sha(path)==meta['encoder']==receipt['source']
    assert gd.sha(file)==receipt['sha256'] and receipt['params']==PARAM and receipt['endpoint']==URL
    assert info['input_sha256']==gd.sha(out/'encoder'/path.name)==gd.read(out/'split.json')['tasks'][ds]['input_sha256']
    with np.load(path) as z, np.load(file) as v:
        n=len(z['ids'])
        a,c,b=limits(n)
        np.testing.assert_array_equal(z['seeds'],S)
        np.testing.assert_array_equal(z['ids'][c:],v['ids'])
        np.testing.assert_array_equal(z['test'],np.arange(c,n))
        assert (z['refs']<a).all() and (z['refs']>=0).all()
        assert sha256(''.join(v['hashes'].ravel()).encode()).hexdigest()==meta['ordered']
        end=b if cal else n
        return z['logits'][:,c-a:end-a],v['p4'][:,:end-c],labels(ds,b)[c:b]


def numerical(d, e):
    if d.group=='healthcare':
        return (e.p>0).astype(int)
    if d.group=='weather':
        # Direct forecast from previous 18Z issuance or 12Z if unavailable.
        return (e.events[:,3]>=50).astype(int)
    return finance_prior(d,100*np.log1p(e.p/100)).argmax(1)


def skill(out):
    tic = monotonic()
    reg=check(out)
    report={}
    blocks={}
    for ds in ORDER:
        d=load(out,ds)
        a,c,b=limits(len(d.ids))
        logits,votes,y=anchor(out,ds)
        v=np.eye(d.k)[votes]
        with np.load(out/'votes'/(ds+'.npz')) as r:
            for key,idx in zip(r['hashes'].flat,r['p4'].flat,strict=True):
                receipt=gd.read(out/'votes'/'cache'/(key+'.json'))
                assert receipt['returned']==PARAM['model'] and receipt['sha256']==key
                assert receipt['answer']=='ABC'[idx]
        d.x, d.dates, d.ids=d.x[:b],d.dates[:b],d.ids[:b]
        ext=align(d,source(ds))
        hard={'p4':majority(votes,d.k),'base_half':majority((logits+v).argmax(2),d.k),
              'encoder':majority(logits.argmax(2),d.k),'numeric':numerical(d,ext)[c:]}
        stats={k:diagnose(y,h,d.k) for k,h in hard.items()}
        eligible=bool(all(stats[k]['informative'] for k in ['p4','base_half']) and len(set(y))==d.k)
        result,selection=original(y,logits,v,eligible)
        stats['base']=diagnose(y,majority(result,d.k),d.k)
        report[ds]=dict(stats=stats,eligible=eligible,selection=selection,
                        predictions=gd.sha(out/'votes'/(ds+'.npz')))
        blocks[d.group]=max(blocks.get(d.group,1),*[x['block'] for x in stats.values()])
        for k in ('p4','base_half','numeric','base'):
            m=stats[k]
            print(ds,k,m['n'],round(m['kappa'],4),round(m['balanced_accuracy'],4),
                  round(m['kappa_permutation_p'],4),eligible,flush=True)
    metadata(out/'preflight.json',dict(tasks=report,blocks=blocks,registration=gd.sha(out/'registration.json'),
             seed=reg['seed'],seconds=monotonic()-tic))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,default=6,choices=range(1,9))
    p.add_argument('step',choices=['prompts','predict','skill'])
    a=p.parse_args()
    if a.step=='predict':
        predict(a.out,a.workers)
    else:
        {'prompts':prompts,'skill':skill}[a.step](a.out)
