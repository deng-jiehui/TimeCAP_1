"""Historical development only. The score command is the only reader of target labels."""
from pathlib import Path
from time import monotonic
from datetime import datetime, timezone
from zipfile import ZipFile
import argparse, csv, hashlib, json, os, random
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2]/'runs_timecap_ttca'
SOURCE = RUNS/'timecap_origin7_zfp_emb06_d64_lr-1e4_bs16_s2022-26'
CACHE = RUNS/'timecap_evid7_train534_k5_df5_d64_lr-1e4_bs16_s2022-26'/'dev'
LAW = RUNS/'timecap_revision7_bert_d64_lr-1e4_bs16_k5_s2022-26'/'dev/tracks/clock/haz4_q21_df5_c0.1_h64_it160_s2022-26'
EARLY = RUNS/'timecap_recovery7_q25b7_d64_lr-1e4_bs16_k5_s2022-26'/'preflight/deepseek.csv'
SEEDS = (2022, 2024, 2026)
TASKS = ('weather_ny','weather_sf','weather_hs','finance_sp500','finance_nikkei',
         'healthcare_mortality','healthcare_positive')
GPU = {0:2, 1:3, 2:0, 3:1}  # Physical -> CUDA index, before masking.
DEFAULT = RUNS/'timecap_active7_mem64_budget2_alpha30_k5_s2022-26'
LM = Path('/disk/dengjiehui/.cache/timecap-research/Qwen2.5-1.5B-Instruct/989aa7980e4cf806f80c7fef2b1adb7bc71aa306')
BASE = dict(model='deepseek-flash', temperature=0, top_p=1, seed=2026, max_tokens=1, thinking={'type':'disabled'})
BLOCKS = dict(weather=3,finance=2,healthcare=2)  # Pre-existing rv_scores.BASE_BLOCKS, fixed before this study.


def seed_all(seed=2026):
    random.seed(seed)
    np.random.seed(seed)


def sha(f):
    with Path(f).open('rb') as h:
        return hashlib.file_digest(h, 'sha256').hexdigest()


def read(f):
    return json.loads(f.read_text())


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(f, data):
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open('x') as h:
        json.dump(data, h, ensure_ascii=False, indent=2, allow_nan=False, default=lambda v: v.tolist())


def table(f, rows):
    with f.open('x', encoding='utf-8-sig', newline='') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def prefix(file, key, n):
    with ZipFile(file) as z, z.open(key+'.npy') as f:
        assert np.lib.format.read_magic(f) == (1,0)
        shape, order, typ = np.lib.format.read_array_header_1_0(f)
        assert not order and not typ.hasobject and 0 < n <= shape[0]
        count = int(n*np.prod(shape[1:]))
        return np.frombuffer(f.read(count*typ.itemsize), dtype=typ, count=count).reshape(n,*shape[1:]).copy()


def paths(t):
    name = t+'.npz'
    return dict(encoder=SOURCE/'encoder'/name, base=CACHE/'base'/name, external=CACHE/'features'/name,
                q=LAW/'full'/name, votes=SOURCE/'votes'/name, bert=SOURCE/'bert'/name,
                text=SOURCE/'vectors'/(t+'_history.npz'))


def preflight(out):
    tic = monotonic()
    seed_all()
    out.mkdir(parents=True, exist_ok=False)
    split=read(SOURCE/'split.json')
    earlier = {r['ds']:r for r in csv.DictReader(EARLY.open(encoding='utf-8-sig'))
               if r['stage']=='bench' and r['method']=='timecap'}
    rows, tasks = [], {}
    for t in TASKS:
        p=paths(t)
        rec=split['tasks'][t]
        w=rec['windows']
        total=sum(v[0] for v in w.values())
        m=3*total//5
        c=m+w['stop'][0]
        n=4*total//5
        assert m==w['train'][0] and n-c==w['cal'][0] and w['cal'][-1]<w['holdout'][1]
        ids=prefix(p['encoder'],'ids', n)
        dates=prefix(p['encoder'],'dates', n)
        assert len(set(ids))==n and (dates[1:]>dates[:-1]).all()
        assert [dates[c], dates[-1]] == w['cal'][1:]
        sig={k:sha(v) for k,v in p.items()}
        assert sig['encoder']==rec['input_sha256']
        b,e,v,z=[read(p[k].with_suffix('.json')) for k in ('base','external','votes','text')]
        assert sig['base']==b['sha256'] and sig['external']==e['sha256']
        assert sig['encoder']==e['source']==b['source']==z['input'] and sig['text']==z['output']
        assert z['model']=='Qwen3-Embedding-0.6B' and z['seed']==2026
        assert v['params']==BASE and v['source']==sig['bert'] and v['sha256']==sig['votes']
        assert not read(p['bert'].with_suffix('.json'))['test_labels_read']
        panel='cities' if t.startswith('weather') else t
        assert sig['q']==read(LAW/(panel+'.json'))['full']['tasks'][t]['sha']
        for key in ('base','external','q'):
            np.testing.assert_array_equal(prefix(p[key],'ids',n),ids)
            np.testing.assert_array_equal(prefix(p[key],'dates',n),dates)
        with np.load(p['base']) as a:
            assert a['refs'].shape==(3,n-c,5) and a['refs'].max()<m and a['refs'].min()>=0
            r=(a['logits']+np.eye(a['logits'].shape[-1])[a['vote']]).argmax(-1)
            np.testing.assert_array_equal(r,a['label_timecap'])
        for group,s in (('earlier341', earlier[t]), ('historical429',b['stats']['timecap'])):
            row=dict(panel=group,task=t,n=int(s['n']),kappa=float(s['kappa']),
                     ba=float(s['balanced_accuracy']),p=float(s['kappa_permutation_p']),permutations=10000)
            row['signal']=row['n']>30 and row['kappa']>0 and row['p']<.05
            rows.append(row)
        print(t,n-c,*(round(row[k],4) for k in ('kappa','ba','p')),row['signal'],flush=True)
        tasks[t]=dict(m=m,c=c,n=n,total=total,windows=w,hashes=sig,
                      ids=hashlib.sha256('\n'.join(ids[c:]).encode()).hexdigest())
    assert sum(v['n']-v['c'] for v in tasks.values())==429
    table(out/'preflight.csv',rows)
    write(out/'preflight.json',dict(tasks=tasks,time=stamp(),seconds=monotonic()-tic,reader=BASE,
           seeds=SEEDS,split_seed=2026,permutation='Archived 10000 fixed-margin permutations of majority decisions',
           earlier=sha(EARLY),screen=sha(out/'preflight.csv'),code=sha(__file__),
           scope='Prior training-time ordinary calibration only. No hyperparameter or method search on either panel. '
                 'Not a fresh confirmatory sample. No evaluation of old holdouts, select or official test.',
           blocks=BLOCKS,block_source='rv_scores.py, pre-existing and unchanged'))


def verify(out):
    lock=read(out/'preflight.json')
    assert sha(out/'preflight.csv')==lock['screen'] and sha(__file__)==lock['code']
    assert lock['reader']==BASE and lock['seeds']==list(SEEDS)
    for t,rec in lock['tasks'].items():
        assert rec['hashes']=={k:sha(v) for k,v in paths(t).items()}
    return lock['tasks']


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=DEFAULT)
    preflight(**vars(ap.parse_args()))
