"""Chronological replay on an early prefix of the seven tasks. Excludes the archived select/test."""
import csv
import datetime as dt
import hashlib
import json
import pickle
import pickletools
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from summary_support import ARCHIVE, CALENDAR, MORT, ROOT, COUNTS

HERE = Path(__file__).resolve().parent
AREA = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'encoder'), str(AREA/'src/timecap_research'),
                str(AREA/'src/ttca_evidence_ablation')]
from features import numeric_cards, scaled
from ablation_stats import metrics, choose_block, skill

SEEDS = (2022, 2024, 2026)
DS = tuple(COUNTS)
BANK = AREA/'data/timecap/deepseek_qwen3_summary_embeddings_record_aligned_v1.npz'
SOURCE = AREA/'runs_timecap_deepseek_summaries/original-seven_deepseek-v4-flash_temp-0.7_seed-2022'
MISSING = '[No temporally aligned historical summary available.]'
GPU = {0: 2, 1: 3, 2: 0, 3: 1}  # physical to logical before CUDA_VISIBLE_DEVICES
SIZE = dict(weather=1317, finance=846, positive=279, mortality=242)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def calendar(year, week):
    jan = dt.date(year, 1, 4)
    return jan + dt.timedelta(days=7*(week-1)-(jan.weekday()+1)%7)


def mortality():
    with (ROOT/'dataset/healthcare/time_series_mortality.pkl').open('rb') as f:
        raw = pickle.load(f)
    def date(s):
        season, w = s.split()
        return calendar(int(season[:4]) + int(int(w)<40), int(w))
    days = np.array([date(x) for x in raw[:, 0]], dtype='datetime64[D]')
    order = days.argsort()
    assert np.all(np.diff(days[order]) == np.timedelta64(7,'D'))
    return raw[order], days[order].astype(str)


def prefix_label(ds, n):
    # Native protocol 3 lists. Stop decoding exactly at the last eligible position.
    domain, sub = ds.split('_')
    if domain == 'healthcare':
        if ds == MORT:
            raw, _ = mortality()
            return (raw[20:20+n,4].astype('float32') > 7.84).astype('int64')
        path = ROOT/'dataset/healthcare/time_series_positive.pkl'
        with path.open('rb') as f:
            x = pickle.load(f)
        # Same definition as the released labels. Verify only the requested prefix.
        expected = (x[20:20+n,4].astype(float) > 6.26).astype('int64')
        with (path.parent/'labels_positive.pkl').open('rb') as f:
            memo, actual, pending = {}, [], None
            for op, v, _ in pickletools.genops(f):
                if op.name == 'SHORT_BINBYTES' and len(v) == 1:
                    pending = int(v[0])
                if op.name == 'BINPUT' and v in (10,13):
                    assert pending in (0,1)
                    memo[v] = pending
                    actual.append(pending)
                if op.name == 'BINGET' and v in memo:
                    actual.append(memo[v])
                if len(actual) == n:
                    break
        np.testing.assert_array_equal(actual, expected)
        return expected
    weather = domain == 'weather'
    file = ROOT/'dataset'/domain/(('rain_' if weather else 'labels_') + sub+'.pkl')
    values = []
    with file.open('rb') as f:
        for op, v, _ in pickletools.genops(f):
            if weather and op.name in ('NEWFALSE','NEWTRUE'):
                values.append(int(op.name=='NEWTRUE'))
            if not weather and op.name=='BININT1':
                values.append(int(v))
            if len(values) == n+int(weather):
                break
    assert len(values) == n+int(weather)
    return np.array(values[int(weather):], dtype='int64')


def load(ds):
    domain, sub = ds.split('_')
    manifest = (CALENDAR if ds == MORT else ARCHIVE)/'split_manifest.csv'
    n = SIZE.get(domain, SIZE.get(sub))
    with manifest.open() as f:
        t = [r for r in csv.DictReader(f) if r['dataset']==ds][:n]
    assert len(t)==n and t[-1]['strict']=='calibration'
    assert all(r['strict'] in ('train','purged','calibration') for r in t)
    a, b = int(.6*n), int(.8*n)
    ix = np.arange(n)
    start, end, ready = (np.array([int(r[k]) for r in t]) for k in (
        'input_start_row','input_end_row','target_ready_row'))
    assert np.array_equal(start, ix*(24 if domain=='weather' else 1))
    tr = ix[(ix<a) & (ready<start[a])]
    cal = ix[(ix>=a) & (ix<b) & (ready<start[b])]
    hold = ix[b:]
    assert ready[tr[-1]]<start[cal[0]] and ready[cal[-1]]<start[b]
    ids = np.array([r['sample_id'] for r in t])
    dates = [r['target_ready_time'][:10] for r in t]
    folder = ROOT/'dataset'/domain
    source_index = start.copy()
    if ds == MORT:
        raw, days = mortality()
        np.testing.assert_array_equal(days[ready], dates)
        with (folder/'time_series_mortality.pkl').open('rb') as f:
            original = pickle.load(f)
        old = {week:i for i,week in enumerate(original[:,0])}
        assert len(old)==len(original)
        positions = np.array([old[week] for week in raw[:,0]])
        for i in ix:
            j = positions[i]
            exact = np.array_equal(positions[i:i+20],j+np.arange(20)) and j<len(original)-20
            source_index[i] = j if exact else -1
            if exact:
                np.testing.assert_array_equal(original[j:j+20],raw[i:i+20])
    elif domain=='weather':
        with (folder/('time_series_'+sub+'.pkl')).open('rb') as f:
            raw = pickle.load(f)
    else:
        with (folder/('time_series'+('' if domain=='finance' else '_'+sub)+'.pkl')).open('rb') as f:
            raw = pickle.load(f)
        source_index = ix.copy()
        if domain=='healthcare':
            dates = [calendar(*map(int, d.split())).isoformat() for d in dates]
    assert np.all(np.diff(np.array(dates,dtype='datetime64[D]'))>np.timedelta64(0,'D'))
    x = np.stack([raw[i:j+1, int(domain!='weather'):] for i,j in zip(start,end)]).astype(float)
    paths = read(SOURCE/'summary_paths.json')
    fmt = paths['filename_patterns'][ds]
    text_dir = SOURCE/paths['summary_roots'][ds]
    valid = source_index>=0
    texts = [(text_dir/fmt.format(index=int(j))).read_text() if j>=0 else MISSING for j in source_index]
    assert all(s.strip() for s in texts)
    with np.load(BANK) as bank:
        lookup = {sid:i for i,sid in enumerate(bank['sample_ids'])}
        bank_idx = [lookup[ds+'_'+str(j)] for j in source_index[valid]]
        np.testing.assert_array_equal(bank['raw_summary_ids'][bank_idx].astype(int),source_index[valid])
        emb = np.zeros((n,1024),dtype='float32')
        emb[valid] = bank['embeddings'][bank_idx]
    assert np.isfinite(x).all() and np.isfinite(emb).all() and len(set(ids))==n
    y = np.full(n, -1, dtype=int)
    y[:cal[-1]+1] = prefix_label(ds,cal[-1]+1)
    assert np.all(y[hold]==-1)
    generic, extra = numeric_cards(ds,x.astype('float32'))
    card = scaled(np.column_stack([generic,extra]), tr)
    return SimpleNamespace(ds=ds,group=domain,x=x,emb=emb,y=y,card=card,generic=scaled(generic,tr),
        texts=texts,ids=ids,dates=np.array(dates),k=3 if domain=='finance' else 2,
        tr=tr,cal=cal,hold=hold,qs=np.r_[cal,hold],ready=ready,start=start,
        n=n,manifest=sha(manifest),valid=valid,source_index=source_index)


def manifest(d):
    entries = {}
    for k in ('tr','cal','hold'):
        idx = getattr(d,k)
        entries[k] = dict(n=len(idx),first=str(d.dates[idx[0]]),last=str(d.dates[idx[-1]]),
                          indices=idx.tolist(),ids=d.ids[idx].tolist())
    return dict(splits=entries,source=d.manifest,source_index=d.source_index.tolist(),
        summary_source=SOURCE.name,coverage={k:int(d.valid[getattr(d,k)].sum()) for k in entries},
        features_sha256=hashlib.sha256(d.x.tobytes()+d.emb.tobytes()+d.card.tobytes()).hexdigest(),
        source_text_sha256=hashlib.sha256(json.dumps(d.texts).encode()).hexdigest(),
        fit_labels_sha256=hashlib.sha256(d.y.tobytes()).hexdigest())


if __name__ == '__main__':
    for name in DS:
        data = load(name)
        print(name, data.x.shape, [len(getattr(data,s)) for s in ('tr','cal','hold')],
              np.bincount(data.y[data.tr]),np.bincount(data.y[data.cal]))

