"""Materialize the frozen ensemble and issue-time forecasts on official test IDs, without outcomes."""
import argparse
import hashlib
import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ablation_stats import CANONICAL, DATASETS, EMBEDDINGS, MANIFEST, ROOT, RUNS, SEEDS, read, sha, write
from issued_analog import A0_READER, DEFAULT, SOURCE, SOURCE_CODE, original_dates
from issued_analog_data import STATIONS, URL
from summary_range_inputs import archived_net
from weather_summary_swap import frozen

OUT = RUNS/'timecap_official_issued_analogs_k32_seed2026'


def test_ids(ds):
    entries = sorted((r for r in read(MANIFEST)['samples'] if r['dataset']==ds and r['protocol_split']=='final_test'),
                     key=lambda r:r['order_value'])
    assert all(r['original_split']=='test' for r in entries)
    return np.array([r['sample_id'] for r in entries])


def source_rows(ds, ids, *, truth=False):
    domain, target = ds.split('_',1)
    root = ROOT/'dataset'/domain
    def load(file):
        with (root/file).open('rb') as stream:
            return np.asarray(pickle.load(stream))
    keys = [int(i.rsplit('_',1)[1]) for i in ids]
    idx = load(f'indices_{target}.pkl' if domain=='healthcare' else 'indices.pkl')
    lookup = {int(v):i for i,v in enumerate(idx)}
    pos = np.array([lookup[k] for k in keys])
    if truth:
        labels = load(f'rain_{target}.pkl' if domain=='weather' else f'labels_{target}.pkl')
        return labels[pos + int(domain=='weather')].astype(int)
    raw = load('time_series.pkl' if domain=='finance' else f'time_series_{target}.pkl')
    if domain=='weather':
        return np.stack([raw[k:k+24] for k in keys]).astype('float32')
    return np.stack([raw[i:i+20,1:] for i in pos]).astype('float32')


def forecast(out):
    session=requests.Session()
    session.mount('https://',HTTPAdapter(max_retries=Retry(total=5,backoff_factor=3,status_forcelist=[429,502,503,504])))
    for ds in (d for d in DATASETS if d.startswith('weather')):
        path=out/(ds+'_issues.csv')
        if path.exists() and path.with_suffix('.json').exists():
            assert sha(path)==read(path.with_suffix('.json'))['hash']
            continue
        days=original_dates(test_ids(ds))
        a,b=days.min()-pd.Timedelta(days=8),days.max()-pd.Timedelta(days=1)
        response=session.get(URL,params=dict(station=STATIONS[ds],model='GFS',year1=a.year,month1=a.month,day1=a.day,hour1=12,
                            year2=b.year,month2=b.month,day2=b.day,hour2=12),timeout=(15,100))
        response.raise_for_status()
        f=pd.read_csv(io.BytesIO(response.content),parse_dates=['runtime','ftime'],low_memory=False)
        assert set(f.station)=={STATIONS[ds]} and set(f.model)=={'GFS'}
        day=f.runtime.dt.normalize()+pd.Timedelta(days=1)
        hour=(f.ftime-day).dt.total_seconds()/3600
        data=f.assign(day=day,hour=hour).loc[(f.runtime.dt.hour==12)&hour.isin([6,12,18,24]),['runtime','day','hour','p06','q06']].drop_duplicates()
        assert not data.duplicated(['day','hour']).any() and (data.runtime< data.day).all()
        data.to_csv(path,index=False)
        write(path.with_suffix('.json'),dict(url=response.url,source=hashlib.sha256(response.content).hexdigest(),hash=sha(path)))
        print(ds,len(data),flush=True)


def encoder(out):
    import torch
    from fnspid.train_structured_only import load_summary_text_embedding_bank,safe_stats
    from run_canonical_probability_anchor_reranker import normalize,softmax
    torch.set_num_threads(1)
    canonical=read(CANONICAL)
    for ds in DATASETS:
        ids=test_ids(ds)
        with np.load(SOURCE/f'{ds}.npz') as b:
            anchors=b['val_ids'][:16]
            train=b['train_windows'].astype('float32')
            center,scale=safe_stats(train.reshape(-1,train.shape[-1]))
            expected=b['base'][:,:len(anchors)]
        keys=np.r_[anchors,ids]
        emb,_,_=load_summary_text_embedding_bank(str(EMBEDDINGS),set(keys))
        raw=source_rows(ds,keys)
        x=torch.as_tensor((raw-center)/scale)
        t=torch.as_tensor(np.stack([emb[k] for k in keys]))
        prob=[]; vec=[]; hashes=[]
        for j,seed in enumerate(SEEDS):
            net,digest=archived_net(ds,seed,x.shape[-1])
            assert digest==canonical['artifacts']['checkpoints'][f'{ds}/seed{seed}']['sha256']
            pp=[];vv=[]
            with torch.inference_mode():
                for xx,tt in zip(x.split(128),t.split(128)):
                    logits,z=net(xx,{},dict(summary_text_embedding=tt),return_embedding=True,use_retrieval=False)
                    pp.append(softmax(logits.numpy()));vv.append(normalize(z.numpy()))
            pr=np.concatenate(pp);v=np.concatenate(vv)
            np.testing.assert_allclose(pr[:len(anchors)],expected[j],atol=.001,rtol=.001)
            prob.append(pr[len(anchors):]);vec.append(v)
            hashes.append(digest)
        vectors=np.concatenate(vec,axis=1)/np.sqrt(len(SEEDS))
        with np.load(A0_READER/f'{ds}_vectors.npz') as old:
            np.testing.assert_allclose(vectors[:len(anchors)],old['val_vectors'][:len(anchors)],atol=.001,rtol=.001)
            neighbors=np.argsort(-(vectors[len(anchors):]@old['train_vectors'].T),axis=1,kind='stable')[:,:5]
            references=old['train_ids'][neighbors]
        fname=out/f'{ds}_features.npz'
        np.savez_compressed(fname,ids=ids,prob=np.stack(prob),refs=references)
        write(fname.with_suffix('.json'),dict(hash=sha(fname),weights=hashes,anchor_ids=anchors.tolist(),device='cpu'))
        print(ds,len(ids),flush=True)


def protocol(out):
    old=DEFAULT/'locked/protocol.json'
    assert read(old)['code']==sha(SOURCE_CODE)
    frozen(out/'plan.json',dict(development_lock=sha(old),code=sha(SOURCE_CODE),manifest=sha(MANIFEST),
        features=sha(EMBEDDINGS),seeds=SEEDS,primary='joint - baseline; macro F1 seven equal; report each task, kappa and BA, paired blocks locked on development, exact McNemar. Declare average improvement when paired 95% lower bound positive; separately check per-task point non-decline. No threshold tuning.',
        controls=['base_cut','local','guidance','stale','linear_guidance'], reader='original A0 top five, same frozen summaries and same response in every arm, request old v4-flash first; if unavailable use available v4.1-flash throughout and report version shift. Enumerate every allowed vote and request only decision-relevant rows across all seeds and methods.'))


if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('stage',choices=['forecast','encoder']);cli.add_argument('--out',type=Path,default=OUT)
    a=cli.parse_args();a.out.mkdir(parents=True,exist_ok=True);protocol(a.out)
    (forecast if a.stage=='forecast' else encoder)(a.out)
