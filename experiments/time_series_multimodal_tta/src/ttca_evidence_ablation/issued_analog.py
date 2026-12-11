"""TimeCAP issue-conditioned event analogs. Predict, freeze, then score separately."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from ablation_stats import DATASETS, RUNS, SEEDS, choose_block, metrics, read, sha, write
from a0_final_train import SOURCE, FIXED
from a0_final_score import draws, weights
from alert_pair_seven import original_dates
from architecture_fusion import scores, channels
from architecture_transfer import ARCHIVE, SITES, archive_panel, observed
from issued_analog_data import DEFAULT, STATIONS
from run_architecture_fusion import A0_READER, METRICS, paired_record, preflight

REFERENCE = RUNS / 'timecap_structured_dual_fusion_k8_r1-05_seed2026'
ARMS = ('baseline','base_cut','local','guidance','joint','stale','linear_guidance')
SOURCE_CODE = Path(__file__)
K = 32


def outlook(path, dates):
    table = pd.read_csv(path, parse_dates=['day','runtime'])
    if not (table.runtime + pd.Timedelta(hours=12) == table.day).all():
        raise ValueError('Unverified guidance issue time')
    raw = table.set_index(['day','hour']).reindex(pd.MultiIndex.from_product([dates, [6,12,18,24]]))
    v = raw[['p06','q06']].to_numpy().reshape(len(dates),4,2)
    v = np.where((v>=0) & (v<=np.array([100,6])), v, np.nan) / np.array([100,6])
    return np.column_stack([v.reshape(len(v),-1), v.max(1), v.mean(1)])


def local_features(x):
    x = channels(x, (4,))
    return np.column_stack([np.quantile(v, [.25,.5,.75], axis=1).transpose(1,0,2).reshape(len(x),-1)
                            for v in np.array_split(x, 4, axis=1)])


def distance(train, query):
    scale = np.maximum(train.std(0), .01)
    return cdist(query / scale, train / scale, metric='sqeuclidean') / train.shape[1]


def analog(distance_matrix, y):
    ids = np.argsort(distance_matrix, axis=1, kind='stable')[:,:K]
    return (1 + y[ids].sum(1))/(2 + K)


def heads(train_x, train_g, y, x, g, stale):
    ok = np.isfinite(train_g).all(1)
    train_g, y = train_g[ok], y[ok]
    if len(y) < K or len(np.unique(y)) < 2:
        raise ValueError('Incomplete historical bank')
    dx = distance(local_features(train_x[ok]),local_features(x))
    model = LogisticRegression(C=1, max_iter=1000, random_state=2026).fit(train_g,y)
    heads = {'local': analog(dx,y)}
    for label, guide in [('guidance',g),('stale',stale)]:
        available = np.isfinite(guide).all(1)
        safe = np.where(available[:,None], guide, train_g.mean(0))
        dg = distance(train_g, safe)
        # Screen candidates on the issued forecast, then rerank on observed history.
        pool = np.argsort(dg, axis=1, kind='stable')[:,:4*K]
        inner = np.argsort(np.take_along_axis(dx,pool,axis=1), axis=1, kind='stable')[:,:K]
        chosen = np.take_along_axis(pool,inner,axis=1)
        joint = (1+y[chosen].sum(1))/(K+2)
        heads['joint' if label=='guidance' else label] = np.where(available,joint,np.nan)
        if label=='guidance':
            heads[label] = np.where(available,analog(dg,y),np.nan)
            heads['linear_guidance'] = np.where(available, model.predict_proba(safe)[:,1],np.nan)
    return heads


def fit_cut(prob, y):
    grid = np.arange(.15,.851,.025)
    return float(max(grid, key=lambda t:(metrics(y,(prob>=t).astype(int),2)['macro_f1'],-abs(t-.5))))


def backbone(prob, reader):
    ps = np.concatenate([prob, prob.mean(0,keepdims=True)])
    return softmax(scores(ps,reader,.05),axis=-1)


def blend(base, extra):
    return .25*base[...,1] + .75*extra


def inputs(ds):
    with np.load(SOURCE/f'{ds}.npz') as b, np.load(FIXED/ds/'split.npz') as s, np.load(A0_READER/f'{ds}_predictions.npz') as r:
        c,e = s['calibration'],s['select']
        ids = b['val_ids']
        np.testing.assert_array_equal(ids,r['val_ids'])
        np.testing.assert_array_equal(ids,s['val_ids'])
        tr=s['train']
        np.testing.assert_array_equal(b['train_ids'][tr],s['train_ids'])
        return (b['train_windows'][tr],b['train_y'][tr],b['train_ids'][tr],
                [(ids[i],b['val_windows'][i],b['base'][:,i].astype(float),r['R1'][i]) for i in (c,e)],b['val_y'][c])


def lock(out):
    start=time.monotonic()
    dest=out/'locked'
    dest.mkdir(exist_ok=False)
    cfg=dict(code=sha(SOURCE_CODE), k=K,pool=4*K, analog_weight=.75, seeds=SEEDS,
             main='joint versus baseline, seven equal. Comparisons against matched threshold, local only, guidance only, linear guidance and seven-day stale guidance. Cross-city Boston and Dallas follow the identical calibration procedure. Previously examined development periods.',
             tasks={})
    for ds in (*DATASETS,*SITES):
        source=SITES.get(ds,ds)
        train,ytrain,train_ids,panels,yc=inputs(source)
        if ds in SITES:
            sets=[archive_panel(ARCHIVE,ds,part) for part in ('cal','eval')]
            panels=[(s['ids'],s['windows'],s['p'],s['reader']) for s in sets]
            dates=[pd.DatetimeIndex(s['dates']) for s in sets]
            yc=observed(dates[0],'cal')[ds].to_numpy(int)
        elif ds in STATIONS:
            dates=[original_dates(p[0]) for p in panels]
        (_,xc,pc,vc),(ids,xe,pe,ve)=panels
        bc,be=backbone(pc,vc),backbone(pe,ve)
        diag,reason=preflight(source,yc,pc.mean(0),vc,np.log(bc[-1]))
        rule=dict(reason=reason,skill=diag,block=choose_block(yc,bc[-1].argmax(1)),cuts={},calibration={},coverage={})
        predictions={a:be.argmax(2) for a in ARMS}
        if ds not in SITES:
            with np.load(REFERENCE/f'{ds}_predictions.npz') as ref:
                np.testing.assert_array_equal(ref['ids'],ids)
                np.testing.assert_array_equal(ref['baseline'],predictions['baseline'])
        if not reason:
            path=out/'issues'/f'{ds}.csv'
            history_path=out/'issues'/f'{source}.csv'
            for file in (path,history_path):
                assert sha(file)==read(file.with_suffix('.json'))['sha256']
            train_day=original_dates(train_ids)
            assert train_day.max()+pd.Timedelta(days=1)<dates[0].min()
            assert dates[0].max()+pd.Timedelta(days=1)<dates[1].min()
            tg=outlook(history_path,train_day)
            def extract(x,d):
                g=outlook(path,d)
                return heads(train,tg,ytrain,x,g,outlook(path,d-pd.Timedelta(days=7)))
            cal=extract(xc,dates[0])
            for arm in ARMS[1:]:
                p=bc[-1,:,1] if arm=='base_cut' else blend(bc[-1],cal[arm])
                good=np.isfinite(p)
                t=fit_cut(p[good],yc[good]); rule['cuts'][arm]=t
                rule['calibration'][arm]=metrics(yc[good],(p[good]>=t).astype(int),2)
            ev=extract(xe,dates[1])
            for arm,t in rule['cuts'].items():
                p=be[...,1] if arm=='base_cut' else blend(be,ev[arm])
                predictions[arm]=np.where(np.isfinite(p),p>=t,predictions['baseline']).astype(int)
                rule['coverage'][arm]=int(np.isfinite(p[-1]).sum())
        path=dest/f'{ds}.npz'
        np.savez_compressed(path,ids=ids,**predictions)
        cfg['tasks'][ds]=dict(**rule,hash=sha(path))
        print(ds, reason or rule['coverage'],flush=True)
    write(dest/'protocol.json',dict(**cfg,seconds=time.monotonic()-start))


def score(out):
    start=time.monotonic()
    cfg=read(out/'locked/protocol.json')
    assert cfg['code']==sha(SOURCE_CODE)
    dest=out/'evaluation'
    dest.mkdir(exist_ok=False)
    records=[]; pairs={}; shared={}; rng=np.random.default_rng(2026)
    for ds,task in cfg['tasks'].items():
        path=out/'locked'/f'{ds}.npz'
        assert task['hash']==sha(path)
        with np.load(path) as z:
            if ds in SITES:
                days=pd.to_datetime([sid.split('/')[1] for sid in z['ids']])
                y=observed(days,'eval')[ds].to_numpy(int)
                group='transfer'
            else:
                with np.load(SOURCE/f'{ds}.npz') as bank,np.load(FIXED/ds/'split.npz') as s:
                    np.testing.assert_array_equal(z['ids'],bank['val_ids'][s['select']])
                    y=bank['val_y'][s['select']]
                group=ds.split('_')[0] if not ds.startswith('health') else ds
            if group not in shared:
                related=[d for d in cfg['tasks'] if (d in SITES if group=='transfer' else d.startswith(group))]
                block=max(cfg['tasks'][d]['block'] for d in related)
                shared[group]=weights(len(y),block,rng,5000)
            truth=y.astype(int); nc=3 if ds.startswith('finance') else 2
            curves={}
            for arm in ARMS:
                for seed,pred in zip((*SEEDS,'ensemble'),z[arm]):
                    m=metrics(truth,pred,nc)
                    records.append(dict(task=ds,arm=arm,seed=str(seed),n=len(y),**{k:m[k] for k in (*METRICS,'accuracy')}))
                curves[arm]=draws(y,z[arm][-1],nc,shared[group])
            pairs[ds]={}
            contrasts=[(a,'baseline') for a in ARMS[1:]]+[('joint',b) for b in ARMS[1:] if b!='joint']
            for a,b in contrasts:
                first=z[a][-1]==y; second=z[b][-1]==y
                pairs[ds][a+'-'+b]=({k:curves[a][k]-curves[b][k] for k in METRICS},int(sum(first&~second)),int(sum(second&~first)))
    df=pd.DataFrame(records);df.to_csv(dest/'metrics.csv',index=False)
    output={}
    for scope,group in [(d,[d]) for d in cfg['tasks']]+[('seven',DATASETS),('transfer',SITES)]:
        output[scope]={}
        for key in pairs[next(iter(group))]:
            v=[pairs[d][key] for d in group]
            output[scope][key]=paired_record({m:np.mean([r[0][m] for r in v],axis=0) for m in METRICS},sum(r[1] for r in v),sum(r[2] for r in v))
    write(dest/'paired.json',output)
    write(dest/'timing.json',dict(seconds=time.monotonic()-start))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['lock','score'])
    parser.add_argument('--out',type=Path,default=DEFAULT)
    args=parser.parse_args()
    with threadpool_limits(1):
        (lock if args.stage=='lock' else score)(args.out)
