"""Chronological training, calibration, blind prediction and one-time benchmark replay."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ablation_stats import DATASETS, MANIFEST, RUNS, SEEDS, metrics, read, sha, write
from all_sources_data import calendar
from issued_analog import A0_READER, DEFAULT, FIXED, SOURCE, backbone, outlook
from issued_final_inputs import OUT as OFFICIAL, source_rows, test_ids
from timecap_agent_fusion import HEADS, decisions, fit_head, probability
from timecap_evidence_agent import Sources, archived, query_context

OUT = RUNS/'timecap_evidence_agent_c01_k32_w075_seed2026'
METRICS = ('macro_f1','kappa','balanced_accuracy','accuracy')
ARMS = ('baseline','v1','legacy_linear','raw','raw_cal','forecast_only','agent')
CODE = Path(__file__).resolve()


def code_hashes():
    return {s:sha(CODE.with_name(s+'.py')) for s in ('timecap_agent_experiment','timecap_agent_fusion',
                                                        'timecap_evidence_agent','timecap_context_v1')}


def official_archive(task, days, source):
    if not task.startswith('weather'):
        return archived(task, days, source)
    path = OFFICIAL/(task+'_issues.csv')
    meta = read(path.with_suffix('.json'))
    assert sha(path)==meta['hash']
    v = outlook(path,days)
    ok = np.isfinite(v).all(1)
    source.trace.append(dict(file=str(path),sha256=meta['hash'],url=meta['url'],mode='project_archive'))
    return v,np.where(ok,(days-pd.Timedelta(hours=12)).to_numpy(),np.datetime64('NaT'))


def evidence(task, cal, out, stage):
    src = Sources(out/'snapshots',offline=True)
    lookup = official_archive if stage=='test' else archived
    ctx, stamp, audit = query_context(task,cal.origin,src,lookup)
    # The verified ILINet development archive ends in 2022. For later origins
    # fetch the actual report vintages and pin them for subsequent offline use.
    missing = np.flatnonzero(~np.isfinite(ctx).all(1))
    if task.startswith('health') and len(missing) and stage=='test':
        live = Sources(out/'snapshots')
        x,t,log = query_context(task,cal.origin.iloc[missing],live,lookup)
        ctx[missing],stamp[missing] = x,t
        audit.append(dict(rows_in_retry=missing.tolist(),retry_log=log))
    write(out/(task+'_'+stage+'_evidence.json'), dict(ids=cal.id.tolist(),audit=audit))
    assert ((stamp < cal.origin.to_numpy()) | np.isnat(stamp)).all()
    return ctx,stamp


def preflight(out):
    out.mkdir(parents=True,exist_ok=False)
    lock=read(DEFAULT/'locked/protocol.json')
    result={}
    for task in DATASETS:
        rule=lock['tasks'][task]
        result[task]=dict(reason=rule['reason'],skill=rule['skill'],block=rule['block'])
        s=rule['skill']['baseline']
        print(task,s['n'],round(s['kappa'],3),round(s['balanced_accuracy'],3),s['kappa_permutation_p'],flush=True)
    write(out/'plan.json',dict(code=code_hashes(),split=sha(MANIFEST),preflight=sha(DEFAULT/'locked/protocol.json'),
          original_split='Published chronological-by-index 60/20/20. Calibration/select separated by the existing embargo. Mortality date ordering is unreliable: frozen benchmark-only comparison.',
          goal='Seven equal paired macro F1 versus unaugmented baseline and v1; report every task, strongest previous linear control and raw sources. Do not refit after select or test. Report clinical temporal eligibility separately.',
          selection='Choose by calibration macro F1. Ties prefer v1, simpler head, threshold nearer 0.5, higher external weight. Compare raw max of four probabilities at 0.50 and calibrated, and source-only learned head. Negative controls retain baseline labels.',
          parameters=dict(C=.1,solver='liblinear',max_iter=1000,weights=[.75,1.],cuts=[.2,.8,.025],seeds=SEEDS,permutations=10000,bootstrap=5000),
          tasks=result,prior_test_public=True))
    (out/'requirements.txt').write_text(CODE.with_name('requirements.txt').read_text()+'requests\n')


def calibration_inputs(ds):
    with np.load(SOURCE/(ds+'.npz')) as z,np.load(FIXED/ds/'split.npz') as s,np.load(A0_READER/(ds+'_predictions.npz')) as r:
        ix=s['calibration']; tr=s['train']
        np.testing.assert_array_equal(r['val_ids'],z['val_ids'])
        train=calendar(ds,z['train_ids'][tr]);cal=calendar(ds,z['val_ids'][ix])
        return train,z['train_windows'][tr],z['train_y'][tr],cal,z['val_windows'][ix],z['val_y'][ix],z['base'][:,ix].astype(float),r['R1'][ix]


def fit(out):
    assert read(out/'plan.json')['code']==code_hashes()
    dest=out/'fit'; dest.mkdir(exist_ok=False)
    for task in DATASETS:
        started=time.monotonic()
        train,x,y,cal,xc,yc,enc,reader=calibration_inputs(task)
        baseline=backbone(enc,reader)[-1].argmax(1)
        pre=read(out/'plan.json')['tasks'][task]
        policy=dict(task=task,original_train=len(train),calibration=len(cal),seconds=0,models={},chosen={'name':'v1'},
                    calibration_baseline=metrics(yc,baseline,enc.shape[-1]),reason=pre['reason'])
        if not pre['reason']:
            assert train.clean.all() and train.day.max()+pd.Timedelta(days=1)<cal.origin.min()
            g,_=evidence(task,train,dest,'train'); gc,_=evidence(task,cal,dest,'cal')
            from issued_analog import heads
            v1p=heads(x,g,y,xc,gc,gc)['joint']
            basep=backbone(enc,reader)[-1,:,1]
            v1cut=read(DEFAULT/'locked/protocol.json')['tasks'][task]['cuts']['joint']
            v1=decisions(v1p,basep,.75,v1cut,baseline)
            grid=np.round(np.arange(.20,.801,.025),3)
            best=metrics(yc,v1,2)['macro_f1']
            rows=[dict(name='v1',f1=best)]
            optimal={}
            for name in HEADS:
                models=[fit_head(name,g,x,pd.DatetimeIndex(train.origin),y,seed) for seed in SEEDS]
                policy['models'][name]=models
                p=np.mean([probability(name,m,gc,xc,pd.DatetimeIndex(cal.origin)) for m in models],axis=0)
                for w in (1.,.75):
                    def merit(c):
                        pred=decisions(p,enc.mean(0)[:,1],w,c,v1)
                        return metrics(yc,pred,2)['macro_f1'],-abs(c-.5)
                    c=max(grid,key=merit); value=merit(c)[0]
                    row=dict(name=name,weight=w,cut=float(c),f1=value)
                    rows.append(row)
                    if value>best:
                        best=value;policy['chosen']=row
                    if name=='forecast' and w==1:
                        optimal['forecast_only']=float(c)
            raw=gc[:,8]
            optimal['raw_cal']=float(max(grid,key=lambda c:(metrics(yc,decisions(raw,basep,1.,c,v1),2)['macro_f1'],-abs(c-.5))))
            policy.update(controls=optimal,candidates=rows,train_ids=train.id.tolist(),cal_ids=cal.id.tolist())
        policy['seconds']=time.monotonic()-started
        write(dest/(task+'.json'),policy)
        print(task,policy['chosen'],flush=True)
    write(out/'fit_lock.json',dict(plan=sha(out/'plan.json'),files={t:sha(dest/(t+'.json')) for t in DATASETS}))


def prior(task,stage):
    if stage=='test':
        f=OFFICIAL/(task+'_features.npz');p=OFFICIAL/(task+'_final.npz')
        assert sha(f)==read(OFFICIAL/'predictions_lock.json')['tasks'][task]['features']
        assert sha(p)==read(OFFICIAL/'predictions_lock.json')['tasks'][task]['predictions']
        with np.load(f) as z,np.load(p) as r:
            ids=test_ids(task);np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(r['ids'],ids)
            return ids,z['prob'].astype(float),{a:r[b] for a,b in [('baseline','baseline'),('v1','joint'),('legacy_linear','linear_guidance')]}
    p=DEFAULT/'locked'/(task+'.npz');assert sha(p)==read(DEFAULT/'locked/protocol.json')['tasks'][task]['hash']
    with np.load(SOURCE/(task+'.npz')) as z,np.load(FIXED/task/'split.npz') as s,np.load(p) as r:
        ids=z['val_ids'][s['select']];np.testing.assert_array_equal(ids,r['ids'])
        return ids,z['base'][:,s['select']].astype(float),{a:r[b] for a,b in [('baseline','baseline'),('v1','joint'),('legacy_linear','linear_guidance')]}


def replay(task,stage,ids,frame,enc,g,issued,ps):
    from timecap_context_v1 import case_evidence, classify
    archive=RUNS/'timecap_context_v1_k32_w075_seed2026'
    if stage=='test':
        with np.load(OFFICIAL/(task+'_final.npz')) as z:
            votes=z['vote']
    else:
        with np.load(A0_READER/(task+'_predictions.npz')) as z,np.load(FIXED/task/'split.npz') as split:
            np.testing.assert_array_equal(ids,z['val_ids'][split['select']])
            votes=z['R1'][split['select']]
    clean=np.flatnonzero(frame.clean & frame.contiguous)
    # Noncausal archived windows remain in the published benchmark denominator,
    # but the deployed agent must never run an encoder on them.
    refs=np.full((len(ids),32),'',dtype=ids.dtype)
    query=dict(task=task,ids=ids[clean],origin=frame.origin.to_numpy()[clean],window_end=frame.latest_input.to_numpy()[clean],
               windows=source_rows(task,ids)[clean],context=g[clean],issued=issued[clean])
    bankpath=archive/task/'bank.npz'
    assert sha(bankpath)==read(archive/'audit.json')['packs'][task]['bank.npz']
    with np.load(bankpath) as bank:
        p,near=case_evidence(task,bank,query)
        valid=(near>=0).all(1)
        refs[clean[valid]]=bank['ids'][near[valid]]
    for j,encoder in enumerate([*enc,enc.mean(0)]):
        pred=classify(task,encoder[clean],p,lambda ix:votes[clean[ix]])['prediction']
        np.testing.assert_array_equal(pred,ps['v1'][j,clean])
    return refs


def seal(out,stage):
    started=time.monotonic()
    lock=read(out/'fit_lock.json')
    assert sha(out/'plan.json')==lock['plan'] and read(out/'plan.json')['code']==code_hashes()
    dest=out/stage;dest.mkdir(exist_ok=False)
    hashes={}
    for task in DATASETS:
        f=out/'fit'/(task+'.json');assert sha(f)==lock['files'][task]
        policy=read(f);ids,enc,ps=prior(task,stage)
        cal=calendar(task,ids); origins=pd.DatetimeIndex(cal.origin)
        g,issued=evidence(task,cal,dest,stage)
        refs=replay(task,stage,ids,cal,enc,g,issued,ps)
        valid=np.isfinite(g).all(1)
        ps.update({a:ps['v1'].copy() for a in ('agent','raw','raw_cal','forecast_only')})
        if not policy['reason']:
            assert cal.clean.all()
            x=source_rows(task,ids); origins=pd.DatetimeIndex(cal.origin)
            local=np.concatenate([enc,enc.mean(0,keepdims=True)])[:,:,1]
            def readout(name):
                series=[probability(name,m,g,x,origins) for m in policy['models'][name]]
                return np.stack([*series,np.mean(series,axis=0)])
            for arm,cut in [('raw',.5),('raw_cal',policy['controls']['raw_cal'])]:
                ps[arm]=decisions(g[:,8],local,1,cut,ps['v1'])
            ps['forecast_only']=decisions(readout('forecast'),local,1,policy['controls']['forecast_only'],ps['v1'])
            rule=policy['chosen']
            if rule['name']!='v1':
                ps['agent']=decisions(readout(rule['name']),local,rule['weight'],rule['cut'],ps['v1'])
        else:
            np.testing.assert_array_equal(ps['baseline'],ps['v1'])
        f=dest/(task+'.npz')
        np.savez_compressed(f,ids=ids,dates=cal.day.to_numpy(),clean=(cal.clean&cal.contiguous).to_numpy(),coverage=valid,neighbors=refs,**ps)
        hashes[task]=sha(f)
        print(stage,task,len(ids),int(valid.sum()),flush=True)
    write(dest/'lock.json',dict(fit=sha(out/'fit_lock.json'),files=hashes,seconds=time.monotonic()-started))


def score(out,stage):
    from a0_final_score import draws, weights
    from run_architecture_fusion import paired_record
    src=out/stage
    lock=read(src/'lock.json');cfg=read(out/'plan.json')
    assert sha(out/'fit_lock.json')==lock['fit'] and cfg['code']==code_hashes()
    assert all(sha(src/(task+'.npz'))==lock['files'][task] for task in DATASETS)
    dest=src/'evaluation';dest.mkdir(exist_ok=False)
    rng=np.random.default_rng(2026);shared={};rows=[];pairs={};samples=[];totals={}
    groupblocks={d:max(cfg['tasks'][t]['block'] for t in DATASETS if t.startswith(d)) for d in ('weather','finance')}
    for task in DATASETS:
        with np.load(src/(task+'.npz')) as z:
            ids=z['ids']
            if stage=='test':
                np.testing.assert_array_equal(ids,test_ids(task))
                y=source_rows(task,ids,truth=True)
            else:
                with np.load(SOURCE/(task+'.npz')) as old,np.load(FIXED/task/'split.npz') as split:
                    np.testing.assert_array_equal(ids,old['val_ids'][split['select']]);y=old['val_y'][split['select']]
            order=np.argsort(z['dates'],kind='stable')
            dates=z['dates'][order].astype('datetime64[D]');y=y[order].astype(int)
            nc=3 if task.startswith('finance') else 2
            domain=task.split('_')[0];key=(domain,dates.tobytes())
            if key not in shared:
                block=groupblocks.get(domain,cfg['tasks'][task]['block'])
                shared[key]=weights(len(y),block,rng,5000)
            w=shared[key];curves={};byarm={}
            for a in ARMS:
                byarm[a]=z[a][-1,order]
                for seed,pr in zip([*SEEDS,'ensemble'],z[a][:,order]):
                    m=metrics(y,pr,nc)
                    rows.append(dict(task=task,arm=a,seed=str(seed),n=len(y),**{k:m[k] for k in METRICS}))
                curves[a]=draws(y,byarm[a],nc,w)
            pairs[task]={}
            for b in ARMS[:-1]:
                d={k:curves['agent'][k]-curves[b][k] for k in curves[b]}
                c=byarm['agent']==y;prev=byarm[b]==y
                wins=int((c&~prev).sum()); losses=int((~c&prev).sum())
                pairs[task][b]=paired_record(d,wins,losses)
                totals.setdefault(b,[]).append((d,wins,losses))
            for i,j in enumerate(order):
                samples.append(dict(task=task,id=ids[j],date=str(dates[i]),y=int(y[i]),eligible=bool(z['clean'][j]),
                                    evidence=bool(z['coverage'][j]),neighbors=int((z['neighbors'][j]!='').sum()),
                                    **{a:int(byarm[a][i]) for a in ARMS}))
    equal={}
    for b,v in totals.items():
        equal[b]=paired_record({k:np.mean([row[0][k] for row in v],axis=0) for k in v[0][0]},
                               sum(r[1] for r in v),sum(r[2] for r in v))
    df=pd.DataFrame(rows);df.to_csv(dest/'metrics.csv',index=False)
    avg=df.groupby(['arm','seed'])[list(METRICS)].mean()
    avg.to_csv(dest/'equal.csv')
    seed=df[df.seed!='ensemble'].groupby(['task','arm'])[list(METRICS)].agg(['mean','std'])
    seed.to_csv(dest/'seeds.csv')
    avg.reset_index().query("seed!='ensemble'").groupby('arm')[list(METRICS)].agg(['mean','std']).to_csv(dest/'equal_seeds.csv')
    pd.DataFrame(samples).to_csv(dest/'predictions.csv',index=False)
    write(dest/'paired.json',dict(by_task=pairs,equal=equal))
    print(avg.xs('ensemble',level='seed').round(4).to_string())
    print('agent vs v1',equal['v1'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['preflight','fit','seal-select','seal-test','score-select','score-test'])
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    with threadpool_limits(1):
        if args.stage in ('fit','preflight'):
            {'fit':fit,'preflight':preflight}[args.stage](args.out)
        else:
            op,stage=args.stage.split('-')
            (seal if op=='seal' else score)(args.out,stage)
