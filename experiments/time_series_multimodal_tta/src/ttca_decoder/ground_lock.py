"""Predeclare comparisons, calibrate the source fusion on historical calibration only, seal logits."""
import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic
import numpy as np
from scipy.special import softmax
from ground_data import DS, SEEDS, HERE, ROOT, load, sha, read, write, manifest, metrics, skill, choose_block
from ground_model import ARMS

FILES = ['ground_'+s+'.py' for s in ('data','baseline','embed','reader','claims','features',
                                      'model','train','lock','score')]
PRIMARY = [('guided','timecap'), ('guided','direct'), ('guided','domain'),
           ('full','card'), ('full','domain'), ('full','shuffle')]
DIAGNOSTIC = [('full',k) for k in ['encoder','general',*ARMS[1:],
                    'infer_shuffle','infer_no_check','infer_no_time','infer_no_var'] if k!='shuffle'] + [
    ('guided','card'),
    ('no_check','no_var'),('no_check','no_time'),('domain','general'),('card','encoder'),
    ('timecap','encoder'),('direct','timecap'),('guided','guided_shuffle'),
    ('guided','guided_no_check'),('guided','guided_unpaired'),('guided','domain_vote'),
    ('guided','guided_free'),('guided','guided_no_time'),('guided','guided_no_var'),
    ('guided','full'),('guided','guided_infer_shuffle'),('guided','guided_infer_no_check')]
GRID = [0.,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.]
FUSIONS = dict(timecap='encoder',direct='card',domain_vote='domain',
    guided='full',**{'guided_'+k:k for k in (*ARMS[1:], 'infer_shuffle','infer_no_check',
                                              'infer_no_time','infer_no_var')})


def register(out, reps):
    root = out/'base'
    base = read(root/'params.json')
    write(out/'plan.json',dict(primary=PRIMARY,diagnostic=DIAGNOSTIC,all_fusions=FUSIONS,
        source='archived DeepSeek v4 flash. Exact history match only. Missing: zero embedding, no evidence, no LM vote',
        sensitivity=['six tasks excluding mortality','valid text only, equal seven','missing mortality only'],
        reference='local TimeCAP source encoder -> 5 training cosine neighbors -> one-hot LM vote',
        calibration='lambda maximizes source TimeCAP mean of three seed Macro-F1, ties choose smaller',
        decision='argmax of (1-lambda) * logits + lambda * onehot, same lambda for all fusion variants',
        block='max calibration-only residual decorrelation lag of original encoder per calendar group',
        effect='mean of three paired per-seed changes; seven tasks equally weighted',
        mcnemar='per seed plus predeclared single ensemble: mean of per-seed class probabilities',
        scope='retrospective early history, never new independent test. old selection and test omitted',
        screening='no model selection across datasets; register all ablations independent of skill',
        tests='two-sided exact McNemar per dataset and pooled. Holm over pooled primary family',
        seeds=SEEDS,day_boot_seed=2026,bootstrap=reps,grid=GRID,base=base,
        code={p.name:sha(p) for p in (HERE/f for f in FILES)}))


def check_votes(d,out):
    qs = d.qs[d.valid[d.qs]]
    rd = out/'reader'
    cfg = read(rd/'config.json')
    assert cfg['temperature']==0 and cfg['top_p']==1 and cfg['seed']==2026
    assert cfg['max_tokens']==1 and cfg['examples']==5 and cfg['script_sha256']==sha(HERE/'ground_reader.py')
    meta = read(rd/(d.ds+'.json'))
    assert meta['config_sha256']==sha(rd/'config.json')
    source = out/'reader_in'/(d.ds+'.jsonl')
    base = out/'base'/d.ds
    assert sha(source)==meta['input_sha256']==read(base/'validation.json')['input_sha']
    file = rd/(d.ds+'.npz')
    assert sha(file)==meta['output_sha256']
    with np.load(file) as z:
        assert np.array_equal(z['ids'],np.tile(d.ids[qs],3))
        assert np.array_equal(z['seeds'],np.repeat(SEEDS,len(qs)))
        assert np.array_equal(z['vote'],z['probs'].argmax(1))
        votes = z['vote'].reshape(3,-1)
        seen = {}
        for code, result in zip(z['hashes'],z['vote'],strict=True):
            assert seen.setdefault(code,result)==result
    with np.load(base/'pred.npz') as z:
        neighbors = z['neighbors']
    with source.open() as f:
        for s,seed in enumerate(SEEDS):
            for i,idx in enumerate(qs):
                r = json.loads(next(f))
                assert (r['seed'],r['id'],r['query'])==(seed,d.ids[idx],d.texts[idx])
                assert len(r['examples'])==5
                for e,j in zip(r['examples'],neighbors[s,i],strict=True):
                    assert j in d.tr and d.valid[j] and d.ready[j]<d.start[idx]
                    assert e==dict(text=d.texts[j],label=int(d.y[j]),id=d.ids[j])
        assert not f.read()
    res = np.zeros((len(SEEDS),len(d.qs),d.k))
    res[:,d.valid[d.qs]] = np.eye(d.k)[votes]
    return res


def validations(y,logits,k):
    return [metrics(y,z.argmax(1),k) for z in logits]


def decisions(d,out):
    tick = monotonic()
    assert manifest(d)==read(out/'base'/d.ds/'split.json')
    with np.load(out/'models'/d.ds/'logits.npz') as z:
        assert np.array_equal(z['ids'],d.ids[d.qs])
        logits = {k:z[k] for k in z.files if k!='ids'}
    c = len(d.cal)
    y = d.y[d.cal]
    votes = check_votes(d,out)
    mask = d.valid[d.qs][None,:,None]
    def fuse(z,weight):
        coeff = weight*mask
        return (1-coeff)*z+coeff*votes
    weights = []
    for w in GRID:
        v = validations(y,fuse(logits['encoder'],w)[:,:c],d.k)
        weights.append(float(np.mean([s['macro_f1'] for s in v])))
    w = GRID[np.argmax(weights)]
    for k,source in FUSIONS.items():
        logits[k] = fuse(logits[source],w)
    logits['vote'] = fuse(logits['encoder'],1.)
    outp,validation,mechanism = {},{},{}
    for k,scores in logits.items():
        assert scores.shape==(3,len(d.qs),d.k) and np.isfinite(scores).all()
        validation[k] = validations(y,scores[:,:c],d.k)
        # Keep scores for audits. The three independent fits are never treated as iid dates.
        outp[k] = scores[:,c:]
    skill_report = {}
    for arm in ('encoder','timecap','domain','card','vote'):
        p = softmax(logits[arm][:,:c],axis=2).mean(0).argmax(1)
        skill_report[arm] = skill(y,p,d.k,2026)
    block = choose_block(y,softmax(logits['encoder'][:,:c],axis=2).mean(0).argmax(1))
    for arm in ['infer_shuffle','infer_no_check','infer_no_time','infer_no_var']:
        p,q = (softmax(outp[k],axis=-1) for k in ('full',arm))
        mechanism[arm] = dict(class_changes=(p.argmax(2)!=q.argmax(2)).sum(1).tolist(),
            tv=(np.abs(p-q).sum(2)/2).mean(1).tolist(),
            mean_decision_changes=int((p.mean(0).argmax(1)!=q.mean(0).argmax(1)).sum()))
    dst = out/'blind'
    np.savez_compressed(dst/(d.ds+'.npz'),ids=d.ids[d.hold],dates=d.dates[d.hold],**outp)
    write(dst/(d.ds+'.json'),dict(k=d.k,group=d.group,weight=w,grid=GRID,source_cal_f1=weights,
        valid_text=int(mask[:,c:].sum()),block=block,validation=validation,skill=skill_report,no_labels=mechanism,seconds=monotonic()-tick))
    print(d.ds,len(d.hold),'lambda',w,'block',block,flush=True)
    return block


def check(out):
    plan = read(out/'plan.json')
    assert plan['primary']==[list(p) for p in PRIMARY] and plan['diagnostic']==[list(p) for p in DIAGNOSTIC]
    for name,h in plan['code'].items():
        assert sha(HERE/name)==h
    for key in ['base','models']:
        root = out/key
        for name,digest in read(root/'done.json').items():
            assert sha(root/name)==digest
    for path,digest in read(out/'base/params.json')['code'].items():
        assert sha(ROOT/path)==digest
    for name,h in read(out/'models/params.json')['code'].items():
        assert sha(HERE/name)==h


def seal(out):
    check(out)
    dest = out/'blind'
    dest.mkdir()
    blocks = {}
    for ds in DS:
        d = load(ds)
        block = decisions(d,out)
        blocks[d.group] = max(block,blocks.get(d.group,0))
    files = [out/'plan.json',out/'base/done.json',out/'models/done.json',out/'snippets/meta.json']
    files += list(dest.glob('*'))+list((out/'reader').glob('*'))
    write(out/'lock.json',dict(files={str(p.relative_to(out)):sha(p) for p in files},
         blocks=blocks,scoring=sha(HERE/'ground_finish.py'),paired=sha(HERE/'ground_score.py')))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['register','seal'])
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--reps',default=5000,type=int)
    args = ap.parse_args()
    if args.stage=='register':
        register(args.out,args.reps)
    else:
        seal(args.out)

