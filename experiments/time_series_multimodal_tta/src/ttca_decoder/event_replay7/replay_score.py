"""One scoring pass on the replay segment after freezing. Only original training outcomes are accessible."""
from replay_data import (OUT, PARTS, FROZEN, LEGACY, TASKS, SPEC, SEED, SEEDS, read, publish, digest, sha, check,
    data, Path, np, utc, monotonic, table, ArgumentParser, Counter, defaultdict, flock, LOCK_EX, LOCK_NB)
from replay_plan import PLAN, ARMS, BASE, AUTOMATIC, MAIN, INIT, ALT, SHUFFLE, PAIRS, SECONDARY, B, BLOCKS
from replay_predict import verify, OUTPUT, STRENGTH, VERSION
from study_config import CLOCK
from scores import time_blocks
from check_base import cal_labels, vote
import evaluate_free as evaluator
from unittest.mock import patch

CAP='timecap_9b'
LABELS=(*ARMS,CAP)
CONTRASTS=PAIRS+SECONDARY+((MAIN,CAP),(BASE,CAP))
REFS=OUT/'reference.json'
FINAL=OUT/'evaluation'
DONE=FINAL/'complete.json'


def reference():
    targets={}
    for t in TASKS:
        d=data(t,'replay')
        f=LEGACY/'cal/timecap'/(t+'.npz')
        targets[t]=sha(f)
        assert targets[t]==read(f.with_suffix('.json'))['data']
        with np.load(f,allow_pickle=False) as z:
            a=z['arms'].tolist().index(CAP)
            np.testing.assert_array_equal(d['ids'],z['ids'])
            np.testing.assert_array_equal(SEEDS,z['seeds'])
            assert z['p'][a].shape==d['p'].shape and z['pred'][a].shape==d['pred'].shape
    return dict(plan=sha(PLAN),cal=targets,code=sha(Path(__file__)),predict=VERSION,primary=PAIRS,
                add='Only the original train-period TimeCAP-9B as a separate architecture reference. '
                'Not an estimate of the contribution of search and not a paper benchmark.')


def register():
    obj=reference()
    if not REFS.exists():
        assert not FROZEN.exists() and not DONE.exists()
        publish(REFS,dict(spec=obj,utc=utc()))
    assert digest(read(REFS)['spec'])==digest(obj)
    print('matched reference for',len(TASKS),'tasks',flush=True)


def bank():
    confirm=verify()
    register()
    arrays={}
    for t in TASKS:
        path=OUTPUT/(t+'.npz')
        with np.load(path,allow_pickle=False) as z:
            d=dict(z)
        assert d['arms'].tolist()==list(ARMS) and d['seeds'].tolist()==list(SEEDS)
        for field in ('ids','times','dates','end'):
            np.testing.assert_array_equal(d[field],data(t,'replay')[field])
        assert len(set(d['ids']))==len(d['ids'])==len(set(d['dates']))
        np.testing.assert_array_equal(d['p'][0],data(t,'replay')['p'])
        np.testing.assert_array_equal(d['pred'][0],data(t,'replay')['pred'])
        with np.load(LEGACY/'cal/timecap'/(t+'.npz'),allow_pickle=False) as ref:
            j=ref['arms'].tolist().index(CAP)
            for field in ('p','pred'):
                d[field]=np.concatenate([d[field],ref[field][j:j+1]])
        arrays[t]=d
    assert sum(len(x['ids'])for x in arrays.values())==1067
    return confirm,arrays


def evaluate(z,y,destination,reps):
    dates={t:a['dates'].tolist()for t,a in z.items()}
    scopes={'equal7':list(TASKS),'screened':check()['qualify'],'prior_screen':check()['prior']}
    with patch.multiple(evaluator,ARMS=LABELS,PAIRS=CONTRASTS,PRIMARY=PAIRS,BLOCKS=BLOCKS,VARIANTS=('fixed',)):
        for length in BLOCKS:
            boot=time_blocks(dates,CLOCK,length,reps)
            pieces={}
            for t,d in z.items():
                answer=evaluator.estimates(d,y[t],boot[t])
                pieces[t]=answer
                evaluator.record(destination,t,length,*answer)
            for title,scope in scopes.items():
                a,b,c=zip(*(pieces[t] for t in scope),strict=True)
                evaluator.record(destination,title,length,np.mean(a,axis=0),np.mean(b,axis=0),
                                 np.concatenate(c,axis=1))
            print(utc(),'paired calendar block',length,'done',flush=True)
    assert len(destination['metrics'])==(len(TASKS)+len(scopes))*len(LABELS)
    assert len(destination['paired'])==(len(TASKS)+len(scopes))*len(CONTRASTS)*len(BLOCKS)
    assert sum(bool(r['primary']) for r in destination['paired'])==len(PAIRS)


def effects(out,z,y):
    for t,record in z.items():
        goal=y[t]
        k=record['p'].shape[-1]
        pred=record['pred']
        ballot=np.stack([vote(a,k) for a in pred])
        for left,right in CONTRASTS:
            i,j=LABELS.index(left),LABELS.index(right)
            if right==CAP:
                continue
            a,b=ballot[i],ballot[j]
            fixes=(a==goal)&(b!=goal)
            harms=(a!=goal)&(b==goal)
            docs=(record['article'][i]!=record['article'][j])
            spans=(record['hash'][i]!=record['hash'][j])
            post=(record['p'][i]!=record['p'][j]).any(-1)
            changed=(pred[i]!=pred[j])
            out['changes'].append(dict(task=t,left=left,right=right,n=len(goal),assigned=docs.size,
               document=int(docs.sum()),span=int(spans.sum()),posterior=int(post.sum()),
               individual=int(changed.sum()),votes=int((a!=b).sum()),fixes=int(fixes.sum()),harms=int(harms.sum())))
            if left==MAIN and right in (AUTOMATIC,BASE,INIT,SHUFFLE):
                for m in range(len(goal)):
                    out['trace'].append(dict(task=t,id=record['ids'][m],date=record['dates'][m],
                       left=left,right=right,distinct=int(docs[:,m].sum()),spans=int(spans[:,m].sum()),
                       probabilities=int(post[:,m].sum()),classes=int(changed[:,m].sum()),
                       vote_change=int(a[m]!=b[m]),fix=int(fixes[m]),harm=int(harms[m])))
        for arm in ARMS:
            j=ARMS.index(arm)
            reads=record['article'][j]!=''
            prob=(record['p'][j]!=record['p'][0]).any(-1)
            action=record['request'][j]
            counts=Counter(record['status'][j].ravel().tolist())
            out['use'].append(dict(task=t,arm=arm,n=len(goal),assigned=reads.size,reads=int(reads.sum()),
                distinct_ids=int(reads.any(0).sum()),stop=counts['stop'],empty=counts['empty'],
                first=int((action==INIT).sum()),alternative=int((action==ALT).sum()),invalid=counts['invalid'],
                unchanged=int((~prob).sum()),posterior=int(prob.sum()),missing=0,
                altered=int((pred[j]!=pred[0]).sum()),vote_change=int((ballot[j]!=ballot[0]).sum())))
            assert np.all(~prob|reads)


def checked():
    meta=read(DONE)
    assert meta['freeze']==verify() and meta['references']==sha(REFS)
    for f,h in meta['outputs'].items():
        assert sha(FINAL/f)==h
    return meta


def score():
    if DONE.exists():
        print('verified without scoring again',checked()['utc'])
        return
    start=monotonic()
    seal,z=bank()
    assert read(REFS)['spec']['code']==sha(Path(__file__))
    # cal_labels verifies the ID prefix and reads just the middle fifth of train_y by byte range.
    y={t:cal_labels(t,d['ids']) for t,d in z.items()}
    out=defaultdict(list)
    effects(out,z,y)
    evaluate(z,y,out,B)
    hashes={tag+'.csv':table(FINAL/(tag+'.csv'),v) for tag,v in out.items()}
    publish(DONE,dict(utc=utc(),freeze=seal,references=sha(REFS),calibration=sha(STRENGTH),outputs=hashes,
            seed=SEED,seeds=SEEDS,seconds=monotonic()-start,blocks=BLOCKS,repetitions=B,training_only=True,
            original_test_accessed=False,positions=sum(map(len,y.values())),labels='reused historical calibration'))
    print('saved',checked()['positions'],'matched positions',flush=True)


def synthetic():
    """All statistical paths on fabricated decisions only, without a target reader."""
    sample={}
    y={}
    rng=np.random.default_rng(SEED)
    for t in TASKS:
        k=len(SPEC[t]['classes'])
        n=37
        y[t]=rng.integers(k,size=n)
        p=rng.dirichlet(np.ones(k),size=(len(LABELS),len(SEEDS),n))
        sample[t]=dict(p=p,pred=p.argmax(-1),dates=np.array([f'J{i:02}' for i in range(n)]))
    evaluate(sample,y,defaultdict(list),32)
    print('bootstrap, confusion and paired tests OK on synthetic rows')


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=('register','test','score','check'))
    a=p.parse_args()
    with (OUT/'evaluation.lock').open('a+')as lock:
        flock(lock,LOCK_EX|LOCK_NB)
        if a.job=='register':
            register()
        elif a.job=='test':
            synthetic()
        elif a.job=='score':
            score()
        else:
            print(checked())
