"""One common scoring pass for the locked primary and the separately registered direct generation study."""
from replay_data import (OUT, FROZEN, TASKS, SEEDS, SEED, Path, utc, read, sha, digest, publish, np,
                         table, monotonic, defaultdict, ArgumentParser, flock, LOCK_EX, LOCK_NB)
import replay_score as main
from replay_predict import STRENGTH
from replay_plan import BLOCKS,B,ARMS
from write_direct import (ADDED,COMPARISONS,OTHER_PAIRS,EXTRA,EXTRA_FREEZE,plan,merge,QUERIES)
from read_direct import PATH,RESPONSES,MARK
from check_base import cal_labels
from unittest.mock import patch
from contextlib import contextmanager

JOINED=(*ARMS,*ADDED)
CONTRASTS=(*main.CONTRASTS,*COMPARISONS,*OTHER_PAIRS)
LOCK=EXTRA/'joint.json'


def version():
    here=Path(__file__).resolve().parent
    return dict(extra=plan(),reference=sha(main.REFS),main=sha(Path(main.__file__)),
         reader=sha(here/'read_direct.py'),join=sha(Path(__file__)),arms=JOINED,contrasts=CONTRASTS,
         note='Primary six hypotheses unchanged. Generation contrasts use the larger secondary family, '
         'all arms use identical time blocks and a single set of historical training responses.')


def register():
    spec=version()
    if not LOCK.exists():
        assert not main.DONE.exists() and not FROZEN.exists() and not EXTRA_FREEZE.exists()
        publish(LOCK,dict(spec=spec,utc=utc()))
    assert digest(read(LOCK)['spec'])==digest(spec)
    return sha(LOCK)


@contextmanager
def all_arms():
    # Keep the original six primary estimates and their adjustment. Extend only the secondary family.
    with patch.multiple(main,ARMS=JOINED,LABELS=(*JOINED,main.CAP),CONTRASTS=CONTRASTS):
        yield


def combine(primary,extra):
    for name in ('ids','times','dates','end','seeds'):
        np.testing.assert_array_equal(primary[name],extra[name])
    assert extra['arms'].tolist()==list(ADDED) and primary['arms'].tolist()==list(ARMS)
    for name in ('pred','p'):
        a=primary[name]
        assert len(a)==len(ARMS)+1
        primary[name]=np.concatenate([a[:-1],extra[name],a[-1:]])
    for name in ('article','hash','request','status','key','arms','weights'):
        primary[name]=np.concatenate([primary[name],extra[name]])
    assert primary['arms'].tolist()==list(JOINED)
    return primary


def inputs():
    stamp=register()
    key,arrays=main.bank()
    merge()
    seal=read(EXTRA_FREEZE)
    assert not seal['test'] and seal['spec']['strength']==sha(STRENGTH)
    assert seal['spec']['search']==sha(PATH) and seal['spec']['reading']==sha(RESPONSES)
    assert read(PATH)['spec']['groups']==sha(QUERIES) and read(PATH)['spec']['index']==sha(MARK)
    assert read(RESPONSES)['spec']['search']==sha(PATH)
    assert seal['audit']==sha(EXTRA/'audit.csv')
    for t,base in arrays.items():
        path=EXTRA/'forecasts'/(t+'.npz')
        assert sha(path)==seal['files'][t]
        with np.load(path,allow_pickle=False) as f:
            arrays[t]=combine(base,dict(f))
    return dict(freeze=key,extra_freeze=sha(EXTRA_FREEZE),joint=stamp,references=sha(main.REFS)),arrays


def check():
    meta=main.checked()
    assert meta['extra_freeze']==sha(EXTRA_FREEZE) and meta['joint']==register()
    assert meta['positions']==1067 and meta['training_only'] and not meta['original_test_accessed']
    return meta


def score():
    if main.DONE.exists():
        print(check())
        return
    start=monotonic()
    pins,z=inputs()
    # This is the only read of replay outcomes. Neither a test split nor the final training fifth is read.
    y={t:cal_labels(t,d['ids']) for t,d in z.items()}
    results=defaultdict(list)
    with all_arms():
        main.effects(results,z,y)
        main.evaluate(z,y,results,B)
    files={k+'.csv':table(main.FINAL/(k+'.csv'),rows)for k,rows in results.items()}
    publish(main.DONE,dict(**pins,outputs=files,calibration=sha(STRENGTH),seed=SEED,seeds=SEEDS,blocks=BLOCKS,
       repetitions=B,positions=sum(map(len,y.values())),training_only=True,original_test_accessed=False,
       labels='reused historical training calibration',methods=len(JOINED)+1,utc=utc(),seconds=monotonic()-start))
    print('joint replay complete',check(),flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('job',choices=('register','test','score','check'))
    arg=p.parse_args()
    with (OUT/'evaluation.lock').open('a+')as g:
        flock(g,LOCK_EX|LOCK_NB)
        if arg.job=='register':
            print(register())
        elif arg.job=='test':
            with all_arms():
                main.synthetic()
        elif arg.job=='score':
            score()
        else:
            print(check())
