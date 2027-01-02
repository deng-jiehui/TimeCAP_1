"""Train a decision to keep after receipt. Raw data and forecast-only control share the same read order."""
from value_acceptance import (ROOM,CREDIT,MAIN,SHORT,MODES,STAGES,TRAIN,CLOSE,Path,sha,read,digest,publish,
      current,messages,ArgumentParser,GAIN,PERMUTE,FIX,np,catalog,SEEDS,SEED,TASKS,utc,table,monotonic)
from value_contraststore import Store,note,RAW,indices
from value_actionplan import ORDER,reserved
import value_contraststore,value_acceptance

NAMES={m:'keep_'+m for m in MODES}
LEARN=(GAIN,FIX,PERMUTE)
PREFLIGHT=ROOM/'preflight.json'


def model(mode):
    assert mode in MODES
    declaration=dict(stage=mode,table=sha(CREDIT),code=sha(Path(__file__)),content=sha(Path(value_acceptance.__file__)))
    return Store(NAMES[mode],declaration,ROOM/(mode+'.json'))


def batches(mode):
    return {s:messages(s,mode)for s in STAGES}


def proof():
    return dict(store=sha(Path(value_contraststore.__file__)),codes=[model(m).defs for m in MODES],
        arms=list(LEARN),seeds=list(SEEDS),seed=SEED)


def initial():
    tic=monotonic();spec=proof()
    if PREFLIGHT.exists():assert read(PREFLIGHT)['spec']==spec;return
    tests={};m=current()
    for k in MODES:
        items,groups=indices(batches(k))
        for s in STAGES:
            assert len(groups[s])==len(m['entries'][s])and all(len(q)==2 for q in groups[s])
        tests[k]=dict(prompts=len(items),ordered=digest(items),keys=digest(groups))
        print(utc(),k,len(items),flush=True)
    assert len(set(r['keys']for r in tests.values()))==len(tests)
    publish(PREFLIGHT,dict(spec=spec,tests=tests,seconds=monotonic()-tic,utc=utc()))


def args():
    v=current()
    return v['plans'],v['returns'],LEARN


def predictions(mode):
    assert read(PREFLIGHT)['spec']==proof()
    return model(mode).scores(*args())


def main():
    parser=ArgumentParser()
    parser.add_argument('stage',choices=('preflight','capture','train'))
    parser.add_argument('mode',choices=MODES,nargs='?')
    parser.add_argument('--physical',type=int,choices=(0,1))
    a=parser.parse_args()
    if a.stage=='preflight':
        assert a.mode is None and a.physical is None
        initial()
        return
    assert a.mode in MODES and a.physical is not None
    assert read(PREFLIGHT)['spec']==proof()
    processor=model(a.mode)
    if a.stage=='capture':
        processor.capture(batches(a.mode),a.physical)
        status=processor.ready()
        assert digest(status['index'])==read(PREFLIGHT)['tests'][a.mode]['keys']
    else:
        reserved()
        processor.train(*args(),a.physical)


if __name__=='__main__':main()
