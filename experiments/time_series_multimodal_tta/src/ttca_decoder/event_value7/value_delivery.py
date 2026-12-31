"""Use the same public archive for each one-query intervention, including the zero-request and zero-change actions."""
from value_after import (SPLITS,TASKS,SEED,SEEDS,HOME,Path,np,OUT,source_free,BASE,read,sha,archive,action,
          strict,answer,absent,views,basis,freeze,review_calibration,ArgumentParser,require,
          manifest,TARGET,location,dest,NAME)
from value_opening import SOURCES
from value_trials import result,pick,mark as report
from value_freshtrial import NAME as PRIOR
from value_panel import batch
import value_mission
import value_after
import value_opening

TRIAL='mission'
STEPS=(*SOURCES,NAME)
METHODS=('accept','local','conditional','additional','fraction')
MAIN=('history','target','public','initial','different','experience_history_automatic',
      'experience_history_free','facts_suggestion','facts_free','constraint_auto','mission_template',
      'mission_prototype','mission_compose','mission_expand','mission_unfiltered','mission_permutation','mission_identity')


def inputs(stage):
    return dict(code=sha(Path(__file__)),premises=require(),learned=sha(TARGET),rule=sha(Path(value_after.__file__)),
       spelling=sha(Path(value_mission.__file__)),design=basis(stage,STEPS),writer=sha(dest(stage)),
       decoder=sha(Path(value_opening.__file__)),older=sha(report(PRIOR,stage)),
       guidance=sha(location(stage)),guides=list(MAIN),strength=value_after.STRENGTH,mix=value_after.BAND)


def schedules(z,t,stage):
    data=[r for r in archive(stage)['rows']if r['task']==t]
    assert list(z['ids'])==[r['id']for r in data]
    return {mode:np.array([r['group'][mode]['request']for r in data])for mode in value_mission.BASELINE}


def previous(t,stage,suite):
    all_=result(PRIOR,t,stage)
    np.testing.assert_array_equal(all_['ids'],batch(t,stage)['ids'])
    for name in ('recent_public_combined','recent_different_combined','recent_history_combined'):
        assert name in all_['arms']
        suite[name]=pick(all_,name)


def generate(t,stage):
    z,names,facts=views(t,stage,STEPS)
    schedules_=schedules(z,t,stage)
    regular=schedules_['events']
    frozen=absent(z)
    suite={'routine':frozen}
    previous(t,stage,suite)
    for request in MAIN:
        pos=names.index(request)
        available=z['status'][:,pos]!='stop'
        def run(prefix,pre,extra=False):
            active=available&pre
            after,_=answer(t,stage,z,facts,pos,active)
            for how in METHODS if extra else ('accept','conditional'):
                suite[prefix+'_'+how]=after[how]
            if extra:
                # Subject matter and issuance metadata are retained. All body-derived scores are hidden.
                suite[prefix+'_header']=action(z,pos,facts,'title',rows=active)
                suite[prefix+'_hidden']=after['retain']
                suite[prefix+'_text']=action(z,pos,facts,'recent',rows=active)
                hybrid=action(z,pos,facts,'innovation',.5,rows=active,backup='recent')
                suite[prefix+'_hybrid']=hybrid
                old,_=answer(t,stage,z,facts,pos,active,variant='prior')
                suite[prefix+'_lagged']=old['conditional']
                suite[prefix+'_oldforce']=old['accept']
        run(request,regular,True)
        run(request+'_all',True)
        if request in ('mission_permutation','mission_identity','mission_unfiltered'):
            run(request+'_own',schedules_[request.split('_')[-1]])
        if request in ('target','history','public','experience_history_automatic'):
            full,_=answer(t,stage,z,facts,pos,available)
            suite[request+'_strong']=full['fraction']
            suite[request+'_reader']=action(z,pos,facts,'recent',rows=available)
            suite[request+'_mixed']=action(z,pos,facts,'innovation',.5,rows=available,backup='recent')
    for k,v in suite.items():
        if k.startswith('recent_'):continue
        strict(z,v)
    return suite


def main(stage):
    freeze(TRIAL,stage,inputs(stage),generate,restrict=False)
    if stage=='cal':review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=SPLITS)
    main(p.parse_args().stage)
