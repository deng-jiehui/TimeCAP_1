"""Hold search opportunities fixed while changing only the proposed words. Include invalid outputs."""
from value_data import (OUT,Path,np,sha,digest,utc,ArgumentParser,read,SEEDS,TASKS,publish,table,monotonic)
from value_agent import ask
from value_panel import batch,PROMPTS
from value_trials import absent,freeze,review_calibration,mark
from value_actions import execute,result,config,DIR
from value_trees import project
from value_extend import augment,reading,manifest,hits
from value_lessons import MODES
import value_trees
import value_extend


def comparisons(z,policy,post,forced,learned):
    generated=len(PROMPTS)+np.arange(len(SEEDS))[:,None]
    all_out=np.broadcast_to(generated,learned.shape)
    active=learned>=0
    selected=np.where(active,generated,-1)
    assert post.shape[2]==z['doc'].shape[1]
    observed=z['wording'][np.arange(learned.shape[1]),all_out]!=''
    run=lambda r,**kw:execute(z,r,post,**kw)
    out=dict(fixed=absent(z),new_matched=run(selected),old_matched=run(learned),
        old_first_matched=run(np.where(active,2,-1)),auto_matched=run(np.where(active,1,-1)),
        history_matched=run(np.where(active,0,-1)),
        new=run(all_out),old=run(forced),original=run(np.full_like(forced,2)),
        automatic=run(np.full_like(forced,1)),history=run(np.full_like(forced,0)),
        # For network-model STOP or malformed wording keep the original prediction.
        new_unrestricted=run(all_out,guard=False),old_unrestricted=run(forced,guard=False),
        original_unrestricted=run(np.full_like(forced,2),guard=False),
        automatic_unrestricted=run(np.full_like(forced,1),guard=False),
        new_fresh=run(all_out,guard=False,fraction=1.),original_fresh=run(np.full_like(forced,2),guard=False,fraction=1.),
        automatic_fresh=run(np.full_like(forced,1),guard=False,fraction=1.))
    out['same_valid_first']=run(np.where(observed,2,-1))
    out['same_valid_automatic']=run(np.where(observed,1,-1))
    out['same_valid_old']=run(np.where(observed,forced,-1))
    out['same_valid_history']=run(np.where(observed,0,-1))
    out['new_lag']=run(all_out,substitute=True,align=out['new'])
    out['new_offset']=run(all_out,past=True,align=out['new'])
    assert np.array_equal(out['new']['request']>=0,observed)
    np.testing.assert_array_equal(out['new_matched']['asked'],active)
    return out


def collection(t,stage,mode):
    augmented=augment(stage,mode)[t]
    z=batch(t,stage)
    before=result(t,stage)
    post=project(augmented,DIR/stage,config(stage))
    np.testing.assert_array_equal(before['post'],post[:,:,:len(PROMPTS)])
    return comparisons(augmented,mode,post,ask(z,stage,key='forced'),ask(z,stage))


def differences(stage,mode,name):
    path=mark(name,stage).parent/'language.json'
    if path.exists():return
    items=[]
    for t in TASKS:
        z=augment(stage,mode)[t]
        for s,seed in enumerate(SEEDS):
            j=len(PROMPTS)+s
            for a,k in enumerate(PROMPTS):
                same=z['wording'][:,j]==z['wording'][:,a]
                ok=z['wording'][:,j]!=''
                both=(z['doc'][:,j]!='')&(z['doc'][:,a]!='')
                different=z['passage_id'][:,j]!=z['passage_id'][:,a]
                assert not np.any(same&different)
                items.append(dict(task=t,seed=seed,compared_with=k,n=len(ok),same_query=same.sum(),
                             stop=(z['status'][:,j]=='stop').sum(),invalid=(z['status'][:,j]=='invalid').sum(),
                             empty=(z['status'][:,j]=='empty').sum(),issued=ok.sum(),
                             both=both.sum(),changed_passage=(both&different).sum()))
    publish(path,dict(table=table(path.with_suffix('.csv'),items),inputs=sha(mark(name,stage)),utc=utc()))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=['cal','review'])
    p.add_argument('mode',choices=MODES)
    stage,mode=vars(p.parse_args()).values()
    name='language_'+mode
    spec=dict(reader=sha(reading(stage,mode)),q=sha(manifest(stage,mode)),hits=sha(hits(stage,mode)),
        actions=sha(mark('joint',stage)),words=sha(Path(__file__)),projection=sha(Path(value_trees.__file__)),
        storage=sha(Path(value_extend.__file__)),focus='joint schedule, with direct outputs retained even if invalid')
    freeze(name,stage,spec,lambda t,s:collection(t,s,mode))
    differences(stage,mode,name)
    if stage=='cal':review_calibration(name)
