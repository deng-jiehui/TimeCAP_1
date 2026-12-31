"""Factor topic retention, free wording, the learned search decision, and refusal after reading."""
from value_data import (OUT,TASKS,SEEDS,np,Path,read,sha,table,utc,publish,monotonic,ArgumentParser,digest,Counter)
from value_protected import NAME,decisions,manifest
from value_facttrial import WRITTEN,DIRECT,prior,intent
from value_fulfillment import declared,proposals,move
from value_experience import header,held
from value_actions import execute,DIR
from value_views import BASE,mark,unified,post
from value_trials import strict,absent,freeze,review_calibration
from value_panel import TITLE
from value_soft import choices,file
import value_fulfillment,value_actions

POLICIES=('facts',NAME)
NEW=[NAME+'_'+s for s in ('protected','untaught','auto','permuted')]
MAIN=NEW[0]
ALL=[MAIN,'target','initial',DIRECT,WRITTEN,*NEW[1:],'public','history','different']
ROOT=OUT/'catalogue/constraint'
POWER=1.5


def schedule(z,names,stage):
    writers,clues=intent(z,names,proposals(stage))
    willingness=choices(z,stage,'joint')>=0
    return dict(learned=willingness&writers,full=writers,only_cue=clues&writers)


def schedule_free(z,names,stage):
    # Use all attempted cases including explicit skips and invalid requests to report costs.
    t=z['ids'].shape[0]
    assert t>0
    m=names.index(MAIN)
    return np.broadcast_to(z['wording'][:,m]!='',z['pred'].shape).copy()


def compare(t,stage,soft):
    z,names=unified(t,stage,POLICIES)
    active=schedule(z,names,stage)['learned']if soft else schedule_free(z,names,stage)
    post_scores=post(z,stage)
    base=prior(z,POWER)
    def position(tag):return np.where(active,names.index(tag),-1)
    def test(tag,**kwargs):return execute(base,position(tag),post_scores,**kwargs)
    current=test(MAIN)
    primary=position(MAIN)
    np.testing.assert_array_equal(current['request']>=0,active)
    results=dict(prior=absent(base),agent=current,raw=execute(z,primary,post_scores),
             raw_unfiltered=execute(z,primary,post_scores,guard=False),
             current=test(MAIN,guard=False,fraction=1.),title=header(base,primary),zero=test(MAIN,mode=TITLE),
             yesterday=test(MAIN,substitute=True,align=current),past=test(MAIN,past=True,align=current))
    if soft:
        control=choices(z,stage,'shuffle')>=0
        results['shuffle_schedule']=execute(base,np.where(control,names.index(MAIN),-1),post_scores)
    else:
        allowed=intent(z,names,proposals(stage))[1]
        results['no_empty']=execute(base,np.where(allowed,primary,-1),post_scores)
    for key in ALL:
        if key!=MAIN:
            results[key]=test(key)
            if key in ('target','public',DIRECT,'history',NEW[2]):
                np.testing.assert_array_equal(results[key]['request']>=0,active)
        results[key+'_all']=test(key,guard=False)
    for tag,item in results.items():strict(z if tag.startswith('raw')else base,item)
    np.testing.assert_array_equal(results['zero']['p'],base['p'])
    return results


def field_only(t,stage,rows):
    z,names=unified(t,stage,POLICIES)
    interest=np.array([bool(proposals(stage)[u]['candidates'] and
           proposals(stage)[u]['candidates'][0][3]=='measurement')for u in z['ids']])
    base=prior(z,POWER)
    suite=dict(prior=absent(base))
    for key in NEW:
        j=names.index(key)
        active=interest&(z['wording'][:,j]!='')
        cost,delta=declared(t,stage,z,names,j)
        tags='measurement measurement_topic measurement_present used phrase phrase_topic phrase_present'.split()
        rows.append(dict(task=t,query=key,**{k:cost[k]for k in tags}))
        suite[key]=move(base,j,delta,1.,active)
        suite[key+'_stale']=move(base,j,delta,1.,active,True)
    return suite


def audit(stage,source):
    tic=monotonic()
    dest=ROOT/stage/'audit.json'
    if dest.exists():
        assert read(dest)['spec']==source
        return
    assert not (OUT/'frozen.json').exists()
    roster={r['id']:r for r in decisions(stage)}
    cases=[]
    for t in TASKS:
        z,names=unified(t,stage,POLICIES)
        j=names.index(MAIN)
        for i,uid in enumerate(z['ids']):
            query=z['wording'][i,j]
            cue=roster[uid]['cue']
            assert not query or query.startswith(cue)
        for k in ALL[1:]:
            i=names.index(k)
            total=lambda key:int((z[key][:,i]!=z[key][:,j]).sum())
            cases.append(dict(task=t,against=k,opportunities=len(z['ids']),
                 same_body_new_doc=int(((z['doc'][:,i]!=z['doc'][:,j])&(z['passage_id'][:,i]==z['passage_id'][:,j])).sum()),
                 changes=total('wording'),publication=total('doc'),passage=total('passage_id'),topic=total('stream')))
    rows=[]
    freeze('bound_quantity',stage,source,lambda t,s:field_only(t,s,rows),False)
    if len(rows)!=len(TASKS)*len(NEW):
        complete=[]
        for t in TASKS:field_only(t,stage,complete)
        rows=complete
    for q in NEW:
        print(q,{f:sum(r[f]for r in rows if r['query']==q) for f in rows[0] if f not in ('query','task')})
    publish(dest,dict(spec=source,files={k:table(dest.parent/(k+'.csv'),d)
                   for k,d in [('audit',rows),('switches',cases)]},utc=utc(),seconds=monotonic()-tic))
    if stage=='cal':review_calibration('bound_quantity')


def run(stage,soft):
    name='bound_soft'if soft else 'bound'
    spec=dict(code=sha(Path(__file__)),operator=sha(Path(value_actions.__file__)),
      measure=sha(Path(value_fulfillment.__file__)),prompts=sha(manifest(stage)),
      panels={k:sha(mark(stage,k))for k in (BASE,*POLICIES)},power=POWER,
      gate=sha(DIR/stage/'complete.json'),training=[sha(file(stage,m,s))for m in ('joint','shuffle')for s in SEEDS]if soft else [])
    if not soft:audit(stage,spec)
    freeze(name,stage,spec,lambda t,s:compare(t,s,soft),False)
    if stage=='cal':review_calibration(name)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    p.add_argument('--soft',action='store_true')
    a=p.parse_args()
    run(a.stage,a.soft)
