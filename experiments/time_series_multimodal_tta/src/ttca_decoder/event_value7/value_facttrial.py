"""Matched two-by-two request interventions with the original and an equally recalibrated background."""
from value_data import (OUT,SEEDS,TASKS,np,read,Path,sha,table,publish,digest,utc,monotonic,ArgumentParser,Counter)
from value_goal import proposals,result,NAME
from value_actions import execute,DIR
from value_experience import header,held
from value_views import unified,post,BASE,mark
from value_panel import TITLE,posterior,batch
from value_contrast import condition
from value_trials import absent,freeze,review_calibration,strict
from value_calibration import forecast
from value_stop import DATE,CMD
import value_views,value_actions,value_experience

CALIBRATION=(1.,1.5)
ROOT=OUT/'catalogue/action'
WRITTEN='facts_free'
DIRECT='facts_suggestion'
ROUTES=('target','initial',DIRECT,WRITTEN,'history','public','different')


def prior(z,g):
    if g==1.:return z
    q,a=forecast(z,g)
    return dict(z,p=q,pred=a)


def intent(z,names,plan):
    entries=[plan[uid]for uid in z['ids']]
    use=np.array([r['status']=='search'for r in entries])
    offered=np.array([bool(r['candidates'])for r in entries])
    j=names.index(WRITTEN)
    for i,r in enumerate(entries):
        assert r['t']==z['times'][i] and r['id']==z['ids'][i]
        assert use[i]==bool(z['wording'][i,j]) and r['changed']==offered[i]
        if use[i]:assert r['query']==z['wording'][i,j]
    def repeat(x):return np.broadcast_to(x,z['pred'].shape)
    return repeat(use),repeat(offered)


def trials(z,names,proposed,after):
    send,has_offer=intent(z,names,proposed)
    idx=lambda key,keep:np.where(keep,names.index(key),-1)
    current=idx(WRITTEN,send)
    # A forced request after a STOP uses the original untutored question, never an observed fallback.
    force=np.where(send,current,names.index('initial'))
    arms={}
    for power,prefix in zip(CALIBRATION,('raw_','sharp_'),strict=True):
        base=prior(z,power)
        run=lambda what,**kw:execute(base,what,after,**kw)
        full=run(current)
        outputs=dict(prior=absent(base),gated=full,skip_empty=run(idx(WRITTEN,send&has_offer)),
                forced=run(force),no_keep=run(current,guard=False),neither=run(force,guard=False),
                offset=run(current,past=True,align=full),previous=run(current,substitute=True,align=full),
                masked=run(current,mode=TITLE),title=header(base,current),
                instant=run(current,guard=False,fraction=1.))
        np.testing.assert_array_equal(full['request']>=0,send)
        np.testing.assert_array_equal(outputs['masked']['p'],base['p'])
        for key in ROUTES:
            if key==WRITTEN:continue
            j=idx(key,send)
            outputs[key]=run(j)
            outputs[key+'_all']=run(j,guard=False)
            if key in ('target',DIRECT,'history','public'):
                np.testing.assert_array_equal(outputs[key]['request']>=0,send)
        for key,row in outputs.items():
            strict(base,row)
            arms[prefix+key]=row
    return arms


def collect(t,stage):
    z,names=unified(t,stage,(NAME,))
    return trials(z,names,proposals(stage),post(z,stage))


def audit(stage,spec):
    dest=ROOT/stage/'topics.json'
    if dest.exists():
        assert read(dest)['spec']==spec
        return
    start=monotonic()
    rows=[]
    for t in TASKS:
        z,names=unified(t,stage,(NAME,))
        plan=proposals(stage)
        intent(z,names,plan)
        a=names.index(WRITTEN)
        b=names.index(DIRECT)
        c=names.index('initial')
        measures=Counter()
        choices=Counter()
        kinds=Counter()
        for i,uid in enumerate(z['ids']):
            r=plan[uid]
            measures['cases']+=1
            measures[r['status']]+=1
            if r['candidates']:
                _,topic,_,kind,_=r['candidates'][0]
                choices[topic]+=1
                kinds[kind]+=1
            else:measures['no_clue']+=1
            if r['status']!='search':continue
            measures['date']+=int(bool(DATE.search(r['query'])))
            measures['command']+=int(bool(CMD.search(r['query'])))
            measures['changed_terms']+=int(r['different'])
            measures['empty']+=int(not z['doc'][i,a])
            for label,j in (('template',b),('initial',c)):
                for fld in ('doc','passage_id','stream'):
                    measures[label+'_'+fld]+=int(z[fld][i,a]!=z[fld][i,j])
        fields=['cases','search','stop','invalid','no_clue','date','command','changed_terms','empty']
        fields+=[k+'_'+u for k in ('initial','template')for u in ('doc','passage_id','stream')]
        rows.append(dict(task=t,**{k:measures[k]for k in fields},choices=dict(choices),kinds=dict(kinds)))
    print({k:sum(r[k]for r in rows)for k in fields})
    publish(dest,dict(spec=spec,counts=rows,utc=utc(),seconds=monotonic()-start))


def contract(stage):
    return dict(prompts=sha(result(stage)),code=sha(Path(__file__)),gate=sha(DIR/stage/'complete.json'),
            operators=[sha(Path(m.__file__))for m in (value_views,value_actions,value_experience)],
            reads=[sha(mark(stage,k))for k in (BASE,NAME)],powers=list(CALIBRATION))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    stage=p.parse_args().stage
    spec=contract(stage)
    audit(stage,spec)
    freeze('checklist',stage,spec,collect,restrict=False)
    if stage=='cal':review_calibration('checklist')
