"""Are the proposed words, today's facts, or the estimate of the reader's past bias responsible?"""
from value_delivery import (TRIAL as OLD,STEPS,SPLITS,schedules,views,action,basis,TASKS,SEEDS,SEED,
         OUT,Path,read,sha,np,freeze,review_calibration,report,strict,pick,result,ArgumentParser)
from value_opening import SCALE,MIX,revision,condition,posterior,choose
from value_memory import lookup
from value_data import monotonic,utc,publish,table
import value_delivery

TRIAL='attribution'
OPTIONS={'learn':'experience_history_free','template':'experience_history_automatic',
      'shuffle':'experience_randomize_free','shuffled_template':'experience_randomize_automatic',
      'plain':'initial','author':'mission_compose','literal':'mission_template','generic':'public',
      'summary':'history','subject':'target','fact':'facts_free'}
SAVED=('routine','recent_different_combined','recent_public_combined','experience_history_automatic_reader',
       'mission_compose_accept','mission_compose_conditional')


def receipt(stage):
    return dict(arms=OPTIONS,previous=sha(report(OLD,stage)),reader=basis(stage,STEPS),
             code=sha(Path(__file__)),schedule=sha(Path(value_delivery.__file__)),strength=SCALE,
             mixing=MIX)


def replay(z,col,schedule,mode):
    # All perturbations use the same committed query at exactly the same clock.
    asked,issued,seen=choose(z,col,schedule)
    found,hist,now,old=lookup(z,issued)
    assert np.array_equal(seen,found)
    last=np.searchsorted(z['times'],z['times'],side='left')
    previous=(last>0)&found[:,np.maximum(0,last-1)]
    versions=dict(contrast=hist+MIX*(now-hist),historical=hist,
             stale=hist+MIX*(old-hist),innovation=MIX*(now-hist),
             opposite=hist-MIX*(now-hist),fresh=now,zero=np.zeros_like(now),
             paired=hist+MIX*(now-hist),past=hist+MIX*(old-hist))
    keep=found&(previous if mode in ('paired','past')else True)
    d=revision(z['p'],versions[mode]*SCALE,1.)
    step=np.where(keep&(np.ptp(d,axis=-1)>0),SCALE,0.)
    q=condition(z['p'],d,step>0)
    record=dict(p=q,pred=posterior(z,q),asked=asked,request=issued,observed=seen,step=step)
    strict(z,record)
    return record


def build(t,stage):
    z,names,facts=views(t,stage,STEPS)
    schedules_=schedules(z,t,stage)
    active=schedules_['events']
    earlier=result(OLD,t,stage)
    np.testing.assert_array_equal(z['ids'],earlier['ids'])
    out={k:pick(earlier,k)for k in SAVED}
    for short,label in OPTIONS.items():
        col=names.index(label)
        may=z['status'][:,col]!='stop'
        for mode in ('contrast','stale','historical','innovation','opposite','paired','past','fresh','zero'):
            if mode=='contrast'and label+'_text'in earlier['arms']:
                previous=pick(earlier,label+'_text')
                out[short]=previous
                continue
            key=short if mode=='contrast'else short+'_'+mode
            out[key]=replay(z,col,active&may,mode)
        if label+'_header'in earlier['arms']:title=pick(earlier,label+'_header')
        else:title=action(z,col,facts,'title',rows=active&may)
        out[short+'_header']=title
        if label+'_reader'in earlier['arms']:all_=pick(earlier,label+'_reader')
        else:all_=replay(z,col,may,'contrast')
        out[short+'_all']=all_
        out[short+'_undirected']=replay(z,col,schedules_['identity']&may,'contrast')
        out[short+'_shuffle_stop']=replay(z,col,schedules_['permutation']&may,'contrast')
        out[short+'_all_historical']=replay(z,col,may,'historical')
        for key in (short,short+'_stale',short+'_historical',short+'_header',short+'_zero'):
            strict(z,out[key])
            np.testing.assert_array_equal(out[short]['request'],out[key]['request'])
        np.testing.assert_array_equal(out[short+'_zero']['p'],z['p'])
    return out


def details(stage):
    start=monotonic()
    f=report(TRIAL,stage)
    path=f.parent/'requests.json'
    if path.exists():
        assert read(path)['source']==sha(f)
        return
    assert not (OUT/'frozen.json').exists()
    rows=[]
    for t in TASKS:
        z,names,facts=views(t,stage,STEPS)
        d=result(TRIAL,t,stage)
        map_=schedules(z,t,stage)['events']
        main=pick(d,'learn')
        focal=names.index(OPTIONS['learn'])
        for key,label in OPTIONS.items():
            item=pick(d,key)
            col=names.index(label)
            status=z['status'][:,col]
            req=item['request'][0]>=0
            received=item['observed'][0]
            comparable=main['observed'][0]&received
            assert len(req)==len(map_)
            rows.append(dict(task=t,arm=key,n=len(req),skip=int((~map_).sum()),abstain=int((map_&(status=='stop')).sum()),
                   invalid=int((map_&(status=='invalid')).sum()),requests=int(req.sum()),empty=int((req&~received).sum()),
                   returned=int(received.sum()),same_document=int(np.sum(comparable&(z['doc'][:,col]==z['doc'][:,focal]))),
                   same_passage=int(np.sum(comparable&(z['passage_id'][:,col]==z['passage_id'][:,focal]))),
                   measured=int((received&facts['matched'][:,col]).sum()),common=int(comparable.sum()),
                   unique=len(set(z['wording'][req,col])),versions=len(set(z['doc'][received,col])),
                   no_update=int((received&~np.any(item['p']!=z['p'],axis=(0,-1))).sum()),
                   decisions=int(np.any(item['pred']!=z['pred'],axis=0).sum())))
    publish(path,dict(source=sha(f),table=table(path.with_suffix('.csv'),rows),utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=SPLITS)
    stage=p.parse_args().stage
    freeze(TRIAL,stage,receipt(stage),build,restrict=False)
    if stage=='cal':review_calibration(TRIAL)
    details(stage)
