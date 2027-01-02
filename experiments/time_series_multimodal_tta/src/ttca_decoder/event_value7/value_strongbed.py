"""Does a previously learned search policy add anything when every arm has the same strong report?"""
from value_topicunion import (OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
    ArgumentParser,CLOSE,prior,PRIMARY,PRIOR,mark,freeze,review_calibration,evaluate,result,pick)
from value_deliverytrial import (MEAN,ADDED,menu,added,source,locate,OUTPUT)
from value_localized import units
from value_family import pairs
import value_topicunion as joint
import value_deliverytrial,value_trials,value_family

TRIAL='strongbed'
BOOK=OUTPUT/'common'
FULL='policy'
AUTO='counterpart'
REAL='original_policy'
REAL_AUTO='original_counterpart'
INDEPENDENT='independent'
SCHEDULE='calendar'
PRIOR_AUTO='prior_independent'
EARLY='early_only'
LATER='late_only'


def substitutions():
    return {FULL:joint.EQUAL,AUTO:joint.MECHANICAL,EARLY:'late_auto_even',LATER:'early_auto_even',
        REAL:joint.MAIN,REAL_AUTO:joint.PEER,INDEPENDENT:'budget_open',SCHEDULE:'service_open',
        'without_sign':joint.TERM,'without_terms':joint.QUESTION,'initial_search':joint.LAUNCH,
        'no_follow_up':joint.REDACT,'feedback_missing':joint.ABSENT,'feedback_displaced':joint.SHIFT,
        'plain':joint.PLAIN}


def direct():
    return [','.join([FULL,PRIOR,PRIMARY,MEAN,AUTO,EARLY,LATER,INDEPENDENT,joint.EQUAL]),
       ','.join([REAL,MEAN,REAL_AUTO,INDEPENDENT,SCHEDULE,joint.MAIN]),AUTO+','+MEAN,INDEPENDENT+','+MEAN]


def secondary():
    return [','.join([REAL,*list(substitutions())[8:]]),'without_sign,without_terms',
        EARLY+','+AUTO,LATER+','+AUTO]


def config(s):
    return dict(stage=s,code=sha(Path(__file__)),seeds=list(SEEDS),seed=SEED,arms=substitutions(),
        immutable=[sha(mark(t,s))for t in (joint.TRIAL,ADDED)],
        records=[sha(root/s/'complete.json')for root in (joint.BOOK,OUTPUT)],
        pairs=direct(),secondary=secondary(),rule=joint.DEFAULT,dependencies=[sha(Path(m.__file__))
               for m in (value_trials,joint,value_deliverytrial,value_family)])


def receipt(t,z,v):
    for j in ('asked','request','observed'):
        assert np.all(v[j]==v[j][:1])
    q=v['request'][0]
    np.testing.assert_equal(q>=0,v['asked'][0])
    terms=menu()[t]['terms']+added(t)
    assert max(q,default=-1)<len(terms)
    size=np.zeros_like(q);got=np.zeros_like(q)
    times=locate(t,z);providers={}
    for i in np.unique(q[q>=0]):
        r=terms[i];sel=q==i
        s=r['service']
        if s not in providers:providers[s]=source(t,s)
        d=providers[s]
        size[sel]=len(r['members'])
        _,got[sel]=units(d,times[sel],r)
        assert np.all(d['when'][times[sel],r['unit']]<z['times'][sel])
    np.testing.assert_equal(got>0,v['observed'][0])
    assert np.all(got<=size)
    return dict(report_calls=int((q>=0).sum()),report_missed=int(((q>=0)&(got==0)).sum()),
         report_capacity=int(size.sum()),report_values=int(got.sum()),
         report_used=int((v['step']>0).any(0).sum()))


def costs(f,t):
    ref=read(f/'complete.json')
    assert ref['predictions']==sha(mark(joint.TRIAL,f.name))
    p=f/'complete.csv'
    assert sha(p)==ref['table']
    rows=read(f/(t+'.json'))
    saved={r['arm']:r for r in joint.csv.DictReader(p.read_text().splitlines())if r['task']==t}
    for k,d in rows.items():assert saved[k]=={a:str(v)for a,v in d.items()}
    return rows


def change(v,x):
    return int((v['p']!=x['p']).any((0,2)).sum()),int((v['pred']!=x['pred']).any(0).sum())


def suite(t,s):
    a=result(joint.TRIAL,t,s);b=result(ADDED,t,s)
    z=prior(t,s)
    for d in (a,b):
        for k in ('ids','ix','times'):np.testing.assert_equal(a[k],d[k])
        for k in ('p','pred'):np.testing.assert_equal(pick(d,PRIMARY)[k],z[k])
    out={k:pick(a,k)for k in (PRIOR,PRIMARY,joint.MAIN,joint.EQUAL,joint.PEER,joint.MECHANICAL)}
    out[PRIOR_AUTO]=pick(a,'budget_open')
    common=out[MEAN]=pick(b,MEAN)
    previous=costs(joint.BOOK/s,t);bill={}
    addon=receipt(t,z,common)
    for k,name in substitutions().items():
        x=pick(a,name);v=joint.combine(z,x,common)
        out[k]=v
        off=np.all(z['p']==x['p'],axis=-1)
        np.testing.assert_equal(v['p'][off],common['p'][off])
        use,changed=change(v,common)
        received,amended=change(v,x)
        r=previous[name]
        bill[k]=dict(task=t,arm=k,previous=name,n=len(z['ids']),earlier=r['total'],**addon,
            total=r['total']+addon['report_calls'],news=r['news'],posts=r['posts'],cells=r['cells'],
            scans=r['scans'],words=r['words'],changed=changed,modified=use,
            added_on_previous=received,flipped_on_previous=amended)
    for k in (AUTO,EARLY,LATER,REAL,REAL_AUTO):
        for field in ('total','cells','scans','words'):
            assert bill[k][field]==bill[FULL][field]
        if k not in (REAL,REAL_AUTO):
            for field in ('news','posts'):assert bill[k][field]==bill[FULL][field]
    file=BOOK/s/(t+'.json')
    if not file.exists():publish(file,bill)
    assert read(file)==bill
    return out


def run(s):
    if s=='compare':evaluate(TRIAL,'main',direct());return
    if s=='secondary':evaluate(TRIAL,'extra',secondary());return
    tic=monotonic();cfg=config(s)
    pairs(direct());pairs(secondary())
    freeze(TRIAL,s,cfg,suite,False)
    f=BOOK/s/'complete.json'
    if not f.exists():
        rows=[x for t in TASKS for x in read(f.parent/(t+'.json')).values()]
        publish(f,dict(config=cfg,predictions=sha(mark(TRIAL,s)),table=table(f.with_suffix('.csv'),rows),
                   utc=utc(),seconds=monotonic()-tic))
    d=read(f)
    assert cfg==d['config']and d['predictions']==sha(mark(TRIAL,s))and d['table']==sha(f.with_suffix('.csv'))
    if s==CLOSE:review_calibration(TRIAL)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('cal','review','compare','secondary'))
    run(p.parse_args().stage)
