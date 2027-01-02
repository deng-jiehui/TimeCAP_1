"""Post hoc, training calibration only. Cross purchase and shrinkage with the actual matched return."""
from value_daytest import (np,TASKS,SEED,SEEDS,read,sha,Path,monotonic,ArgumentParser,mark,result,pick,
        align,training,patch,factorial,value_pairs,evaluator,DIAGNOSE,TRIAL,PAST,MEAN,FULL,PEER,MUST,
        MATCH_FORCE,ALWAYS,SPEND,AUTOALL,FULL_AUTO,IMPOSE,OVER,BLOCKS,REPS,CLOSE,save_summary)
import value_daytest

COMPARABLE='if_submitted_auto_no_shrink'
BOUGHT='if_paid_auto_no_shrink'
POLICY='same_fallback'
UNIFORM='same_fallback_no_shrink'
CELLS={'paid':(PEER,BOUGHT,FULL,ALWAYS),'valid':(MATCH_FORCE,COMPARABLE,MUST,SPEND),
       'fallback':(AUTOALL,FULL_AUTO,POLICY,UNIFORM),'question_backup':(AUTOALL,FULL_AUTO,IMPOSE,OVER)}
EFFECTS={'author':(-.5,-.5,.5,.5),'full_weight':(-.5,.5,-.5,.5),'interaction':(1.,-1.,-1.,1.)}
COMPARE=tuple(dict.fromkeys((g[i],g[j])for g in CELLS.values()for i,j in ((3,1),(3,2),(1,0),(2,0))))
EXTRA=((SPEND,MEAN),(OVER,MEAN),(UNIFORM,MEAN),(POLICY,MEAN),(OVER,UNIFORM))
ARMS=tuple(dict.fromkeys(k for g in (*COMPARE,*EXTRA)for k in g))
PATH=DIAGNOSE/TRIAL/'acceptance_check'


def splice(w,a,b):
    assert w.dtype==bool and w.ndim==1
    assert a['p'].shape==b['p'].shape and a['pred'].shape==b['pred'].shape
    assert len(w)==a['p'].shape[1]
    return dict(p=np.where(w[None,:,None],a['p'],b['p']),pred=np.where(w[None],a['pred'],b['pred']))


def same(a,b):
    for k in ('p','pred'):np.testing.assert_array_equal(a[k],b[k])


def supply(t):
    d=result(TRIAL,t,CLOSE)
    f=PAST/CLOSE/(t+'.json')
    n=read(PAST/CLOSE/'complete.json')
    assert n['files'][t]==sha(f)and read(f)['sha']==sha(f.with_suffix('.npz'))
    with np.load(f.with_suffix('.npz'),allow_pickle=False)as q:
        np.testing.assert_equal(q['ids'],d['ids'])
        i=q['arms'].tolist().index
        slots=q['slots'].astype(bool)
        ids=q['q']
        cost=q['cost']
        paid,valid,eligible=(slots[i(k)]for k in (FULL,MUST,IMPOSE))
        assert not paid[~valid].any() and not valid[~eligible].any()
        for action,auto,gate in [(FULL,PEER,paid),(MUST,MATCH_FORCE,valid),(IMPOSE,AUTOALL,eligible)]:
            np.testing.assert_equal(slots[i(auto)],gate)
            np.testing.assert_equal(ids[i(auto),gate],ids[i(FULL_AUTO),gate])
            np.testing.assert_equal(cost[i(action),gate],cost[i(FULL_AUTO),gate])
        for a,b,w in [(FULL,MUST,paid),(MUST,IMPOSE,valid),(ALWAYS,SPEND,paid),(SPEND,OVER,valid)]:
            np.testing.assert_equal(ids[i(a),w],ids[i(b),w])
    a={k:pick(d,k)for k in ARMS if k in d['arms']}
    for k,w in [(PEER,paid),(MATCH_FORCE,valid)]:same(a[k],splice(w,a[AUTOALL],a[MEAN]))
    same(a[SPEND],splice(valid,a[OVER],a[MEAN]))
    same(a[MUST],splice(valid,a[IMPOSE],a[MEAN]))
    a[COMPARABLE]=splice(valid,a[FULL_AUTO],a[MEAN])
    a[BOUGHT]=splice(paid,a[FULL_AUTO],a[MEAN])
    a[POLICY]=splice(valid,a[MUST],a[AUTOALL])
    a[UNIFORM]=splice(valid,a[SPEND],a[FULL_AUTO])
    return align(d,{k:a[k]for k in ARMS}),training(t)[d['ix']]


def run():
    tic=monotonic();f=PATH/'complete.json'
    spec=dict(stage=CLOSE,trial=TRIAL,program=sha(Path(__file__)),seed=SEED,seeds=list(SEEDS),
             cells={k:list(v)for k,v in CELLS.items()},direct=[list(v)for v in COMPARE+EXTRA],
             inputs=sha(mark(TRIAL,CLOSE)),record=sha(PAST/CLOSE/'complete.json'),blocks=list(BLOCKS),
             bootstrap=REPS,purpose='post hoc reuse of frozen responses, exploratory only',
             code=[sha(Path(m.__file__))for m in (value_daytest,factorial,value_pairs,evaluator)])
    if f.exists():
        v=read(f);assert v['spec']==spec
        for k,s in v['files'].items():assert sha(PATH/(k+'.csv'))==s
        return
    a={};y={}
    for t in TASKS:a[t],y[t]=supply(t)
    cross=factorial.cross
    def contrasts(panel,names,count):
        for group,keys in CELLS.items():
            with patch.multiple(factorial,ARMS=keys,DIRECTIONS=EFFECTS):
                for r in cross(panel,names,len(CELLS)*len(EFFECTS)):
                    yield r|dict(effect=group+'_'+r['effect'])
    with patch.object(factorial,'cross',contrasts):
        out=factorial.comparisons(a,y,COMPARE+EXTRA)
    for r in out['paired']:
        r['nominal_family']=r['primary'];r['primary']=False
    save_summary(PATH,out,spec,tic)


if __name__=='__main__':
    c=ArgumentParser(description=__doc__)
    c.add_argument('stage',choices=['cal'])
    c.parse_args()
    run()
