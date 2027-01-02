"""Lead-matched purchase and acceptance. No new LLM calls, and all original proposals are held fixed."""
from value_casegap import (np,Path,TASKS,SEED,SEEDS,sha,read,publish,table,utc,ArgumentParser,
       monotonic,STAGES,ALL,PRICE,KEEP,SAME,MODES,prior,recorded,write_file,plans,mark,FOLDER,STORE,
       FIXED,ADAPT,MATCH,DIRECTLY,FORCE,AUTO_POLICY)
from value_cluereplay import TRACK,ROUTINE,book,frozen,SEALED,changes,TITLE,trace,orders
from value_pairs import reference,save_summary,REPS,BLOCKS,evaluator,patch
from value_data import training
import value_cluereplay,value_casegap,value_factorials,value_cluegrade,value_pairs,value_data

EVAL=FOLDER/'paired'
PROOF=EVAL/'frozen.json'
REPORT=EVAL/'audit'
DONE=REPORT/'complete.json'
CHOICES=(ADAPT,MATCH,AUTO_POLICY,DIRECTLY,FORCE,TITLE)
EFFECTS={'bids':(-.5,.5,-.5,.5),'amount':(-.5,-.5,.5,.5),'interaction':(1.,-1.,-1.,1.)}


def name(m,a):return m+'_'+a


PRIMARY=tuple([(name(SAME,ADAPT),b)for b in (ROUTINE,FIXED,name(ALL,ADAPT),
        name(SAME,MATCH),name(SAME,AUTO_POLICY),name(SAME,TITLE))]+
        [(name(SAME,DIRECTLY),name(SAME,FORCE))])
OTHER=tuple((name(m,a),name(m,b))for m in MODES[:-1]for a,b in
    ((ADAPT,MATCH),(ADAPT,AUTO_POLICY),(DIRECTLY,FORCE)))+tuple(
    (name(SAME,a),name(ALL,a))for a in CHOICES if a!=ADAPT)


def subset(x,k):
    i=list(x['arms']).index(k)
    return {q:x[q][i]for q in TRACK}


def slices(t,original,s):
    mask=original['stages']==s
    by_mode=plans(t,s)
    out={}
    for m,r in by_mode.items():
        same=all(np.array_equal(v,by_mode[ALL][k])for k,v in r.items())
        np.testing.assert_equal(r['ids'],original['ids'][mask])
        if same:
            for a in CHOICES:
                out[name(m,a)]={k:(v[:,mask]if k in ('p','pred')else v[mask])
                     for k,v in subset(original,a).items()}
            continue
        d=book(prior(t,s),recorded(t,s),r,changes(t,s),s)
        for a in CHOICES:out[name(m,a)]=subset(d,a)
    return out


def collect(t):
    original=frozen(t);x,y=(slices(t,original,s)for s in STAGES)
    assert list(x)==list(y) and len(x)==len(CHOICES)*len(MODES)
    arms={a:{k:np.concatenate((x[a][k],y[a][k]),axis=int(k in ('p','pred')))for k in TRACK}for a in x}
    for a in (FIXED,ROUTINE):arms[a]=subset(original,a)
    d={k:original[k]for k in ('ids','times','dates','stages','ix')}
    d.update(arms=np.array(list(arms)),**{k:np.stack([v[k]for v in arms.values()])for k in TRACK})
    for mode in MODES:
        for a,b in ((ADAPT,MATCH),(ADAPT,TITLE),(DIRECTLY,FORCE)):
            for k in ('articles','quantities'):
                np.testing.assert_equal(arms[name(mode,a)][k],arms[name(mode,b)][k])
    return d


def settings():
    return dict(seed=SEED,seeds=list(SEEDS),script=sha(Path(__file__)),policy=[sha(mark(s))for s in STAGES],
          reference=sha(SEALED),versions=[sha(Path(x.__file__))for x in
          (value_casegap,value_cluereplay,value_cluegrade,value_pairs,value_data,value_factorials,evaluator)],
          contrasts=list(map(list,PRIMARY)),diagnostics=list(map(list,OTHER)),
          modes=list(MODES),choices=list(CHOICES),blocks=list(BLOCKS),bootstrap=REPS,
          purpose='Repeated earlier training dates. Only change which earlier experience informs a price or scale.')


def cache(t):return STORE/'paired'/(t+'.npz')


def freeze():
    tic=monotonic();cfg=settings()
    if not PROOF.exists():
        lines=[];files={}
        for t in TASKS:
            a=collect(t)
            g=cache(t)
            if not g.exists():write_file(g,a)
            with np.load(g,allow_pickle=False)as h:
                assert set(h.files)==set(a)
                for k,v in a.items():np.testing.assert_equal(h[k],v)
            lines.extend(trace(t,a));files[t]=sha(g)
            print(t,len(lines),flush=True)
        publish(PROOF,dict(cfg=cfg,files=files,table=table(PROOF.with_suffix('.csv'),lines),
                    seconds=monotonic()-tic,utc=utc()))
    h=read(PROOF)
    assert h['cfg']==cfg and h['table']==sha(PROOF.with_suffix('.csv'))


def estimate(samples,y,blocks=BLOCKS,reps=REPS):
    effects=[];differences=[];default=evaluator.record
    with patch.object(value_cluegrade,'COMPARE',PRIMARY+OTHER):
        for t,d in samples.items():differences.extend(value_cluegrade.changes(t,d,y[t]))
    def note(out,t,b,p,seeds,correct):
        default(out,t,b,p,seeds,correct)
        for choice in (ADAPT,AUTO_POLICY):
            names=tuple(name(m,choice)for m in MODES)
            with patch.multiple(value_factorials,ARMS=names,DIRECTIONS=EFFECTS):
                x=value_factorials.cross(p,tuple(evaluator.ARMS),2*len(EFFECTS))
            effects.extend(dict(task=t,block=b,policy=choice,**r)for r in x)
    with patch.object(evaluator,'record',note):
        stats=reference(samples,y,PRIMARY,OTHER,reps=reps,blocks=blocks)
    return stats|dict(cross=effects,changes=differences)


def audit():
    tic=monotonic();cfg=settings();h=read(PROOF)
    assert h['cfg']==cfg and h['table']==sha(PROOF.with_suffix('.csv'))
    spec=cfg|dict(sealed=sha(PROOF))
    if not DONE.exists():
        sample={};y={}
        for t in TASKS:
            assert h['files'][t]==sha(cache(t))
            with np.load(cache(t),allow_pickle=False)as data:sample[t]=dict(data)
            y[t]=training(t)[sample[t]['ix']]
        stats=estimate(sample,y)
        for r in stats['paired']:
            if r['primary']:print(r['left'],r['right'],r['f1'],r['f1_adjusted_lo'],r['f1_adjusted_hi'])
        save_summary(REPORT,stats,spec,tic)
    a=read(DONE)
    assert a['spec']==spec and all(sha(REPORT/(k+'.csv'))==v for k,v in a['files'].items())


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['freeze','audit'])
    if p.parse_args().action=='freeze':freeze()
    else:audit()
