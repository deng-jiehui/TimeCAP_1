"""Paired exploratory C1–C2 audit. Repetitively used training dates cannot provide independent confirmation."""
from value_cluereplay import (np,Path,sha,SEED,SEEDS,TASKS,read,publish,table,digest,utc,ArgumentParser,
     monotonic,Counter,VALID,CHECK,FIELD,PUBLIC,DECLINE,DIRECT,BELIEF,INVERSE,ACTIONS,ACTUAL,CONCEAL,
     PLACEBO,INDEPENDENT,CUSTOM,ALTERNATES,TOL,DESK,FIXED,MATCH,MATCH_RAW,DIRECTLY,FORCE,
     ADAPT,AUTO_POLICY,AUTO_FORCE,KEEP,FROZEN,NO_GATE,FORCE_KEY,RAW_SET,ROUTINE,TITLE,TITLE_ALL,
     AUTO_TEXT,AUTO_NUMBER,TEXT_MATCH,CROSS,FACTORS,SHORT,TERMS,DROP,RETAIN,STAGES,TRIAL,SEALED,
     recorded,frozen,ONLY,MUTE,RAW,config)
from value_pairs import reference,save_summary,REPS,BLOCKS,evaluator,patch
from value_data import training,vote
import value_pairs,value_factorials,value_cluereplay,value_data

FOLDER=TRIAL/'audit'
DONE=FOLDER/'complete.json'
PRIMARY=((ADAPT,ROUTINE),(ADAPT,FIXED),(ADAPT,AUTO_POLICY),(ADAPT,MATCH),(ADAPT,TITLE),
        (ACTUAL,FORCE_KEY),(ACTUAL,AUTO_TEXT),(ACTUAL,CONCEAL),(ACTUAL,PLACEBO))
OTHER=((FROZEN,MATCH_RAW),(DIRECTLY,FORCE),(DIRECTLY,ACTUAL),(ADAPT,DIRECTLY),(ADAPT,FROZEN),
   (ADAPT,RETAIN),(ADAPT,DROP),(ADAPT,NO_GATE),(ACTUAL,AUTO_NUMBER),(ACTUAL,INDEPENDENT),
   (ACTUAL,TITLE_ALL),(ACTUAL,RAW),(ACTUAL,ONLY),(ACTUAL,MUTE),(ACTUAL,INVERSE),
   (ACTUAL,SHORT),(ACTUAL,TERMS),(ACTUAL,FIXED),(ACTUAL,ROUTINE),(ACTUAL,AUTO_FORCE),
   (RAW,AUTO_NUMBER),(RAW,FORCE_KEY),(ONLY,TEXT_MATCH),(ONLY,FIXED),
   (FORCE_KEY,FIXED),(AUTO_POLICY,FIXED),(MATCH,FIXED),(FIXED,ROUTINE),
   *((ACTUAL,key)for key in (*RAW_SET,*ALTERNATES)),(CROSS[-1],CROSS[0]),(FACTORS[-1],FACTORS[0]))
COMPARE=PRIMARY+OTHER
EFFECTS={'topic':(-.5,.5,-.5,.5),'phrasing':(-.5,-.5,.5,.5),'interaction':(1.,-1.,-1.,1.)}


def versions():
    return dict(seed=SEED,seeds=list(SEEDS),boot=REPS,blocks=list(BLOCKS),input=sha(SEALED),
          script=sha(Path(__file__)),primary=list(map(list,PRIMARY)),diagnostics=list(map(list,OTHER)),
          cells=[list(CROSS),list(FACTORS)],effects={k:list(v)for k,v in EFFECTS.items()},
          modules=[sha(Path(m.__file__))for m in (value_pairs,value_factorials,value_cluereplay,value_data,evaluator)],
          reason='Shared earlier clocks. Screening only. Separate corrections for primary and factorial sets.')


def changes(t,d,y):
    index=list(d['arms']).index
    n=len(y);k=d['p'].shape[-1]
    assert len(set(COMPARE))==len(COMPARE)
    rows=[]
    for a,b in COMPARE:
        l,r=index(a),index(b)
        status=d['articles']
        work=status[l]&status[r]
        text=d['key'][l]!=d['key'][r]
        hand=d['field'][l]!=d['field'][r]
        changed=(d['pred'][l]!=d['pred'][r]).any(axis=0)
        same=(d['p'][l]==d['p'][r]).all(axis=(0,2))
        diff=np.max(abs(d['p'][l]-d['p'][r]),axis=(0,2))>TOL
        x0=vote(d['pred'][l],k);x1=vote(d['pred'][r],k)
        assert not changed[same].any()or ROUTINE in (a,b)
        for j in STAGES:
            scope=d['stages']==j
            size=lambda mask:int((mask&scope).sum())
            rows.append(dict(task=t,stage=j,left=a,right=b,n=int(scope.sum()),paid_both=size(work),
              left_only=size(status[l]&~status[r]),right_only=size(status[r]&~status[l]),
              other_text=size(work&text),other_meter=size(work&hand),
              same_return_changed=size(work&~text&~hand&changed),
              changed_text_changed=size(work&text&changed),changed_meter_changed=size(work&hand&changed),
              probability=size(diff),any_seed=size(changed),predictions=size(x0!=x1),
              fixes=size((x0==y)&(x1!=y)),harms=size((x1==y)&(x0!=y))))
    return rows


def admissible(t,d):
    y=training(t)[d['ix']]
    for j in STAGES:
        h=recorded(t,j);m=d['stages']==j
        np.testing.assert_equal(d['ids'][m],h['ids'])
        np.testing.assert_equal(d['times'][m],h['times'])
        s=h[ACTUAL+'_status']
        assert np.all((s==FIELD)|(s==PUBLIC)|~h['ask'])
    assert np.all(d['times'][1:]>d['times'][:-1])
    return y


def bootstrap(samples,y,reps=REPS,blocks=BLOCKS):
    default=evaluator.record
    crossed=[]
    def note(out,t,block,observations,by_seed,correct):
        default(out,t,block,observations,by_seed,correct)
        for label,cells in (('held_quantity',CROSS),('no_quantity',FACTORS)):
            with patch.multiple(value_factorials,ARMS=cells,DIRECTIONS=EFFECTS):
                z=value_factorials.cross(observations,tuple(evaluator.ARMS),2*len(EFFECTS))
            crossed.extend(dict(task=t,block=block,setting=label,**r)for r in z)
    with patch.object(evaluator,'record',note):
        out=reference(samples,y,PRIMARY,OTHER,reps=reps,blocks=blocks)
    return out|dict(cross=crossed)


def audit():
    start=monotonic();settings=versions()
    if not DONE.exists():
        assert read(SEALED)['cfg']==config()
        sample={};target={};effects=[]
        for t in TASKS:
            d=frozen(t)
            sample[t]=d;target[t]=admissible(t,d)
            effects.extend(changes(t,d,target[t]))
        out=bootstrap(sample,target)
        for row in out['paired']:
            if row['primary']:
                print(row['left'],row['right'],*[None if row[k]is None else round(100*row[k],4) for k in
                    ('f1','f1_lo','f1_hi','f1_adjusted_lo','f1_adjusted_hi','auroc')],
                    row['fixes'],row['harms'],row['mcnemar_p'],flush=True)
        save_summary(FOLDER,out|dict(turnover=effects),settings,start)
    g=read(DONE)
    assert g['spec']==settings and all(sha(FOLDER/(k+'.csv'))==v for k,v in g['files'].items())


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['audit'])
    p.parse_args()
    audit()
