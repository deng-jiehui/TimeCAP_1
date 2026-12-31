"""Feedback for training the search model. Price every available choice against explicit retention."""
from value_data import (OUT,SEED,SEEDS,read,sha,Path,digest,publish,training,np,utc,Counter,monotonic,
                        ArgumentParser,lru_cache,TASKS,SETUP,table,data)
from value_increment import reward,FIELDS,EPS
from value_examples import examples,DIR
from value_panel import batch,marker
import value_increment
import value_contrast
from itertools import combinations
from collections import defaultdict

ADAPT=OUT/'learned_questions'
MODES=('joint','shuffle','topic')
PRICE=FIELDS.index('current')
EPOCHS=3
RECIPES=dict(outcome='realized Brier reduction with contemporaneous content contrast',
    outside='unchanged original distribution, zero gain',epochs=EPOCHS,eligibility='end < time of deployment',
    chronology='incremental batches by maturity, update only on new feedback',
    sample='one pair/time/epoch, probability proportional to absolute paired difference',
    scale='total absolute difference per time divided by the mean of totals in this training update',
    controls='permute reward packets in task and action-equivalence strata; also remove STOP from training')


def frontiers(stage):
    result=defaultdict(list)
    for t in TASKS:
        z=data(t)
        result[int(z['times'][z['stage']==stage].min())].append(t)
    return dict(sorted(result.items()))


def phases(stage):
    assert stage in ('cal','review')
    return ('fit',) if stage=='cal' else ('fit','cal')


def signature(stage):
    return dict(code=sha(Path(__file__)),learning=sha(Path(value_increment.__file__)),
               reading=sha(Path(value_contrast.__file__)),parameters=RECIPES,stage=stage,seeds=list(SEEDS),
               examples={s:sha(DIR/'verified'/(s+'.json'))for s in (*phases(stage),stage)},
               evidence={s:sha(marker(s))for s in phases(stage)},base=sha(SETUP))


def collect(stage):
    last=max(frontiers(stage))
    for s in phases(stage):
        _,info=examples(s)
        by_id={r['id']:r for r in info}
        for t in read(SETUP)['eligible']:
            z=batch(t,s)
            y=training(t)[z['ix']]
            target=reward(z,y)
            for j,uid in enumerate(z['ids']):
                item=by_id[str(uid)]
                assert item['t']==t and int(z['end'][j])==item['end']
                if item['end']>=last:continue
                a,b,stop=item['keys']
                pay=[float(x)for x in target[j,2:,PRICE]]+[0.]
                if a==b:assert pay[0]==pay[1]
                hits=z['doc'][j,2:]!=''
                distinct=bool(z['passage_id'][j,2]!=z['passage_id'][j,3] or z['headline'][j,2]!=z['headline'][j,3])
                # Never credit the same text twice. Both paraphrases still compete separately with keeping.
                if not distinct and pay[0]!=pay[1]:
                    # Same quoted text under a different time or issuer carries no wording contrast.
                    assert z['doc'][j,2]!=z['doc'][j,3]
                yield dict(item,stage=s,gains=pay,distinct=distinct,
                       stratum=[t,int(a==b),int(distinct),*map(int,hits)])


def permutation(rows,rng):
    grouped=defaultdict(list)
    for j,r in enumerate(rows):grouped[tuple(r['stratum'])].append(j)
    ix=np.arange(len(rows))
    for ids in grouped.values():ix[ids]=rng.permutation(ids)
    return ix


def contrasts(r,gains,mode):
    keys=r['keys']
    pairs=[]
    start=[0,1] if keys[0]!=keys[1] else [0]
    if mode!='topic':start.append(2)
    for i,j in combinations(start,2):
        if (i,j)==(0,1) and not r['distinct']:continue
        if keys[i]==keys[j]:continue
        delta=gains[i]-gains[j]
        if abs(delta)<=EPS:continue
        better,worse=(i,j) if delta>0 else (j,i)
        pairs.append(dict(win=keys[better],lose=keys[worse],best=better,other=worse,weight=abs(delta)))
    return pairs


def curriculum(rows,mode,seed):
    assert mode in MODES
    rng=np.random.default_rng(seed)
    ix=permutation(rows,rng) if mode=='shuffle'else np.arange(len(rows))
    examples_=[];source=[];weights=[]
    status=Counter()
    for row,i in zip(rows,ix,strict=True):
        r=rows[i]
        pairs=contrasts(row,r['gains'],mode)
        if pairs:
            examples_.append(pairs)
            source.append(row['id'])
            weights.append(sum(p['weight'] for p in pairs))
            status.update('stop' if p['best']==2 else 'search' if p['other']==2 else 'rephrase' for p in pairs)
    lessons=[]
    if weights:
        mean=float(np.mean(weights))
        rng=np.random.default_rng(seed)
        for _ in range(EPOCHS):
            epoch=[]
            for i in rng.permutation(len(weights)):
                items=examples_[i]
                choice=rng.choice(len(items),p=np.array([p['weight']for p in items])/weights[i])
                item=items[choice]
                epoch.append((item['win'],item['lose'],weights[i]/mean))
            lessons.append(epoch)
    return lessons,dict(mature=len(rows),informative=len(weights),pairs=dict(status),origins=digest(source),
                         shifted=int(np.sum(ix!=np.arange(len(rows)))),training=digest(lessons))


def schedule_path(stage):return ADAPT/stage/'training.json'


def schedule(stage):
    f=schedule_path(stage)
    mark=read(f)
    assert mark['spec']==signature(stage)
    return mark


def prepare(stage):
    start=monotonic()
    assert not (OUT/'frozen.json').exists()
    if schedule_path(stage).exists():
        return schedule(stage)
    eligible=sorted(collect(stage),key=lambda r:(r['end'],r['id']))
    previous=0
    updates=[]
    for k,(when,tasks) in enumerate(frontiers(stage).items()):
        new=[r for r in eligible if previous<=r['end']<when]
        assert len(new) and all(r['end']<when for r in new)
        info={}
        for mode in MODES:
            for seed in SEEDS:
                _,stats=curriculum(new,mode,seed)
                info[mode+'_'+str(seed)]=stats
        std=info['joint_'+str(SEEDS[0])]
        print(utc(),stage,k,'matured',len(new),'informative',std['informative'],std['pairs'])
        updates.append(dict(cut=when,tasks=tasks,rows=new,latest=max(r['end']for r in new),
                     info=info))
        previous=when
    assert sum(len(x['rows']) for x in updates)==len(eligible)
    assert len(set(x['id'] for x in eligible))==len(eligible)
    publish(schedule_path(stage),dict(spec=signature(stage),updates=updates,
                 utc=utc(),seconds=monotonic()-start))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    prepare(p.parse_args().stage)
