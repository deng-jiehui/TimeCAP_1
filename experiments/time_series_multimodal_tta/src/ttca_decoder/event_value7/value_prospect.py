"""Learn the value of acquiring a measurement vs leaving it hidden in the same model."""
from value_reveal import (ROOT,mark,published,Path,TASKS,SPEC,SEED,SEEDS,utc,data,sha,publish,read,
        monotonic,table,stats,posterior,training,limit,np,digest,ArgumentParser,lru_cache,MIN)
from value_check import brier
from value_skills import logits,softmax,adjust
from value_rehearse import current,role
from value_data import vote,OUT
from value_assimilate import previous
import csv,value_reveal

AREA=ROOT/'fees'
RULES=('raw','sqrt','count')
DEVELOP=('cal','review')
TOL=1.e-9


@lru_cache(1)
def eligible():
    h=mark('fit').parent/'baseline.json'
    assert read(h)['input']==sha(mark('fit'))and read(h)['table']==sha(h.with_suffix('.csv'))
    return {row['task']for row in csv.DictReader(h.with_suffix('.csv').open())
            if row['arm']=='base'and row['role']=='informative'}


def scaling(count,kind):
    mass=count.clip(.001,1.)
    if kind=='raw':return np.ones_like(count)
    if kind=='sqrt':return np.sqrt(mass)
    assert kind=='count'
    return mass


def movement(before,after,frequency,kind):
    # The expected number of splits is an upper bound for the probability of ever seeing this source.
    # Test a full and a square-root correction of the dilution caused by marginalizing all other sources.
    change=logits(after)-logits(before)
    size=scaling(frequency,kind)
    movement=adjust(change/size[...,None])
    return np.where((frequency>TOL)[...,None],movement,0.)


def moved(p,delta):
    keep=np.max(abs(delta),axis=-1)<=TOL
    return np.where(keep[...,None],p,softmax(logits(p)+delta,axis=-1))


def split(t,s,prior):
    z,r=published(t,prior)
    ok=z['end']<limit(t,s)
    assert np.any(ok) and np.max(z['end'][ok])<limit(t,s)
    y=training(t)[z['ix'][ok]]
    return z,r,ok,y


def summary(z,ok,y,p,q,mask):
    a=z['pred'][:,ok];k=q.shape[-1]
    shadow=np.where(mask[...,None],q,p)
    h=(z['off'][:,ok]+shadow*z['slope'][:,ok]).argmax(-1)
    b=vote(a,k)==y
    u=vote(h,k)==y
    f=(stats(y,h,shadow)-stats(y,a,p))[:,0]
    saving=np.mean(brier(p,y)-brier(shadow,y),axis=0)
    return dict(spent=int(mask.sum()),brier=float(saving.sum()),f=float(f.mean()),
        fixes=int((~b&u).sum()),harms=int((b&~u).sum()),by_seed=f.tolist())


def feedback(t,s,earlier):
    z,r,ok,y=split(t,s,earlier)
    p=z['p'][:,ok]
    results={}
    for j,key in enumerate(r['position']):
        visible=r['available'][ok,j]
        values={}
        for rule in RULES:
            diff=movement(r['base'],r['opened'][:,:,j],r['count'][:,:,j],rule)
            side=role(z,diff.mean(0))[ok]
            updated=moved(p,diff[:,ok])
            scores={}
            for kind,active in [('all',visible),('against',visible&(side<0)),('support',visible&(side>0))]:
                scores[kind]=summary(z,ok,y,p,updated,active)
            values[rule]=scores
        x=r['dispersion'][:,ok,j].sum(-1).mean(0)
        a=r['option'][:,ok,j].mean(0)
        results[str(key)]=dict(quality=values,coverage=float(visible.mean()),mean=float(x.mean()),
              price=float(a.mean()),n=len(y),topic=r['keys'][j].tolist())
    return dict(phase=earlier,end=int(z['end'][ok].max()),n=len(y),ids=digest(z['ids'][ok].tolist()),rows=results)


def feedback_set(t,s):
    return [feedback(t,s,p)for p in previous(s)if p!='early']


def config(s):
    return dict(sources=[sha(mark(q))for q in previous(s)if q!='early'],seeds=list(SEEDS),phase=s,
         rules=list(RULES),software=sha(Path(__file__)),model=sha(Path(value_reveal.__file__)),
         preflight=sha(mark('fit').parent/'baseline.json'),minimum=MIN)


def file(s):return AREA/s/'experience.json'


def prepare(s):
    dest=file(s);settings=config(s);tic=monotonic()
    if dest.exists():
        assert read(dest)['cfg']==settings
        return
    assert not (OUT/'frozen.json').exists()
    notes={};records=[]
    for t in TASKS:
        entries=feedback_set(t,s) if t in eligible()else []
        for item in entries:
            for key,line in item['rows'].items():
                for r,q in line['quality'].items():
                    all_=q['all']
                    records.append(dict(task=t,part=item['phase'],index=key,title=line['topic'][-1],
                        rule=r,**all_,against=q['against']['brier'],support=q['support']['brier']))
        notes[t]=entries
        print(utc(),t,[d['n']for d in entries])
    publish(dest,dict(cfg=settings,digest=digest(notes),prior=notes,table=table(dest.with_suffix('.csv'),records),
              utc=utc(),seconds=monotonic()-tic))


@lru_cache(14)
def history(t,s):
    meta=read(file(s));assert meta['cfg']==config(s)and meta['digest']==digest(meta['prior'])
    d=meta['prior'][t]
    assert all(r['end']<limit(t,s)for r in d)
    return d


def entry(records,rule,subset):
    brier=min(w['quality'][rule][subset]['brier']/w['n']for w in records)
    f1=min(w['quality'][rule][subset]['f']for w in records)
    n=min(w['quality'][rule][subset]['spent']for w in records)
    return brier,f1,n


def price(g,f,n,style):
    if n<MIN:return 0.
    if style=='economic':return max(g,0.)
    if style=='classification':return max(f,0.)
    assert style=='joint'
    return max(g,0.)if f>0. else 0.


def earn(t,s,style='joint',rule='sqrt'):
    z,r=published(t,s)
    notes=history(t,s)
    scores=np.zeros((len(r['position']),3))
    for j,key in enumerate(r['position']):
        if not notes or any(str(key)not in row['rows']for row in notes):continue
        prior=[d['rows'][str(key)]for d in notes]
        assert all(row['topic']==r['keys'][j].tolist()for row in prior)
        for index,kind in enumerate(('all','against','support')):
            scores[j,index]=price(*entry(prior,rule,kind),style)
    return scores


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=DEVELOP)
    prepare(p.parse_args().stage)
