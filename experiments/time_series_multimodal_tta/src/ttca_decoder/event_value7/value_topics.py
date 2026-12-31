"""Learn a vocabulary for missing evidence from earlier, resolved reports without merchant or task rules."""
from value_data import (np,Path,TASKS,SPEC,DAY,SEEDS,SETUP,SEED,OUT,read,publish,training,
                    Counter,defaultdict,digest,table,sha,utc,monotonic,ArgumentParser,lru_cache)
from value_panel import batch
from value_factmodel import measurements,phases,frontiers,offers,mark
from value_contrast import center
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from itertools import chain
import re

ROOT=OUT/'catalogue/experience'
TOKENS=re.compile('[a-z]{3,}')
LIMIT=4
EPS=1.e-9


def examples(t,stage):
    """This query's history only. Later training examples of other queries cannot enter."""
    cutoff=int(batch(t,stage)['times'][0])
    samples=[]
    for history in phases(stage):
        bank,entries=offers(history)
        z=batch(t,history)
        loc=np.flatnonzero(z['end']<cutoff)
        y=training(t)[z['ix'][loc]]
        for i,label in zip(loc,y):
            uid=z['ids'][i]
            options=bank[uid]['options']
            available={k[6:]:entries[h]for k,h in options.items()if k.startswith('genre/')}
            samples.append((uid,z['times'][i],z['end'][i],z['p'][:,i].mean(0),label,available))
    assert max(v[2]for v in samples)<cutoff
    assert all(a[1]<=b[1] for a,b in zip(samples,samples[1:]))
    return samples


def cues(text):
    terms=[w for w in TOKENS.findall(text.lower()) if w not in ENGLISH_STOP_WORDS]
    out={w:1. for w in terms}
    out.update({' '.join(v):1. for v in zip(terms,terms[1:])})
    # The quantity is attached to its measurement words. Never translate it into a target category.
    for k,v in measurements(text).items():
        token,words,stat=k.split(' ',1)[0],k.split(' ',1)[1].rsplit(' ',1)[0],k.rsplit(' ',1)[1]
        if stat=='max' and len(words.strip())>=3:out['@'+words]=v
    return out


def overlap_score(w,accepted):
    terms=set(w.split())
    return any(terms.issubset(v) or terms.issuperset(v)for v in accepted)


def projection(p):
    u=np.column_stack((np.ones(len(p)),p,p**2))
    a,s,b=np.linalg.svd(u,full_matrices=False)
    return a[:,s>1.e-6]


def innovations(x,y,p):
    """Correlate each term with errors that are still unpredictable from the prior alone."""
    u=projection(p)
    labels=np.eye(p.shape[-1])[y]-p
    residual=labels-u@(u.T@labels)
    overlap=u.T@x
    var=np.maximum(0.,np.asarray(x.power(2).sum(0)).ravel()-(overlap**2).sum(0))
    covariance=x.T@residual
    # Penalize coincidences supported by few archives.
    estimate=covariance/(var+2.)[:,None]
    reliability=np.sqrt(var/(var+2.))[:,None]
    return estimate*reliability,var


def historical(t,rows,genre,shuffled):
    n=len(rows)
    present=[j for j,r in enumerate(rows)if genre in r[-1]]
    anchors=np.array([r[1]for r in rows],int)
    ends=np.array([r[2]for r in rows],int)
    first=3*n//5
    second=4*n//5
    # Vocabulary mining, sign confirmation and a later cost audit have disjoint chronological roles.
    train=np.flatnonzero(ends<anchors[first])
    mid=np.flatnonzero((np.arange(n)>=first)&(ends<anchors[second]))
    late=np.arange(second,n)
    if not len(train) or not len(mid) or not len(late):return None
    flags=np.array([genre in r[-1]for r in rows])
    if not np.any(flags[train])or not np.any(flags[mid]):return None
    text=[cues(r[-1][genre]['quote']) if flags[j]else {}for j,r in enumerate(rows)]
    vec=DictVectorizer()
    vec.fit([text[j]for j in train if flags[j]])
    x=vec.transform(text)
    names=vec.get_feature_names_out()
    freq=np.asarray((x[train]!=0).sum(0)).ravel()
    admissible=(freq>=max(4,len(train)**.5/2))&(freq<.99*len(train))
    if not np.any(admissible):return None
    keys=names[admissible]
    x=x[:,admissible].tocsr()
    p=np.stack([a[3]for a in rows])
    y=np.array([a[4]for a in rows])
    if shuffled:
        rng=np.random.default_rng(SEED)
        for indices in (train,mid,late):
            y[indices]=y[rng.permutation(indices)]
    a,v=innovations(x[train],y[train],p[train])
    b,w=innovations(x[mid],y[mid],p[mid])
    # Stable direction across earlier clocks. This describes a fact to ask for, never an assumed truth.
    power=a*b*np.sqrt(v*w)[:,None]/np.sqrt(len(train)*len(mid))
    importance=np.max(power,axis=1)
    accepted=[];rules=[];terms=[]
    for j in np.argsort(-importance,kind='stable'):
        k=int(np.argmax(power[j]))
        score=float(power[j,k])
        if score<=0:break
        word=keys[j].strip('@')
        if overlap_score(word,accepted):continue
        accepted.append(set(word.split()))
        c=1 if a[j,k]>0 else -1
        terms.append(j)
        rules.append(dict(words=word,kind='magnitude'if keys[j].startswith('@') else 'mention',
             destination=SPEC[t]['classes'][k],polarity=c,earlier=float(a[j,k]),next=float(b[j,k]),
             score=score))
        if len(rules)>=LIMIT:break
    if not rules:return None
    seen=np.concatenate((train,mid))
    use=x[:,terms].toarray()
    # Estimate the expected public clue (conditional on the prior). Measure it on later resolved issues.
    h=np.column_stack((np.ones(n),p,p**2))
    baseline=h@np.linalg.lstsq(h[seen],use[seen],rcond=1.e-6)[0]
    coeff=(a[terms]+b[terms])*.5
    offset=(use[late]-baseline[late])@coeff/len(terms)
    offset[~flags[late]]=0.
    error=np.eye(p.shape[-1])[y[late]]-p[late]
    gain=(error*offset).sum(-1)-.5*(offset**2).sum(-1)
    # Separate error correction from class frequency and availability.
    return dict(topic=genre,examples=len(present),support=int(flags[late].sum()),
        words=rules,weight=float(np.mean(importance[terms])),n=len(late),benefit=int((gain>0).sum()),
        harm=int((gain<0).sum()),score=float(gain.mean()),se=float(gain.std()/np.sqrt(len(gain))),
        p=p[late].tolist(),gain=gain.tolist(),confirmed=1+int(ends[mid].max()),latest=int(ends[late].max()))


def rank(context,p):
    """Emphasize confirmed histories whose pre-search probabilities resemble the new forecast."""
    entries=[]
    for d in context:
        x=np.asarray(d['p']);utility=np.asarray(d['gain'])
        norm2=np.sum((p-x)**2,axis=-1)
        weights=np.exp(-norm2/.125)
        value=float((weights@utility+np.sum(utility))/(weights.sum()+len(utility)))
        entries.append((value,d))
    return sorted(entries,key=lambda a:(-a[0],a[1]['topic']))


def marker(stage):return ROOT/stage/'complete.json'


def spec(stage):
    return dict(inputs=[sha(mark(s))for s in phases(stage)],background=sha(SETUP),
        code=sha(Path(__file__)),history=list(phases(stage)),seed=SEED,words=LIMIT,
        stages=[.6,.2,.2],precondition='clock before the first decision of the next part')


def run(stage):
    tic=monotonic()
    note=marker(stage)
    source=spec(stage)
    if note.exists():
        assert read(note)['spec']==source
        return
    assert not (OUT/'frozen.json').exists()
    bank={};summary=[]
    for t in TASKS:
        examples_=examples(t,stage)
        modes={}
        for mode in ('history','randomize'):
            records=[]
            for tag in sorted(set(chain.from_iterable(v[-1] for v in examples_))):
                row=historical(t,examples_,tag,mode=='randomize')
                if row is None:continue
                records.append(row)
            records.sort(key=lambda r:-r['score'])
            modes[mode]=records
            for r in records:
                summary.append(dict(task=t,mode=mode,**{k:v for k,v in r.items()if k not in ('p','gain','words')},
                           cues=' / '.join(w['words']for w in r['words'])))
        bank[t]=modes
        print(utc(),t,[(a['topic'],round(1.e4*a['score'],2)) for a in modes['history'][:4]])
    publish(note,dict(spec=source,experience=bank,table=table(note.with_suffix('.csv'),summary),
                seconds=monotonic()-tic,utc=utc()))


@lru_cache(2)
def history(stage):
    payload=read(marker(stage))
    assert payload['spec']==spec(stage)
    return payload['experience']


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stage',choices=('cal','review'))
    run(p.parse_args().stage)
