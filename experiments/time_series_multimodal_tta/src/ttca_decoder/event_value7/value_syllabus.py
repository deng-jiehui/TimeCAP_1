"""Turn resolved misses and logged search failures into new, refutable questions for the writer."""
from value_ground import (BASE,ground,DONE,limit,TASKS,Path,sha,digest,read,book,SEED,OUT,utc,
        np,monotonic,publish,Counter,defaultdict,lru_cache,ArgumentParser,training,SPEC,table)
from value_questionset import clean
from value_changes import MIN
from value_data import CACHE
from sklearn.feature_extraction.text import CountVectorizer,ENGLISH_STOP_WORDS
import value_ground
import re

PATH=BASE/'writing'
LESSONS=PATH/'lessons.json'
MAXLEN=12000
SPLIT=3/5
GAP=4
LIMIT=5
OMIT=frozenset(ENGLISH_STOP_WORDS)|set('sun mon tue wed thu fri sat sunday monday tuesday wednesday thursday friday saturday jan feb mar apr may jun jul aug sep oct nov dec january february march april june july august september october november december'.split())


def domain(d):
    return d.get('channel')or d['stream']


def catalogue(z,docs,db):
    seen=defaultdict(set)
    groups=defaultdict(dict)
    for i,uid in enumerate(z['ids']):
        r=db['views'][uid]
        assert r['cut']==z['times'][i] and r['part']=='fit'
        # A discovery sweep can see many sources in training. Use one fresh document per family
        # and origin. An old story appearing on multiple dates never contributes multiple votes.
        for key in sorted(r['items'],key=lambda k:(-docs[k]['ts'],k)):
            d=docs[key]
            assert d['ts']<r['cut']
            g=domain(d)
            if i in groups[g] or d['content'] in seen[g]:continue
            seen[g].add(d['content'])
            groups[g][i]=key
    return groups


def error(z,y,a):
    p=z['p'][:,a].mean(0)
    response=np.eye(p.shape[-1])[y[a]]
    x=np.column_stack([np.ones(len(p)),p,p**2])
    # Condition on the received background probability. An unconditional popularity list is a control.
    reg=np.eye(x.shape[1]);reg[0,0]=0.
    return response-x@np.linalg.solve(x.T@x+reg,x.T@response)


def wordset(texts):
    vec=CountVectorizer(stop_words=sorted(OMIT),binary=True,token_pattern=r'(?u)\b[a-zA-Z]{3,}\b',
                        min_df=GAP,max_df=1.-1./max(2,len(texts)),ngram_range=(1,2),dtype=float)
    try:x=vec.fit_transform(texts)
    except ValueError:return np.asarray([]),None
    return vec.get_feature_names_out(),x


def diverse(scores,words,valid,n=LIMIT):
    accepted=[]
    for j in np.argsort(-scores,kind='stable'):
        if not valid[j]:continue
        w=words[j]
        if any(set(w.split())&set(x.split())for x in accepted):continue
        accepted.append(str(w))
        if len(accepted)==n:break
    return accepted


def signals(texts,first,second,r1,r2):
    words,x=wordset(texts)
    if x is None:return
    freq=np.asarray(x.sum(0)).ravel()
    def evidence(ix,r):
        counts=np.asarray(x[ix].sum(0)).ravel()
        var=counts*(1.-counts/len(ix))
        relevance=x[ix].T@r
        return relevance/np.sqrt(GAP+var[:,None]),var
    lead,u=evidence(first,r1)
    check,v=evidence(second,r2)
    good=(u>0)&(v>0)
    broad=diverse(np.minimum(freq,len(texts)-freq),words,good,2*LIMIT)
    for k in range(lead.shape[-1]):
        a,b=lead[:,k],check[:,k]
        direction=(np.sign(a)==np.sign(b))
        forw=np.sqrt(np.maximum(0.,a*b))
        pos=diverse(forw,words,good&direction&(a>0))
        neg=diverse(forw,words,good&direction&(a<0))
        yield k,pos,neg,broad


def title(d):
    x=clean(re.sub(r'\b\d{4}-\d\d-\d\d\b','',d['title']))
    return x[:134]


def previous(group,docs,z,a,defs,eligible):
    # Include attempts which landed elsewhere. No publication outside this training period is used.
    rows=[]
    for j,d in enumerate(defs):
        if d['goal']<0 or not d['request']:continue
        r=Counter(domain(docs[x])if x else ''for x in a['doc'][eligible,j])
        rows.append((r[group],d['family']==group,d['mode'],d['request'],r))
    relevant=[x for x in rows if x[0]or x[1]]
    if not relevant:return dict(opportunities=len(eligible),hits=0,old='',confusion='',aim='')
    leader=max(relevant,key=lambda x:(x[0],x[1]))
    attempts=[x for x in relevant if x[1]]
    weak=min(attempts,key=lambda x:x[0]) if attempts else None
    bad=''
    if weak:
        rivals=[k for k in weak[4] if k!=group and k]
        if rivals:bad=max(rivals,key=lambda k:weak[4][k])
    return dict(opportunities=len(eligible),hits=leader[0],old=leader[3],confusion=bad,
                aim=weak[3]if weak else '')


def lessons(t,db):
    z,a,defs=ground(t)
    cutoff=limit(t,'fit')
    done=np.flatnonzero(z['end']<cutoff)
    assert (done==np.arange(len(done))).all()
    assert z['times'].max()<cutoff
    # Labels are limited to targets settled before the first assigned discovery-validation question.
    y=training(t)[z['ix'][done]]
    docs=db['docs']
    groups=catalogue(z,docs,db)
    for group,offers in sorted(groups.items()):
        positions=np.intersect1d(list(offers),done).astype(int)
        if len(positions)<MIN:continue
        split=z['times'][positions[int(len(positions)*SPLIT)]]
        one=np.flatnonzero(z['end'][positions]<split)
        two=np.flatnonzero(z['times'][positions]>=split)
        if not len(one) or not len(two):continue
        assert max(z['end'][positions[one]])<split<cutoff
        first=error(z,y,positions[one])
        second=error(z,y,positions[two])
        keys=[offers[i]for i in positions]
        source=[docs[k]for k in keys]
        publishers=Counter(d['issuer']for d in source)
        publisher=max(publishers,key=lambda k:publishers[k])
        headings=Counter(title(d)for d in source)
        name=max(headings,key=lambda k:headings[k])
        if headings[name]==1:name=group
        text=[d['title']+' '+d['body'][:MAXLEN]for d in source]
        seen=previous(group,docs,z,a,defs,done)
        for k,pos,neg,broad in signals(text,one,two,first,second):
            if first.shape[1]==2 and k==0:continue
            yield dict(task=t,family=group,focus=k,positive=pos,negative=neg,common=broad,
                 issuer=publisher,title=name,n=len(positions),first=len(one),second=len(two),seen=seen,
                 until=int(z['end'][done].max()),cutoff=cutoff,references=digest(keys))


def inputs():
    return dict(record=sha(DONE),program=sha(Path(__file__)),history=sha(Path(value_ground.__file__)),
                seed=SEED,count=GAP,support=MIN,limit=MAXLEN,n=LIMIT,split=SPLIT)


def run():
    tic=monotonic()
    spec=inputs()
    if LESSONS.exists():
        assert read(LESSONS)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    db=book()
    items={};rows=[]
    for t in TASKS:
        records=list(lessons(t,db));items[t]=records
        assert all(r['until']<r['cutoff']for r in records)
        print(t,len(records),'hypotheses, families:',len({r['family']for r in records}))
        for r in records:
            rows.append(dict(task=t,family=r['family'],focus=r['focus'],support=r['n'],
                  plus=len(r['positive']),minus=len(r['negative']),hits=r['seen']['hits'],
                  total=r['seen']['opportunities']))
    publish(LESSONS,dict(spec=spec,items=items,hash=digest(items),audit=table(PATH/'intents.csv',rows),
                         utc=utc(),seconds=monotonic()-tic))


@lru_cache(None)
def lessons_for(t):
    f=read(LESSONS)
    assert f['spec']==inputs() and digest(f['items'])==f['hash']
    return f['items'][t]


if __name__=='__main__':
    ArgumentParser().parse_args()
    run()
