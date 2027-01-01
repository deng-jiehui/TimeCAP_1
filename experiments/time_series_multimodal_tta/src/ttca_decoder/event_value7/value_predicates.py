"""One executable search per claim. Build vocabulary strictly before the training replay, then apply unchanged."""
from value_almanac import (TASKS,SEED,OUT,CACHE,DAY,read,sha,publish,np,Counter,defaultdict,lru_cache,monotonic,
    utc,table,digest,Path,ArgumentParser,DIRECTORY,TOPICS,JAPAN,SERVICE,STAMP,shelf,schedule,index,response,
    signature,re)
from value_transfer import (STAGES,features,literal,combined,joint,store,raw)
from value_shelf import expanded,section,VECTOR,SEEDS
from value_data import SETUP
from value_last import limit
from value_unite import ALL
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from scipy.sparse import coo_matrix
import value_shelf,value_almanac,value_tracks,value_unite

ROOT=DIRECTORY/'claims'
NUMERIC='reading'
LEXICAL='phrase'
PLANNED='scheduled'
VIEWS=(NUMERIC,LEXICAL,PLANNED)
MINIMUM=5
LEVELS=(.1,.25,.5,.75,.9)
OMIT={'release age days','age at cutoff minutes'}
WORD=re.compile(r'(?i)\b[a-z]{3,}\b')
CALENDAR=frozenset('sunday monday tuesday wednesday thursday friday saturday january february march april may june '
        'july august september october november december sun mon tue wed thu fri sat jan feb mar apr jun jul '
        'aug sep oct nov dec'.split())
STOP=CALENDAR|ENGLISH_STOP_WORDS
# A phrase must occur verbatim in one archived passage. Numerical reports have their own typed queries.
PROSE=frozenset(('news','HWO','LSR','NOW','discussion','flu','economic','monetary','announced',
                 'statement','zone','point','taf'))


def terms(text):
    words=[k.lower()for k in WORD.findall(text)]
    found={k for k in words if k not in STOP}
    s=text.lower()
    found.update(a+' '+b for a,b in zip(words,words[1:])if a not in STOP and b not in STOP and a+' '+b in s)
    return found


@lru_cache(12000)
def passages(key):
    d=expanded()['docs'][key]
    assert d['stream']in PROSE
    seen={}
    for p in range(len(d['ranges'])):
        body=section(d,p)
        assert 0<len(body)<=1500
        for w in sorted(terms(body)):seen.setdefault(w,p)
    return seen


def ordered(db,uid):
    return sorted(db['views'][uid]['items'],key=lambda k:(-db['docs'][k]['ts'],k))


def latest(db,uid):
    """Choose a report by publication and stable ID before inspecting any field."""
    facts=combined()
    offered=literal(facts,uid)
    events=defaultdict(list)
    for (key,hash_),idx in offered.items():
        d=facts['facts'][idx]
        if d['fields']:events[key].append((hash_,d))
    seen=set()
    for key in ordered(db,uid):
        r=db['docs'][key]
        if r.get('origin')=='chronological record':
            label=(r['channel'],r['issuer'])
            if label in seen:continue
            yield label,key,r['content'],features(key)
            seen.add(label)
        else:
            for hash_,d in sorted(events.get(key,()),key=lambda p:p[0]):
                label=(d['kind'],d['issuer'])
                if label in seen:continue
                yield label,key,hash_,d['fields']
                seen.add(label)


def collect(z,select,only=None):
    db=expanded()
    measurements=defaultdict(list);texts=defaultdict(list);dates=defaultdict(list)
    for i in select:
        uid=z['ids'][i]
        r=db['views'][uid];cut=r['cut']
        assert cut==z['times'][i] and r['end']==z['end'][i]
        for label,key,h,values in latest(db,uid):
            assert db['docs'][key]['ts']<cut
            for f,x in values.items():
                tag=(NUMERIC,*label,f)
                if only is not None and tag not in only:continue
                if f.split(' / ')[0]in OMIT or not np.isfinite(x):continue
                measurements[tag].append((i,x))
        here=set()
        for key in ordered(db,uid):
            d=db['docs'][key]
            assert d['ts']<cut
            kind=d['stream']
            if kind not in PROSE:continue
            for term in passages(key):
                tag=(LEXICAL,kind,'',term)
                if only is not None and tag not in only:continue
                if tag in here:continue
                here.add(tag)
                texts[tag].append(i)
        for k,row in shelf(z,i).items():
            if response(z,i,row):dates[PLANNED,'public calendar',row['issuer'],k].append(i)
    return measurements,texts,dates


def definitions(z,chosen,bank):
    descriptors=[]
    numeric,words,dates=bank
    n=len(chosen)
    for tag,items in sorted(numeric.items()):
        if len(items)<MINIMUM*2:continue
        x=np.asarray([v for i,v in items])
        intervals=sorted(set(np.quantile(x,LEVELS,method='nearest').tolist())|{float(x.min()),float(x.max())})
        seen=set()
        for op in ('<=','>='):
            for v in intervals:
                active=x>=v if op=='>='else x<=v
                count=int(active.sum())
                if count<MINIMUM or len(x)-count<MINIMUM or active.tobytes()in seen:continue
                seen.add(active.tobytes())
                descriptors.append((*tag,op,v))
    for tag,items in sorted(words.items()):
        if MINIMUM<=len(items)<=n-MINIMUM:descriptors.append((*tag,'contains',0.))
    # The entire calendar schema is exposed even when none of its historical occurrences were useful.
    # No future label or future issue is used to shortlist an action.
    for tag in sorted(dates):descriptors.append((*tag,'applies',0.))
    return descriptors


def pack(z,descriptors,bank):
    n=len(z['ids'])
    numeric,words,dates=bank
    flags=np.zeros((n,len(descriptors)),bool)
    for j,(*tag,op,threshold)in enumerate(descriptors):
        key=tuple(tag);kind=tag[0]
        if kind==NUMERIC:
            items=numeric.get(key,())
            if not items:continue
            idx,v=map(np.asarray,zip(*items))
            assert len(set(idx))==len(idx)
            select=v>=threshold if op=='>='else v<=threshold
            flags[idx[select],j]=True
        else:
            rows=(words if kind==LEXICAL else dates).get(key,[])
            if rows:flags[rows,j]=True
    return np.packbits(flags,axis=0)


def match(z,i,rule):
    """Return the one material witness, or a paid empty result."""
    kind,g,source,f,op,v=rule
    uid=z['ids'][i]
    db=expanded();cut=int(z['times'][i])
    if kind==PLANNED:
        r=shelf(z,i).get(f)
        if r and response(z,i,r):
            assert r['issuer']==source and r['first']<cut
            return (r['url'],signature(schedule(r)),r['first'])
    elif kind==LEXICAL:
        for key in ordered(db,uid):
            d=db['docs'][key]
            if g!=d['stream']or f not in passages(key):continue
            body=section(d,passages(key)[f])
            assert f in terms(body)and d['ts']<cut
            return (key,signature(body),d['ts'])
    else:
        assert kind==NUMERIC
        for label,key,h,fields in latest(db,uid):
            if label!=(g,source):continue
            x=fields.get(f)
            if x is None or not np.isfinite(x)or not(x>=v if op=='>='else x<=v):return
            r=db['docs'][key]
            assert r['ts']<cut and any(signature(section(r,p))==h for p in range(len(r['ranges'])))
            return (key,h,r['ts'])


def receipt(t,s):return ROOT/s/(t+'.json')


def settings(t,s):
    return dict(source=sha(raw(s)),collection=sha(VECTOR),calendar=sha(STAMP),setup=sha(SETUP),t=t,s=s,
        input=sha(receipt(t,'early'))if s!='early'else None,program=sha(Path(__file__)),seed=SEED,
        modules=[sha(Path(m.__file__))for m in (value_shelf,value_almanac,value_tracks,value_unite)],
        minimum=MINIMUM,levels=list(LEVELS),views=list(VIEWS))


def rules(t):
    note=receipt(t,'early')
    assert read(note)['cfg']==settings(t,'early')
    file=note.with_suffix('.rules.json')
    assert read(note)['rules']==sha(file)
    return read(file)['rules']


def run(t,s):
    note=receipt(t,s);file=note.with_suffix('.npz')
    cfg=settings(t,s)
    tic=monotonic()
    if not note.exists():
        assert not (OUT/'frozen.json').exists()
        z=joint(t,s)[0]
        select=np.arange(len(z['ids']))
        if s=='early':
            first=limit(t,'fit')
            select=select[z['end']<first]
            bank=collect(z,select)
            descriptors=definitions(z,select,bank)
            f=note.with_suffix('.rules.json')
            if not f.exists():publish(f,dict(cfg=cfg,rules=descriptors))
            assert read(f)['cfg']==cfg and digest(read(f)['rules'])==digest(descriptors)
        else:
            descriptors=rules(t);f=receipt(t,'early').with_suffix('.rules.json')
            only={tuple(d[:4])for d in descriptors}
            bank=collect(z,select,only)
        flags=pack(z,descriptors,bank)
        n=Counter(q[0]for q in descriptors)
        output=store(file,dict(ids=z['ids'],chosen=select,bits=flags))
        publish(note,dict(cfg=cfg,data=output,rules=sha(f),count=dict(n),utc=utc(),seconds=monotonic()-tic))
    r=read(note)
    assert r['cfg']==cfg and sha(file)==r['data']
    print(utc(),s,t,r['count'],round(monotonic()-tic,2))


@lru_cache(14)
def available(t,s):
    note=receipt(t,s);r=read(note)
    file=note.with_suffix('.npz')
    assert r['cfg']==settings(t,s)and sha(file)==r['data']
    z=joint(t,s)[0]
    with np.load(file,allow_pickle=False)as f:
        np.testing.assert_array_equal(f['ids'],z['ids'])
        flags=np.unpackbits(f['bits'],axis=0,count=len(z['ids'])).astype(bool)
        chosen=f['chosen']
    descriptors=rules(t)
    assert flags.shape==(len(z['ids']),len(descriptors))
    return z,descriptors,flags,chosen


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('stages',nargs='+',choices=ALL)
    steps=p.parse_args().stages
    for t in TASKS:
        for s in steps:run(t,s)
