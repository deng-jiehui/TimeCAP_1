"""Only accept numeric and categorical evidence independently recoverable from the exact visible passage."""
from value_register import ROOT,MARK,CLINICAL,NUMBER,REGIONS,QPF,DRIFT,WORDING,database,validate
from value_dispatch import (parse)
from value_dispatch import (library as prior,MARKER,OUT,CACHE,read,Path,signature,save,sha,publish,
            digest,table,json,gzip,defaultdict,Counter,np,lru_cache,monotonic,utc,SEED)
from value_literal import literal,require
from value_weeklyclaims import observations,library as weekly,delivered
from value_brief import taf_token
from value_data import targets,PARTS,data
from value_dense import section
import value_weeklyclaims,value_brief,value_register
import re

STORE=ROOT/'claims'
BOOK=CACHE/'audited_claims.json.gz'
COMPLETE=STORE/'complete.json'
FAMILY='reported laboratory and surveillance measurements'
VISUAL='terminal forecasts'
NUMERIC=('station','regional')
REGIONAL=('point','zone')
TEXT_MARKS=('rain','shower','freezing','snow','thunder','drizzle','heavy','mostly cloudy','sunny','clear','fog')
VOICE=('rain','drizzle','thunder','snow','freezing','ice','heavy','light','vicinity','mist','fog')
STATS=('first','last','min','max','avg','stdev','mentions')
TIMES=(0,6,12,18,24)


def sequence(v,name,x):
    if not len(x):return
    a=np.asarray(x,dtype=float)
    assert np.isfinite(a).all()and name
    values=(a[0],a[-1],a.min(),a.max(),a.mean(),a.std(),len(x))
    for field,y in zip(STATS,values,strict=True):v[name+' '+field]=float(y)


def hourly(body):
    x={}
    for line in body.splitlines():
        if ':'not in line:continue
        key,tokens=line.split(':',1)
        p=tokens.split()
        if len(p)!=24 or not all(re.fullmatch(r'-|[+-]?\d+(?:\.\d+)?',r) for r in p):continue
        y=[float(r)if r!='-'else np.nan for r in p]
        sequence(x,key,[r for r in y if np.isfinite(r)])
        for lo,hi in zip(TIMES,TIMES[1:]):
            v=[r for r in y[lo:hi]if np.isfinite(r)]
            if not v:continue
            x[f'{key} average {lo}-{hi}']=float(np.mean(v))
    return x


def terminal(text):
    """Record explicit TAF codes. Zero means no such code was printed, not a forecast of absence."""
    x={}
    rows=[]
    for line in text.splitlines():
        line=line.split(' [')[0]
        if 'UTC 'not in line:continue
        tokens=line.split('UTC ',1)[1].split()
        interpretations=[term for token in tokens if (term:=taf_token(token))]
        words=' '.join(interpretations).split()
        rows.append(words)
        for token in tokens:
            m=re.fullmatch(r'(FEW|SCT|BKN|OVC|VV)(\d{3})(?:TCU|CB)?',token)
            if not m:continue
            name='cloud base '+m[1]+' in hundreds of feet'
            x[name]=min(x.get(name,1.e8),float(m[2]))
    if not rows:return {}
    x['time groups']=len(rows)
    for term in VOICE:
        seen=[i for i,r in enumerate(rows)if term in r]
        x[term+' in issued groups']=len(seen)
        x[term+' in first group']=int(0 in seen)
        x[term+' in last group']=int(len(rows)-1 in seen)
    return x


def statement(text):
    x={}
    parts=text.lower().splitlines()
    for term in TEXT_MARKS:
        pattern=r'\b'+term+r'(?:s|fall)?\b'
        x['mentions '+term]=sum(len(re.findall(pattern,line))for line in parts)
    for name,pattern in (('explicit probability',r'(?:probability \(%\)|chance of [a-z ]{2,40}?)\s+(\d+)(?=[., \n]|$)'),
                         ('explicit amount',r'precipitation amount \(inch\) (\d*\.?\d+)')):
        sequence(x,name,[float(n)for n in re.findall(pattern,text.lower())])
    return x


def health(key,d,lo,hi):
    sheet=weekly().get(key)
    if not sheet:return {}
    assert d['ts']==sheet['available']and sheet['content']==d['content']
    payload=d['body'][lo:hi]
    # Recheck the denominator and value on this passage alone. Even the context required to
    # distinguish a clinical laboratory from a public health laboratory must be present.
    recovered=observations(dict(body=payload,content=signature(payload)))
    out={}
    for name,row in sheet['measurements'].items():
        literal_value=delivered(d,row,lo,hi)
        if literal_value is None or name not in recovered:continue
        found=recovered[name]
        if found['digest']==row['digest']and found['value']==literal_value:out[name]=literal_value
    return out


def passages(d):
    key=d['uid']
    origin=d.get('origin','')
    kind=d['stream']
    if kind=='flu':
        for i,(a,b)in enumerate(d['ranges']):
            fields=health(key,d,a,b)
            if fields:yield FAMILY,i,fields
        return
    if len(d['ranges'])!=1 or list(d['ranges'][0])!=[0,len(d['body'])]:return
    if origin==NUMBER:
        label=d['channel']
        if kind=='areal':fields=literal(dict(d,stream='echo'))
        elif kind in NUMERIC:fields=hourly(d['body'])
        else:fields=literal(d)
    elif origin=='validity'and kind in REGIONAL:
        label=kind
        fields=statement(d['body'])
        fields.update(parse(d))
    elif origin=='validity'and kind=='taf':
        label=VISUAL
        fields=terminal(d['body'])
    else:return
    if fields:yield label,0,fields


def recipe():
    return dict(archive=sha(MARK),weekly=sha(CLINICAL),old=require(),program=sha(Path(__file__)),seed=SEED,
         adapters=[sha(Path(m.__file__))for m in (value_brief,value_weeklyclaims,value_register)])


def build():
    f=COMPLETE
    spec=recipe()
    if f.exists():
        assert read(f)['spec']==spec and read(f)['file']==sha(BOOK)
        return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    rows=[];hits=defaultdict(Counter);coverage=defaultdict(Counter)
    db=database()
    index={};values={};known={}
    for pos,(uid,r) in enumerate(db['views'].items()):
        exposure=defaultdict(list)
        for key in r['items']:
            if key not in known:
                d=db['docs'][key]
                assert validate(r,d)
                known[key]=[]
                for label,j,fields in passages(d):
                    text=section(d,j)
                    assert text and len(text)<=1500 and np.isfinite(list(fields.values())).all()
                    token=signature(text)
                    identifier=digest([key,token])
                    item=dict(kind=label,key=key,time=d['ts'],passage=token,
                              fields=fields,title=d['title'],issuer=d['issuer'],source=d['stream'])
                    assert item==values.setdefault(identifier,item)
                    known[key].append(identifier)
            for ref in known[key]:
                fact=values[ref]
                assert fact['time']<r['cut']
                exposure[fact['kind']].append(ref)
        hit=hits[r['task'],r['part']];eligible=coverage[r['task'],r['part']]
        for name,cases in exposure.items():
            hit[name]+=len(cases)
            eligible[name]+=1
        index[uid]=dict(exposure)
        if (pos+1)%800==0:print(utc(),len(index),len(values))
    for (t,p),cnt in hits.items():
        for label,n in cnt.items():
            rows.append(dict(task=t,phase=p,family=label,positions=coverage[t,p][label],passages=n))
    stats=dict(Counter(x['source']for x in values.values()))
    print(utc(),len(values),stats)
    save(BOOK,gzip.compress(json.dumps(dict(facts=values,index=index),sort_keys=True,allow_nan=False).encode(),mtime=0))
    publish(COMPLETE,dict(spec=spec,file=sha(BOOK),examples=len(index),families=stats,issued=utc(),
                seconds=monotonic()-start,coverage=table(STORE/'coverage.csv',rows)))


@lru_cache(1)
def directory():
    x=read(COMPLETE)
    assert x['spec']==recipe()and x['file']==sha(BOOK)
    return json.loads(gzip.decompress(BOOK.read_bytes()))


if __name__=='__main__':build()
