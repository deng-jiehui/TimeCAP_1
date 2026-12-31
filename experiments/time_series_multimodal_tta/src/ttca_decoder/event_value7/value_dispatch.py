"""Discover quantitative facts on one actually returned passage. Retain its ID for exact matching."""
from value_pairsearch import (PUBLIC,MARK,INDEX,NUMBER,PARTS,TASKS,Path,SEED,SEEDS,OUT,CACHE,utc,
           read,digest,publish,save_npz,monotonic,np,lru_cache,ArgumentParser,sha,Counter,table,batch,
           database,defaultdict,permitted,BASE)
from value_publications import short,schema,signature
from value_factmodel import measurements
from value_sources import save
from value_data import data,targets
from replay_data import clean
import json,gzip,re
import value_factmodel

DESK=PUBLIC/'quotes'
MARKER=DESK/'complete.json'
BUNDLE=CACHE/'public_claims.json.gz'
RANGES={'point','zone'}
SINGLE={'station','regional'}
COMPACT={'options','quotes','echo'}


def group(d):
    if d['origin']==NUMBER:return d['channel']
    return d['stream']


def line_data(text):
    """Numbers with an explicit measurement key and no external units or implied zeros."""
    out={}
    for part in text.splitlines():
        if ':'not in part:continue
        label,payload=part.rsplit(':',1)
        if len(label)>44 or not re.fullmatch(r'[-\d .]+',payload):continue
        v=[float(x) for x in payload.split() if x!='-']
        if not v:continue
        out[label+' mean']=float(np.mean(v))
        out[label+' maximum']=float(max(v))
        out[label+' minimum']=float(min(v))
        if len(v)>1:out[label+' change']=float(v[-1]-v[0])
    return out


def parse(d):
    assert d['ranges']==[[0,len(d['body'])]]or d['ranges']==[(0,len(d['body']))]
    text=d['body']
    if d['origin']==NUMBER and d['stream'] in SINGLE:
        x=line_data(text)
    elif d['origin']==NUMBER and d['stream'] in COMPACT:
        # Use the literal rounded number present in the delivered article. The unrounded cache
        # is never a side channel to the reader.
        x={}
        for label,y in zip(d['columns'],d['measurements'],strict=True):
            if y is None:continue
            token=short(y)
            assert label+': '+token in text
            x[label]=float(token)
    else:
        x={k:float(v)for k,v in measurements(text).items()}
    assert np.isfinite(list(x.values())).all()
    return x


def config():
    return dict(inputs=sha(MARK),nodes=sha(INDEX),code=sha(Path(__file__)),
            extraction=sha(Path(value_factmodel.__file__)),seed=SEED)


def build():
    start=monotonic()
    cfg=config()
    if MARKER.exists():
        assert read(MARKER)['spec']==cfg and sha(BUNDLE)==read(MARKER)['output']
        return
    assert not (OUT/'frozen.json').exists()
    db=database()
    directory={};features={};counts=defaultdict(Counter)
    for stage in PARTS:
        for task,ix in targets(stage):
            z=data(task);uid=str(z['ids'][ix])
            r=db['views'][uid]
            assert r['id']==uid and r['part']==stage and r['task']==task
            out={}
            for key in r['items']:
                doc=db['docs'][key]
                if doc.get('origin')!=NUMBER and doc['stream']not in RANGES:continue
                assert permitted(r,doc)
                if len(doc['ranges'])!=1:continue
                label=group(doc)
                if key not in features:
                    x=parse(doc)
                    preview=schema(doc)if doc.get('origin')==NUMBER else doc['title']
                    features[key]=dict(fields=x,source=label,when=doc['ts'],name=doc['title'],
                              text=signature(doc['body']),issuer=doc['issuer'],preview=preview)
                if not features[key]['fields']:continue
                # A unique current edition for each publication family here. Other documents
                # stay searchable via the ordinary text reader.
                if label in out:
                    other=features[out[label]]
                    if (other['when'],out[label])>(doc['ts'],key):continue
                out[label]=key
            assert uid not in directory
            directory[uid]=out
            counts[task,stage].update(list(out))
    payload=dict(index=directory,facts=features)
    save(BUNDLE,gzip.compress(json.dumps(payload,sort_keys=True,allow_nan=False).encode(),mtime=0))
    log=[dict(task=t,phase=stage,source=s,n=n)for(t,stage),c in counts.items()for s,n in c.items()]
    publish(MARKER,dict(spec=cfg,output=sha(BUNDLE),n=len(features),positions=len(directory),
                fields=table(DESK/'inventory.csv',log),utc=utc(),seconds=monotonic()-start))
    print(utc(),len(features),len(directory),round(monotonic()-start,1))


@lru_cache(None)
def library():
    record=read(MARKER)
    assert record['spec']==config() and record['output']==sha(BUNDLE)
    return json.loads(gzip.decompress(BUNDLE.read_bytes()))


@lru_cache(32)
def by_task(t,stage):
    z=batch(t,stage);dp=library()
    listed=[dp['index'][k]for k in z['ids']]
    keys=sorted({s for r in listed for s in r})
    out={}
    for name in keys:
        rows=np.array([r.get(name,'')for r in listed])
        facts=[dp['facts'].get(k) for k in rows]
        when=np.array([v['when']if v else 0 for v in facts])
        x=[v['fields'] if v else {}for v in facts]
        assert np.all(when<z['times']) and np.array_equal(when>0,rows!='')
        out[name]=dict(document=rows,when=when,x=x)
    return out


if __name__=='__main__':build()
