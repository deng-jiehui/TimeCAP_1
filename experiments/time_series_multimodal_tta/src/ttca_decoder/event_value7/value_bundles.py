"""Publish compact, clocked records directly traceable to existing full bulletins."""
from value_recipe import (BASE,SCHEMAS,GUIDANCE,WEATHER,QUOTE,PUBLIC,FIELD,OUT,Path,TASKS,SPEC,SEED,SEEDS,SETUP,
        read,sha,digest,utc,monotonic,publish,table,Counter,np,ArgumentParser,lru_cache,defaultdict,VIEW)
from value_data import (CACHE,DAY,data,save_npz)
from value_sequences import (parse,signature,strips,save,encode,CYCLES,manifest,read_for,horizon,
        PERIOD,VALID,verify,SIZE,book)
from value_formula import run,plan
from collections import OrderedDict
from datetime import datetime,timezone
import json,gzip
import value_sequences,value_bulletin,value_recipe

NOTE=BASE/'editions.json'
ARCHIVE=CACHE/'recipe/bulletins.json.gz'
REFERENCE='https://www.weather.gov/media/mdl/pub/LAMP_overview_paper_AMS2005_final.pdf'
OBS=('rain or drizzle code','wet including trace','amount inch','dew point depression F',
     'temperature F','wind knots','pressure mb','visibility miles','low cloud','snow or freezing code')
PATH=('return %','realized volatility','maximum five minute gain','minimum five minute return',
      'trailing five minute return','positive move share')


def units(d):
    g=d['channel']
    item=parse(d['body'])
    if g==GUIDANCE:
        start,end=d['validity']
        assert end-start==DAY
        site=d['issuer'].split()[-1]
        original=read_for(site,start,CYCLES[0])
        assert original['when']==d['ts']and original['url']==d['url']
        x=horizon(original,start,VALID)
        np.testing.assert_array_equal(x['PPO'],item['precipitation probability %'])
        np.testing.assert_array_equal(x['POS'],item['snow conditional %'])
        np.testing.assert_array_equal(x['POZ'],item['freezing conditional %'])
        # Each 6h accumulation is placed at the last included hour of its own window.
        values=(x['PPO']*.01,x['POZ']*.01,x['POS']*.01,x['TYP'],x['P06']*.01,x['PCO'],
            x['TMP']-x['DPT'],x['WSP'],x['VIS'],x['CIG'],x['TMP'])
    elif g in (WEATHER,QUOTE):
        values=[item[x]for x in (OBS if g==WEATHER else PATH)]
    elif g==PUBLIC:
        name=next(name for name in FIELD if name in item)
        assert d['title'].startswith(name)
        values=[item[name],item['release age days']]
    else:raise KeyError(g)
    assert len(set(len(u)for u in values))==1
    return dict(zip(SCHEMAS[g],values,strict=True))


def reprint(d):
    columns=units(d)
    header=d['body'].splitlines()[0]
    if d['channel']==GUIDANCE:
        header=header.split(' Change from')[0]+' Units 0 to 1. Measurable covers six hours ending here.'
    body='\n'.join([header]+[k+' = '+encode(v)for k,v in columns.items()])
    assert 0<len(body)<=SIZE,(d['channel'],len(body))
    for k,x in parse(body).items():assert encode(columns[k])==encode(x)
    record={k:d[k]for k in ('issuer','title','channel','ts','url')}
    return dict(record,parent=d['content'],body=body,hash=signature(body))


def config():
    return dict(schema=sha(VIEW),terms=digest(SCHEMAS),capacity=SIZE,definitions=REFERENCE,
          programs=[sha(Path(m.__file__))for m in (value_bulletin,value_sequences,value_recipe)]+[sha(Path(__file__))],
          seed=SEED,edition=sha(manifest(CYCLES[0])))


def build():
    tic=monotonic()
    if NOTE.exists():
        assert read(NOTE)['cfg']==config()and read(NOTE)['output']==sha(ARCHIVE)
        return
    assert not (OUT/'frozen.json').exists()
    docs,refs=strips()
    intro=book()['views']
    result={};counts=Counter();maximum=Counter()
    for uid,keys in refs.items():
        assert uid in intro
        for k in keys:assert verify(intro[uid],docs[k])
    assert set(docs)=={k for v in refs.values()for k in v}
    for ident in sorted(docs,key=lambda k:docs[k]['ts']):
        d=docs[ident]
        q=reprint(d)
        g=d['channel']
        result[ident]=q
        counts[g]+=1
        maximum[g]=max(maximum[g],len(q['body']))
    summary=dict(articles=counts,limit=maximum,decisions=len(refs))
    b=json.dumps(dict(entries=result,offers=refs),ensure_ascii=False,sort_keys=True,allow_nan=False).encode()
    raw=gzip.compress(b,compresslevel=5,mtime=0)
    if ARCHIVE.is_file():assert gzip.decompress(ARCHIVE.read_bytes())==b
    else:save(ARCHIVE,raw)
    publish(NOTE,dict(cfg=config(),output=sha(ARCHIVE),summary=summary,utc=utc(),seconds=monotonic()-tic))
    print(utc(),summary)


@lru_cache(1)
def library():
    r=read(NOTE)
    assert r['cfg']==config()and r['output']==sha(ARCHIVE)
    return json.loads(gzip.decompress(ARCHIVE.read_bytes()))


def identity(d):return (d['channel'],d['issuer'],d['title'])


def read_all(ids,times):
    items=defaultdict(list)
    lib=library()
    for i,uid in enumerate(ids):
        used=set()
        for key in lib['offers'].get(uid,[]):
            r=lib['entries'][key]
            name=identity(r)
            assert r['ts']<times[i] and name not in used and r['hash']==signature(r['body'])
            items[name].append((i,key))
            used.add(name)
    return items


def pack(records,n,g):
    width=VALID if g==GUIDANCE else PERIOD
    x={k:np.full((n,width),np.nan)for k in SCHEMAS[g]}
    inside=np.zeros((n,width),bool)
    docs=library()['entries']
    keys=np.full(n,'','U96');moment=np.zeros(n,int)
    for j,key in records:
        d=docs[key]
        assert not keys[j]and d['channel']==g
        keys[j]=key
        assert keys[j]==key
        moment[j]=d['ts']
        fields=parse(d['body'])
        assert set(fields)==set(x)
        for k,v in fields.items():
            assert 0<len(v)<=width
            x[k][j,-len(v):]=v
            inside[j,-len(v):]=True
    return dict(x=x,inside=inside,keys=keys,time=moment)


@lru_cache(7)
def frames(t):
    u=data(t)
    return {source:pack(items,len(u['ids']),source[0])for source,items in read_all(u['ids'],u['times']).items()}


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()
