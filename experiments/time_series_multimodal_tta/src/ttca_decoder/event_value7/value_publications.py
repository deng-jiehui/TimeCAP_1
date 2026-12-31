"""Add verifiable measurement editions to the same searchable public text catalogue as the news."""
from value_books import (TASKS,PARTS,ROOT,RECORD,CACHE,OUT,DAY,Path,read,publish,table,digest,sha,np,
             lru_cache,monotonic,utc,Counter,defaultdict,ArgumentParser,signature,locations,check,catalogue)
from value_before import (SYMBOLS,aligned,flag as wire,MARKETS,VOLATILITY)
from value_hourcard import fetch,flag as hourly,AGENCY,NEAR,NEIGHBOR,FULL,FAR,REGIONS
from value_windowfeed import get,MAP,index as dated
from value_data import data,SEED
from value_index import storage,META,vi,query,vector_text
from value_sources import save
from replay_data import stamp
from value_frontier import split,limit
from value_archive import admit
from datetime import datetime,timezone
import json,gzip

PUBLIC=ROOT/'public'
FILE=CACHE/'augmented.json.gz'
MARK=PUBLIC/'complete.json'
LAB='new_public_cards'
INDEX=META/(LAB+'.json')
NUMBER='released fields'
# Each is a real archived publication or a deterministic table of values from the cited raw release.
# A topic is a field of the index, never a menu exposed to the LLM.
SOURCES=('station','regional','echo','quotes','options')
NAME='price bulletin'
MAPPED=((FULL,'station'),(FAR,'regional'))


def short(v):
    return '-' if not np.isfinite(v)else f'{v:.5g}'


def listing(publisher,type_,title,body,clock,ref,columns,x,source,region=None,validity=None):
    assert 0<len(body)<=1500 and len(columns)==len(x) and np.isfinite(x).any()
    assert len(set(columns))==len(columns)
    doc=dict(issuer=publisher,origin=NUMBER,ts=int(clock),stream=type_,title=title,body=body,url=ref,
             content=signature(body),ranges=[[0,len(body)]],columns=list(columns),
             channel=source,measurements=[float(v)if np.isfinite(v)else None for v in x])
    if region is not None:doc['region']=region
    if validity is not None:doc['validity']=list(map(int,validity))
    return dict(doc,uid=digest(doc))


def financial(r):
    cut=r['cut']
    for key in SYMBOLS:
        tape=aligned(key)
        i=np.searchsorted(tape['clock'],cut)
        assert tape['clock'][i]==cut
        when=int(tape['when'][i])
        if not when:continue
        assert when<cut
        a=tape['x'][i]
        terms=tape['fields'].tolist()
        if key in MARKETS:
            title=MARKETS[key]+' intraday quote moves, volatility and largest price shocks'
            who='HistData '+key
            type_='quotes'
            source='https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/'+key
            prefix='Historical bid quotes. Log returns in percent. Range and volatility over the last 12 hours.'
        else:
            title=VOLATILITY[key]+' implied volatility change and option market risk'
            who='Cboe '+key
            type_='options'
            source='https://cdn-api.cboe.com/api/global/us_indices/daily_prices/'+key+'_History.csv'
            prefix='Lagged implied volatility. Historical closing levels and changes in natural logs.'
        body=prefix+' Available as of '+stamp(when)+'. '+'. '.join(n+': '+short(v)for n,v in zip(terms,a))+'.'
        yield listing(who,type_,title,body,when,source,terms,a,key)


def local(r):
    t,i=r['task'],r['i']
    regions=set(locations(t))&set(REGIONS)
    if not regions:return
    reg,=regions
    for key,group in MAPPED:
        view=fetch(t,key,'labels')
        u=int(view['times'][i,1])
        if not u:continue
        assert view['ids'][i]==r['id'] and u<r['cut']==r['start']
        dt=datetime.fromtimestamp(r['cut']-2*3600,timezone.utc)
        url='https://lamp.mdl.nws.noaa.gov/lamp/Data/archives/lmp_lavtxt.'+dt.strftime('%Y%m.%Hz.gz')
        yield listing(AGENCY,group,str(view['titles'][i,1]),str(view['body'][i,1]),u,url,
              view['terms'].tolist(),view['values'][i,1],key,reg,(r['start'],r['end']))
    chart=get(t,'releases',MAP)
    ts=int(chart['times'][i,1])
    if not ts:return
    assert chart['ids'][i]==r['id'] and ts==r['cut']-600
    city=REGIONS[reg]
    dt=datetime.fromtimestamp(r['cut']-1800,timezone.utc)
    title=city+' regional radar precipitation echoes and coverage'
    terms,x=chart['terms'].tolist(),chart['values'][i,1]
    url=dt.strftime('https://iem.weather.im/archive/data/%Y/%m/%d/GIS/uscomp/n0r_%Y%m%d%H%M.png')
    msg='N0R regional radar, measured '+stamp(int(dt.timestamp()))+'. Missing echoes do not prove dry weather. '
    body=msg+'. '.join(n+': '+short(v)for n,v in zip(terms,x))+'.'
    yield listing('IEM N0R', 'echo',title,body,ts,url,terms,x,MAP,reg)


def plans():
    return dict(preexisting=sha(RECORD),hourly=sha(hourly()),observed=sha(dated('releases')),
                sources=[sha(wire(k))for k in SYMBOLS],code=sha(Path(__file__)),seed=SEED)


def permitted(r,d):
    if d.get('origin')==NUMBER:
        assert d['ts']<r['cut'] and admit(r,d)
        if 'validity'in d:assert d['validity']==[r['start'],r['end']]
        assert d['content']==signature(d['body'])and d['ranges']==[[0,len(d['body'])]]
        assert d['uid']==digest({k:v for k,v in d.items()if k!='uid'})
    else:check(r,d)
    return True


def build():
    cfg=plans()
    if MARK.exists():
        assert read(MARK)['spec']==cfg and read(MARK)['sha']==sha(FILE)
        return
    assert not (OUT/'frozen.json').exists()
    start=monotonic()
    base=catalogue()
    extra={};catalog={}
    counts=defaultdict(Counter)
    for uid,r in base['views'].items():
        book=[];seen=set()
        for item in (*financial(r),*local(r)):
            permitted(r,item)
            k=item['uid']
            assert k not in base['docs'] and k not in seen and item==extra.setdefault(k,item)
            seen.add(k);book.append(k)
            counts[r['task'],r['part']][item['stream']]+=1
        catalog[uid]=book
        if len(catalog)%1024==0:print(utc(),len(catalog),len(extra),round(monotonic()-start,1),flush=True)
    obj=dict(docs=extra,by_query=catalog)
    save(FILE,gzip.compress(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False).encode(),mtime=0))
    rows=[dict(task=t,part=s,**{g:c[g]for g in SOURCES})for (t,s),c in counts.items()]
    publish(MARK,dict(spec=cfg,sha=sha(FILE),clock_rows=len(catalog),documents=len(extra),
        table=table(PUBLIC/'coverage.csv',rows),seconds=monotonic()-start,utc=utc()))
    print(utc(),len(catalog),len(extra),round(monotonic()-start,1))


@lru_cache(1)
def addition():
    h=read(MARK)
    assert h['spec']==plans()and h['sha']==sha(FILE)
    return json.loads(gzip.decompress(FILE.read_bytes()))


def contract():
    return dict(source=sha(MARK),program=sha(Path(__file__)),model=vi.EMB.name,seed=SEED)


def vector_inputs():
    for d in addition()['docs'].values():
        yield vector_text(d,0)
        # Only the first variant includes actual announcement data. The second is a schema preview.
        yield schema(d)


def schema(d):
    # An index description. No read of the document value, validity flags, or a key from another action.
    return d['title']+' '+d['issuer']+' '+' '.join(d['columns'])


def embed(physical):
    with storage():vi.ingest(LAB,vector_inputs(),physical,contract())


@lru_cache(1)
def database():
    addition_=addition()
    base=catalogue()
    docs={**base['docs'],**addition_['docs']}
    assert len(docs)==len(base['docs'])+len(addition_['docs'])
    views={}
    for uid,r in base['views'].items():
        extra=addition_['by_query'][uid]
        if not all(permitted(r,docs[k])for k in extra):raise AssertionError(uid)
        all_items=[*r['items'],*extra]
        full=dict(r,items=all_items)
        fresh,previous=split(full,docs,limit(r))
        # A forecast or published advance notice for the exact target interval remains actionable.
        valid=[k for k in previous if docs[k].get('origin')=='validity'and
                    docs[k]['interval']==[r['start'],r['end']]]
        views[uid]=dict(r,items=[*fresh,*valid])
    return dict(views=views,docs=docs)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=('build','embed'))
    p.add_argument('--physical',type=int,choices=(0,1))
    a=p.parse_args()
    if a.action=='build':build()
    else:embed(a.physical)
