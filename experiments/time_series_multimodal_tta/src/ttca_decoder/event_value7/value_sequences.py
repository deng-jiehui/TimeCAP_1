"""Archive issue-time strips for unanswered temporal questions. No endpoint outcomes in this module."""
from value_data import (TASKS,SEED,OUT,CACHE,DAY,read,sha,publish,np,Counter,defaultdict,lru_cache,table,
        monotonic,utc,digest,ArgumentParser,Path)
from value_bulletin import (manifest,read_for,GROUPS,locations,horizon,CYCLES,H,VALID,HISTORY)
from value_nearby import (SITES,MARK,LOCK,REGIONS,PACK,HOLD,DELAY,MAXAGE,station,PRICE,source)
from value_marketwire import (sample,fetch_price,MINUTE,MARKETS,YEARS,pd,settings,MAX_STALE,PAUSE)
from value_ground import book,BASE,signature
from value_weeklyclaims import REPORT,library,FIELD
from value_publications import short,stamp
from value_sources import save
from unittest.mock import patch
from datetime import datetime,timezone
import json,gzip
import value_bulletin,value_marketwire,value_nearby,value_weeklyclaims

AREA=BASE/'sequence'
VAULT=CACHE/'sequence'
GUIDANCE='forecast strip'
WEATHER='station observations'
QUOTE='market path'
PUBLIC='health bulletin history'
CYCLE=('guidance','weather','quotes','weekly')
SIZE=1500
VIEW=AREA/'inventory.json'
PERIOD=12


def encode(values):return ' '.join(short(v)for v in values)


def parse(body):
    fields={}
    for row in body.splitlines()[1:]:
        key,items=row.split(' = ')
        assert key and key not in fields
        fields[key]=np.array([np.nan if v=='-'else float(v)for v in items.split()])
        assert all(np.isfinite(fields[key])|np.isnan(fields[key]))
    assert len({len(r)for r in fields.values()})==1
    return fields


def document(topic,publisher,title,release,header,signals,links,region=None,validity=None):
    text='\n'.join([header]+[k+' = '+encode(v)for k,v in signals.items()])
    assert '\n'not in header and 0<len(text)<=SIZE
    fields=parse(text)
    for key,raw in signals.items():
        assert encode(fields[key])==encode(raw) and np.array_equal(np.isnan(fields[key]),np.isnan(raw))
    assert len(links)>0 and all(int(at)<=release for at,url in links)
    doc=dict(channel=topic,issuer=publisher,title=title,ts=int(release),
             origin='chronological record',stream='ordered',body=text,content=signature(text),
             url=links[-1][1],references=[[int(x),u]for x,u in links],ranges=[[0,len(text)]])
    if region:doc.update(region=region)
    if validity:doc.update(validity=[int(v)for v in validity])
    return dict(doc,uid=digest(doc))


def target(r):
    return tuple(sorted(set(locations(r['task']))&set(REGIONS)))


def projected(z):
    """Occurrence and type are separate. A type conditional on precipitation cannot itself signal occurrence."""
    return {'precipitation probability %':z['PPO'],'precipitation yes':z['PCO'],
            'rain type conditional on precipitation':z['TYP'],'snow conditional %':z['POS'],
            'freezing conditional %':z['POZ'],'rain type with precip yes':z['TYP']*z['PCO'],
            'dew point depression F':z['TMP']-z['DPT'],'wind speed':z['WSP'],
            'ceiling category':z['CIG'],'visibility category':z['VIS']}


@lru_cache(5000)
def guidance(region,cut,start,end):
    if cut!=start or end-start!=DAY or cut%DAY:return ()
    result=[]
    current,previous=CYCLES
    for site in GROUPS[region]:
        d=read_for(site,cut,current)
        if not d:continue
        assert d['when']<cut and d['time']+25*H==end-H
        z=horizon(d,start,VALID)
        if not np.isfinite(z['PPO']).all():continue
        fields=projected(z)
        refs=[(d['when'],d['url'])]
        text=('LAMP issue '+stamp(d['time'])+'. Hourly forecasts, UTC '+stamp(start)+' to '+stamp(end)+
             ' exclusive. Missing shown as -. Type alone does not indicate precipitation.')
        old=read_for(site,cut,previous)
        if old:
            assert old['when']<d['when'] and old['time']+25*H==start+(HISTORY-1)*H
            before=horizon(old,start,HISTORY)
            text+=' Change from '+stamp(old['time'])+' for the same hours.'
            refs.insert(0,(old['when'],old['url']))
            for k,v in [('PPO','precipitation chance change'),('PCO','occurrence forecast change')]:
                fields[v]=np.r_[z[k][:HISTORY]-before[k],np.full(VALID-HISTORY,np.nan)]
        title=REGIONS[region]+' '+site+' hourly precipitation onset and type forecast'
        result.append(document(GUIDANCE,'NWS LAMP '+site,title,d['when'],text,fields,refs,region,(start,end)))
    return tuple(result)


@lru_cache(5000)
def weather(region,cut):
    result=[]
    for site in GROUPS[region]:
        if site not in SITES:continue
        stamps,rows,url=station(site)
        grid=cut-DELAY-1-np.arange(PERIOD-1,-1,-1)*H
        pos=np.searchsorted(stamps,grid,side='right')-1
        readtimes=np.asarray([stamps[i]if i>=0 else 0 for i in pos])
        mask=(pos>=0)&(grid-readtimes<H)
        if not mask[-1]or cut-readtimes[-1]>MAXAGE or mask.sum()<PERIOD//2:continue
        samples=np.asarray([rows[ts] if ok else [np.nan]*11 for ts,ok in zip(readtimes,mask)],float)
        assert np.all(readtimes[mask]+DELAY<cut)
        title=REGIONS[region]+' '+site+' hourly surface observation trend and rain codes'
        header=('ASOS station reports. Hourly windows ending '+stamp(int(grid[-1]))+
             '. Last observation in each window. Blank weather code counts as no mention. Missing shown as -.')
        fields={'age at cutoff minutes':np.where(mask,(cut-readtimes)/60.,np.nan)}
        names=('rain or drizzle code','measurable precipitation','amount inch','wet including trace',
              'dew point depression F','temperature F','wind knots','pressure mb','visibility miles',
              'low cloud','snow or freezing code')
        fields.update(dict(zip(names,samples.T,strict=True)))
        at=int(readtimes[-1]+DELAY)
        result.append(document(WEATHER,'IEM ASOS '+site,title,at,header,fields,[(at,url)],region))
    return tuple(result)


def other(ticker,year):
    assert ticker==PRICE
    return PACK/'minute'/f'{ticker}_{year}.zip'


def checked(ticker,year):
    f=other(ticker,year)
    note=read(f.with_suffix('.json'))
    assert note['sha256']==sha(f)and note['clock']=='EST (UTC-5 year round)'
    assert note['key']==f'DAT_ASCII_{ticker}_M1_{year}.csv'
    return dict(note,status='ok')


def feed(symbol):
    if symbol==PRICE:
        with patch.object(value_marketwire,'check',checked),patch.object(value_marketwire,'target',other):
            tape=pd.concat([fetch_price(symbol,y)for y in YEARS])
    else:tape=pd.concat([fetch_price(symbol,y)for y in YEARS])
    tape=tape.loc[~tape.index.duplicated(keep=False)].sort_index(kind='stable')
    return tape.index.to_numpy(),tape.to_numpy()


def reports(symbol,name,cut,v,times):
    valid=np.isfinite(v)
    changes=100*np.diff(np.log(v))
    blocks=changes.reshape(PERIOD,-1)
    full=np.isfinite(blocks).all(-1)
    if not valid[-1] or full.sum()<PERIOD//2:return
    assert times[-1]==max(times)and times[-1]<=cut-HOLD<cut
    title=name+' '+symbol+' hourly direction of trading, reversals and market shocks'
    header=('HistData bid quotes. Log returns in percent. Twelve hourly windows ending at '+
            stamp(int(cut-HOLD-PAUSE))+'. Up to '+str(MAX_STALE//60)+' minutes stale. Missing shown as -.')
    fields={'return %':blocks.sum(-1),'realized volatility':np.sqrt(np.sum(blocks**2,axis=1)),
            'maximum five minute gain':blocks.max(-1),'minimum five minute return':blocks.min(-1),
            'trailing five minute return':np.where(full,blocks[:,-1],np.nan),
            'positive move share':np.where(full,(blocks>0).mean(-1),np.nan)}
    url='https://www.histdata.com/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/'+symbol
    return document(QUOTE,'HistData '+symbol,title,times[-1],header,fields,[(times[-1],url)])


def market(cuts):
    for symbol,name in {**MARKETS,PRICE:'US dollar Japanese yen'}.items():
        tape,levels=feed(symbol)
        clock=np.array(sorted(k for k in cuts if tape[0]+PERIOD*H<=k<=tape[-1]+MAX_STALE))
        query=clock[:,None]-HOLD-np.arange(PERIOD*H,-1,-5*MINUTE)[None]
        values,times=sample(tape,levels,query)
        assert np.all(times<clock[:,None])
        for i,cut in enumerate(clock):
            item=reports(symbol,name,int(cut),values[i],times[i])
            if item:yield int(cut),item


def health(cuts):
    # A rolling list of actual first releases. Source editions and denominators are kept separate.
    entries=defaultdict(list)
    for key,d in library().items():
        for name,item in d['measurements'].items():
            entries[name].append((d['available'],item['value'],d['source'],(d['content'],item['digest'])))
    for name,history in sorted(entries.items()):
        used=set();clean=[]
        for when,v,url,identity in sorted(history):
            if identity in used:continue
            used.add(identity)
            clean.append((when,v,url))
        for cut in sorted(cuts):
            early=[(ts,v,url)for ts,v,url in clean if cut-16*7*DAY<=ts<cut][-PERIOD:]
            if len(early)<3 or early[-1][0]<cut-14*DAY:continue
            at=np.asarray([a for a,_,_ in early])
            if len(np.unique(at))<len(at):continue
            text=('CDC FluView report history by publication time, irregular spacing. As of '+
                  stamp(cut)+'. Reports can describe different prior weeks. Missing shown as -.')
            yield cut,document(PUBLIC,'CDC',name+' recent reported values',int(at[-1]),text,
                  {'release age days':(cut-at)/DAY,name:[b for a,b,c in early]},[(a,c)for a,b,c in early])


def config():
    return dict(parents=[sha(MARK),sha(LOCK),sha(REPORT)],clock=[sha(manifest(h))for h in CYCLES],
       modules=[sha(Path(m.__file__))for m in (value_bulletin,value_marketwire,value_nearby,value_weeklyclaims)],
       charts={s:settings(s)for s in MARKETS},other=[sha(other(PRICE,y).with_suffix('.json'))for y in YEARS],
       program=sha(Path(__file__)),seed=SEED,maximum=SIZE,period=PERIOD)


def make(key,views):
    if key in ('guidance','weather'):
        for uid,r in sorted(views.items(),key=lambda pair:pair[1]["cut"]):
            for area in target(r):
                if r['cut']%DAY:continue
                records=weather(area,r['cut']) if key=='weather'else guidance(area,r['cut'],r['start'],r['end'])
                for d in records:yield uid,d
    else:
        cuts=defaultdict(list)
        for uid,r in sorted(views.items(),key=lambda pair:pair[1]["cut"]):cuts[r['cut']].append(uid)
        for clock,d in (market if key=='quotes'else health)(cuts):
            for uid in cuts[clock]:yield uid,d


def verify(r,d):
    assert 0<d['ts']<r['cut']<=r['start']<r['end']
    assert d['content']==signature(d['body'])and d['origin']=='chronological record'
    assert max(v[0]for v in d['references'])==d['ts']
    if 'region'in d:assert d['region']in target(r) and r['cut']-d['ts']<12*H
    if 'validity'in d:assert d['validity']==[r['start'],r['end']]
    assert d['ts']>=r['cut']-14*DAY
    return True


def build():
    now=monotonic()
    spec=config()
    if VIEW.is_file():
        assert read(VIEW)['spec']==spec
        return
    assert not (OUT/'frozen.json').exists()
    v=book()['views']
    entries={}
    for key in CYCLE:
        path=VAULT/(key+'.json.gz')
        mark=AREA/(key+'.json')
        if not mark.is_file():
            docs={};items=defaultdict(list);count=Counter()
            for uid,d in make(key,v):
                assert verify(v[uid],d)
                if d['uid']in docs:assert d==docs[d['uid']]
                docs[d['uid']]=d
                items[uid].append(d['uid'])
                count[v[uid]['task']]+=1
            assert docs
            payload=json.dumps(dict(docs=docs,items=items),sort_keys=True,allow_nan=False).encode()
            save(path,gzip.compress(payload,compresslevel=5,mtime=0))
            publish(mark,dict(spec=spec,sha=sha(path),counts=dict(count),documents=len(docs),rows=len(items),
                longest=max(len(d['body'])for d in docs.values()),utc=utc(),seconds=monotonic()-now))
        m=read(mark)
        assert m['spec']==spec and m['sha']==sha(path)
        print(utc(),key,m['documents'],m['rows'],m['longest'],round(monotonic()-now,2))
        entries[key]=sha(mark)
    publish(VIEW,dict(spec=spec,files=entries,utc=utc(),seconds=monotonic()-now))


@lru_cache(1)
def strips():
    manifest_=read(VIEW);assert manifest_['spec']==config()
    docs={};items=defaultdict(list)
    for key in CYCLE:
        path=VAULT/(key+'.json.gz');mark=AREA/(key+'.json')
        assert sha(mark)==manifest_['files'][key]and sha(path)==read(mark)['sha']
        part=json.loads(gzip.decompress(path.read_bytes()))
        assert not set(docs)&set(part['docs'])
        docs.update(part['docs'])
        for uid,refs in part['items'].items():items[uid].extend(refs)
    return docs,items


if __name__=='__main__':
    ArgumentParser().parse_args()
    build()
