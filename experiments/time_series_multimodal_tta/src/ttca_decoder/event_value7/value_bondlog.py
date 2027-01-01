"""Versioned primary documents and delayed historical series. Keep the two evidence grades distinct."""
from value_treasury import FIRST,LAST,STORE,SOURCES,REPORT,fetch,pdf,listing,read,stamp,save,hashkey
from value_data import CACHE,OUT,sha,Path,np,publish,utc,Counter,digest,monotonic,ArgumentParser,DAY,lru_cache
from value_sources import PdfReader
from datetime import datetime,timezone
from statistics import median
from io import BytesIO,StringIO
import csv,gzip,sys,json,re,value_treasury

HERE=OUT/'discovery'/'rates'
TERMS=(1,2,5,10,30)
CODES=('UST curve','MOF curve','MOF tender','UST tender')
FLOOR=3600
LOOKBACK=6
MAX_LAG=6*DAY
TENOR=('yield2','yield10','long_short','curvature','long_end','ten_vs_one')
HORIZONS=(1,5)
ISO='%Y-%m-%d'


def to_utc(d):return int(datetime.strptime(d,ISO).replace(tzinfo=timezone.utc).timestamp())


def release(code,day,ts,body,raw,url,info,source_id,grade='retrospective'):
    assert code in CODES and FIRST<=day<=LAST and to_utc(day)<ts<=to_utc(LAST)+DAY
    assert body.strip()and len(info)>0 and all(np.isfinite(list(info.values())))
    rec=dict(code=code,date=day,ts=int(ts),body=body,source_digest=raw,url=url,source_id=source_id,
             grade=grade,measure=info)
    return dict(rec,key=digest(rec))


def curves(key,raw):
    us=key=='us.csv'
    label=CODES[0 if us else 1]
    lines=raw.decode('utf-8-sig').splitlines()[0 if us else 1:]
    dt='%m/%d/%y' if us else '%Y/%m/%d'
    names=[str(t)+(' Yr'if us else 'Y') for t in TERMS]
    series={}
    for r in csv.DictReader(lines):
        day=datetime.strptime(r['Date'],dt).date().isoformat()
        if FIRST<=day<=LAST:
            assert day not in series
            series[day]=r
    rows=sorted(series)
    quotes=[]
    for i,day in enumerate(rows):
        if not us and i+1>=len(rows):break
        # JP after next actual trading day 09:30 JST plus a safety margin.
        ts=to_utc(day)+2*DAY if us else to_utc(rows[i+1])+FLOOR
        if ts>to_utc(LAST)+DAY:continue
        r=series[day]
        try:y1,y2,y5,y10,y30=[float(r[k]) for k in names]
        except ValueError:continue
        levels=np.array([y2,y10,y10-y2,2*y5-y2-y10,y30-y10,y10-y1])
        quotes.append(levels)
        m=dict(zip(TENOR,levels.tolist()))
        for n in HORIZONS:
            if len(quotes)>n:
                for k,x in zip(TENOR,levels-quotes[-1-n]):m[f'{k}_change_{n}']=float(x)
        msg=label+' annual par yields (%), archived row. '+', '.join(k+' '+v for k,v in r.items()if v)
        yield release(label,day,ts,msg,hashkey(raw),SOURCES[key],m,day)


def japan(raw):
    try:import xlrd
    except ModuleNotFoundError:
        sys.path.insert(0,str(CACHE/'reader'))
        import xlrd
    assert xlrd.__version__=='2.0.2'
    b=xlrd.open_workbook(file_contents=raw)
    for d in b.sheets():
        if not re.fullmatch(r'[0-9]+年債',d.name):continue
        tenor=int(d.name[:-2])
        assert [v.strip()for v in d.row_values(3)[6:8]]==['Amounts of Competitive Bids','Amounts of Bids Accepted']
        for i in range(5,d.nrows):
            r=d.row_values(i)
            if not isinstance(r[1],float):continue
            day=xlrd.xldate_as_datetime(r[1],b.datemode).date().isoformat()
            if not FIRST<=day<=LAST:continue
            ts=to_utc(day)+2*DAY
            if ts>to_utc(LAST)+DAY:continue
            rec=dict(years=tenor,ratio=float(r[6])/float(r[7]),high=float(r[9 if tenor==40 else 11]))
            if tenor!=40:rec['tail']=rec['high']-float(r[9])
            msg=(f'Japan Ministry of Finance {tenor}-year bonds, auction {day}. Amounts in 100 million yen. '
                 f'Competitive bids {r[6]}, bids accepted {r[7]}, high yield {rec["high"]}%.')
            if tenor!=40:msg+=f' Yield at average price {r[9]}%.'
            yield release('MOF tender',day,ts,msg,hashkey(raw),SOURCES['jp.xls'],rec,f'{d.name}:{i+1}')


def validate_pdf(doc,day):
    dt=doc.metadata.creation_date
    if not dt or not dt.tzinfo or dt.date().isoformat()!=day:return
    other=doc.metadata.modification_date
    if other and other!=dt:return
    if dt.hour<12 or dt.hour>16:return
    return int(dt.timestamp())+FLOOR


def extract(text,row):
    day=row['auction_date']
    assert 'TREASURY AUCTION RESULTS' in text and 'For Immediate Release' in text
    assert datetime.strptime(day,ISO).strftime('%B %d, %Y') in text
    assert 'CUSIP Number '+row['cusip'] in text
    def first(p):
        q=re.search(p,text,re.I)
        if not q:raise ValueError('unsupported field: '+p)
        return float(q[1].replace(',',''))
    rec=dict(years=int(row['original_security_term'].split('-')[0]),
             ratio=first(r'Bid-to-Cover Ratio: [^\n]*=\s*(\d+[.]\d+)'),
             high=first(r'High Yield\s*1\s+([0-9.]+)%'))
    assert round(rec['ratio'],2)==round(float(row['bid_to_cover_ratio']),2)
    rec['tail']=rec['high']-first(r'Median Yield\s*2\s+([0-9.]+)%')
    deal=first(r'Primary Dealer\s*\d*\s*\$[\d,]+\s*\$([\d,]+)')
    rec['dealer']=deal/first(r'Total Competitive\s*\$[\d,]+\s*\$([\d,]+)')
    assert 0<=rec['dealer']<=1
    return rec


def america(raw,log):
    for key,row in sorted(listing(raw).items()):
        body=pdf(key)
        if body is None:
            log[key]='not found'
            continue
        day=row['auction_date']
        doc=PdfReader(BytesIO(body))
        ts=validate_pdf(doc,day)
        if not ts:
            log[key]='unverified creation or modification'
            continue
        text='\n'.join(p.extract_text()for p in doc.pages)
        try:rec=extract(text,row)
        except (AssertionError,ValueError)as e:
            log[key]=str(e) or 'disagreement with register'
            continue
        url=REPORT+key[2:6]+'/'+key
        yield release('UST tender',day,ts,text,hashkey(body),url,rec,key,'issued')


def extras(rows):
    seen={}
    for d in sorted(rows,key=lambda d:(d['ts'],d['source_id'])):
        info=d['measure']
        unit=(d['code'],info['years'])
        prior=seen.setdefault(unit,[])
        recent=[q for q in prior if q['ts']<d['ts']][-LOOKBACK:]
        m=dict(info);refs=[]
        if recent:
            for k in ('ratio','tail','high','dealer'):
                if k not in info:continue
                m[k+'_surprise']=info[k]-median(q['measure'][k]for q in recent)
            refs=[q['source_id']for q in recent]
        prior.append(d)
        yield dict(d,features=m,earlier=refs)


def name(mode):return HERE/(mode+'.json')
def archive(mode):return CACHE/'bonds'/(mode+'.json.gz')


def config(keys):
    return dict(raw={k:sha(STORE/k)for k in keys},sources={k:SOURCES[k]for k in keys},
       code=sha(Path(__file__)),adapter=sha(Path(value_treasury.__file__)),first=FIRST,last=LAST,
       floor=FLOOR,maximum=MAX_LAG,previous=LOOKBACK)


def dump(mode):
    start=monotonic()
    keys=['us.json']if mode=='issued'else ['us.csv','jp.csv','jp.xls']
    cfg=config(keys)
    path=name(mode)
    if path.is_file():
        assert read(path)['config']==cfg and read(path)['output']==sha(archive(mode))
        return
    items=[];reject={}
    for k in keys:
        raw=fetch(k,SOURCES[k])
        if k.endswith('csv'):items.extend(curves(k,raw))
        elif k=='jp.xls':items.extend(extras(japan(raw)))
        else:items.extend(extras(america(raw,reject)))
    assert len(items)>0 and len(set(x['key']for x in items))==len(items)
    assert all(d['grade']==mode for d in items)
    blob=json.dumps(items,allow_nan=False,sort_keys=True).encode()
    dest=archive(mode)
    if dest.is_file():assert gzip.decompress(dest.read_bytes())==blob
    else:save(dest,gzip.compress(blob,mtime=0))
    count=Counter(d['code']for d in items)
    publish(path,dict(config=cfg,output=sha(dest),n=count,excluded=reject,seconds=monotonic()-start,utc=utc()))
    print(utc(),count,Counter(reject.values()))


@lru_cache(2)
def records(mode):
    r=read(name(mode))
    assert r['config']==config(r['config']['raw']) and r['output']==sha(archive(mode))
    return json.loads(gzip.decompress(archive(mode).read_bytes()))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('group',choices=['retrospective','issued'])
    dump(p.parse_args().group)
