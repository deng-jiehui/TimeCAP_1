"""Archived external statements. Treat daily estimates and subsequently released numbers separately."""
from value_data import (CACHE,OUT,SEED,SEEDS,TASKS,sha,Path,read,publish,table,utc,monotonic,np,
   lru_cache,ArgumentParser,DAY,digest,Counter,defaultdict,SETUP)
from value_dates import bank as calendar,ZONE,MANIFEST
from value_sources import SESSION,hashkey,save
from datetime import datetime,date,timedelta
import json,io,re
from zipfile import ZipFile
import xml.etree.ElementTree as XML
import value_dates,value_sources

HOME=CACHE/'release_library'/'prices'
SITE=OUT/'price_notices'
SOURCE='https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting'
INDEX='https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/pcpi'
FILES={'month.json':('https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_month.json?sc_lang=en',
 '120e4480d4c2ba63c65203914de8b51f36c199cd60ce4e2fdb60951ba4f7590b'),
 'pcpi.xlsx':('https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/pcpiMvMd.xlsx?sc_lang=en&hash=E41A743DC6423F950B10C3DE7A4F674D',
 '246811141a1e165e5c69abaa726e4830d9691c9df0ca3ef647f7d5a695a451d0')}
START=date(2018,12,1)
STOP=date(2022,1,7)
TITLES=('CPI Inflation','Core CPI Inflation','PCE Inflation','Core PCE Inflation')
SERIES=('cpi','core_cpi','pce','core_pce')
REPORT=SITE/'editions.json'
FOLDER=HOME/'vintage.json'
BUFFER=24


def load(name,fetch=False):
    url,version=FILES[name];f=HOME/name;check=HOME/(name+'.json')
    if not f.exists()and fetch:
        with SESSION.get(url,allow_redirects=False,timeout=(10,40))as response:
            if response.status_code!=200:raise ValueError(response.status_code)
            payload=response.content
            if len(payload)>20_000_000 or hashkey(payload)!=version:
                raise ValueError('Revised source. Use the original signed snapshot or a separate version.')
            save(f,payload)
            save(check,dict(link=url,sha=version,utc=utc(),modified=response.headers.get('Last-Modified')))
    x=read(check)
    assert url==x['link']and sha(f)==x['sha']==version
    return f.read_bytes()


def monthly_index(raw):
    # Retain historical columns only. The latest series is never substituted for a first edition.
    with ZipFile(io.BytesIO(raw))as b:
        parts=['xl/sharedStrings.xml','xl/worksheets/sheet1.xml']
        assert all(b.getinfo(k).file_size<40_000_000 for k in parts)
        data,sheet=[b.read(k)for k in parts]
    labels=[x.find('{*}t').text for x in XML.fromstring(data)]
    def value(cell):
        v=cell.findtext('{*}v')
        return labels[int(v)]if cell.get('t')=='s'else float(v)
    def column(cell):return re.match(r'[A-Z]+',cell.get('r'))[0]
    rows=XML.fromstring(sheet).find('{*}sheetData')
    columns={}
    for cell in rows[0][1:]:
        y,m=map(int,re.fullmatch(r'PCPI(\d\d)M(\d{1,2})',value(cell)).groups())
        at=date(2000+y, m,1)
        if START<=at<STOP:columns[column(cell)]=at
    assert len(set(columns.values()))==len(columns)
    out={}
    for row in rows[1:]:
        if not len(row):continue
        assert column(row[0])=='A'
        k=date.fromisoformat(value(row[0]).replace(':','-')+'-01')
        if not START-timedelta(days=65)<=k<STOP:continue
        for cell in row[1:]:
            c=column(cell)
            if c not in columns or columns[c]<=k:continue
            v=value(cell)
            if isinstance(v,float)and v>0:
                out[columns[c],k]=v
    return out


def previous(day):return (day.replace(day=1)-timedelta(days=1)).replace(day=1)


def published(label,reference):
    # The extra chart labels (e.g. "CPI Sep") shift the x-axis. Every data point carries its own date.
    m,d=map(int,re.fullmatch(r'(\d\d)/(\d\d)',label).groups())
    out=date(reference.year+int(m<reference.month),m,d)
    if not 0<=(out-reference).days<=123:raise ValueError('date too far from period')
    return out


def rows(month):
    ref=datetime.strptime(month['chart']['subcaption'],'%Y-%m').date()
    if not START<=ref<STOP:return
    names=tuple(k['seriesname']for k in month['dataset'])
    assert names==TITLES+tuple('Actual '+s for s in TITLES)
    for i,s in enumerate(month['dataset']):
        field=SERIES[i%4];actual=i>=4;last=None
        for j,r in enumerate(s['data']):
            if r['value']=='':continue
            role,md,n,tag=r['tooltext'].split('{br}')
            issued=published(md,ref)
            if issued>=STOP:continue
            assert float(n)==float(r['value'])and np.isfinite(float(n))
            assert last is None or issued>last
            assert ('Actual'in role)==actual and TITLES[i%4].split(' Inflation')[0]in role
            if actual:assert last is None and previous(issued)>=ref
            last=issued
            # Allow the complete local calendar day and an additional 24 hours.
            stamp=datetime.combine(issued+timedelta(days=1),datetime.min.time(),tzinfo=ZONE)
            time=int(stamp.timestamp()+3600*BUFFER)
            yield dict(period=ref.isoformat(),field=field,actual=actual,value=float(n),date=issued.isoformat(),
                   row=j,measure=i,label=tag,time=time)


def first_statement(row,idx,plans):
    ref=date.fromisoformat(row['period']);published_=date.fromisoformat(row['date'])
    edition=published_.replace(day=1)
    assert previous(edition)==ref
    now=idx[edition,ref];then=idx[edition,previous(ref)]
    actual=100*(now/then-1.)
    timing=published_.isoformat()in plans[published_.year]['plans']['Consumer Price Index']['dates']
    return dict(period=row['period'],release=row['date'],matched_plan=timing,stated=row['value'],
       vintage=actual,discrepancy=float(abs(actual-row['value'])),equal_at_printed_tenth=round(actual,1)==round(row['value'],1))


def profile():
    return dict(code=sha(Path(__file__)),data={k:v[1]for k,v in FILES.items()},seed=SEED,seeds=list(SEEDS),
      schedule=sha(MANIFEST),first=START.isoformat(),end=STOP.isoformat(),reserve=BUFFER,links=[SOURCE,INDEX],
      dependencies=[sha(Path(m.__file__))for m in (value_dates,value_sources)])


def scan():
    content=json.loads(load('month.json'));idx=monthly_index(load('pcpi.xlsx'));plans=calendar()
    records=[v for month in content for v in rows(month)]
    times=defaultdict(list);checks=[]
    for r in records:
        times[r['period'],r['field']].append(r)
        if r['actual']and r['field']=='cpi':
            checks.append(first_statement(r,idx,plans))
    for k,events in times.items():
        predictions=[v['time']for v in events if not v['actual']]
        truth=[v['time']for v in events if v['actual']]
        assert len(predictions)==len(set(predictions))and len(truth)<=1
        if truth:assert not predictions or max(predictions)<min(truth)
    return records,checks


@lru_cache(1)
def book():
    start=monotonic()
    if not REPORT.exists():
        assert not (OUT/'frozen.json').exists()
        records,checks=scan()
        publish(FOLDER,dict(records=records,cfg=profile()))
        publish(REPORT,dict(cfg=profile(),file=sha(FOLDER),rows=table(REPORT.with_suffix('.csv'),checks),
          available=len(records),firsts=sum(v['actual']for v in records),utc=utc(),seconds=monotonic()-start))
    v=read(REPORT);assert v['cfg']==profile()and v['file']==sha(FOLDER)and v['rows']==sha(REPORT.with_suffix('.csv'))
    return read(FOLDER)['records']


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=('acquire','check','seal'))
    k=p.parse_args().stage
    if k=='acquire':
        for name in FILES:print(utc(),name,len(load(name,True)))
    elif k=='check':
        rec,check=scan()
        print(len(rec),len(check),sum(x['matched_plan']for x in check),sum(x['equal_at_printed_tenth']for x in check))
        print([x for x in check if not x['matched_plan']or x['discrepancy']>.0001][:7])
    else:print(utc(),len(book()))
