"""As-of issuer announcements. Use the public release clock, not the report date. No future event schedule."""
from value_data import (CACHE,OUT,SETUP,SEED,SEEDS,TASKS,DAY,Path,sha,read,publish,save_npz,table,
      np,digest,ArgumentParser,lru_cache,utc,monotonic,Counter,defaultdict,data)
from value_sources import save,hashkey,SESSION
from value_discover import file as discovery
from datetime import datetime,timezone
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
import requests

DATASET='ZipLime/sec-8k-events'
REV='4ff35c51494dc94a30d842a23186e72dc6cdca25'
RESOURCE='data/earnings_8k/part-00000.parquet'
PAGE='https://huggingface.co/datasets/'+DATASET
URL=PAGE+'/resolve/'+REV+'/'+RESOURCE
MIRROR=URL.replace('huggingface.co','hf-mirror.com')
CHECKSUM='1e78a7ee86e846038e40d6dc52b85738de1b4bc65cc745d2e6b19358f83ee578'
SIZE=134493738
START=2010
DELAY=3600
RAW=CACHE/'raw/corporate'/'earnings.parquet'
ROOT=OUT/'field_guide/filings'
MARK=ROOT/'complete.json'
COLUMNS=('accession_no','item_code','cik','knowledge_date','knowledge_estimated',
          'is_amendment','source_url')
TIMING='2026 metadata reconstruction. SEC acceptance plus 1 hour, no imputations, no amendments.'
TERMS=('count','previous','advance','year','week','usual','deviation','daily')
YEARS=52*7*DAY
HEADLINE='SEC earnings announcements on Form 8-K Item 2.02. Counts, time distribution and prior-year intensity'
LABEL='Domestic US filings disclosed in EDGAR'


def acquire(offline):
    if RAW.is_file():
        assert RAW.stat().st_size==SIZE and sha(RAW)==CHECKSUM
        return
    if offline:raise FileNotFoundError(RAW)
    for url in (URL,MIRROR):
        try:
            with SESSION.get(url,timeout=(20,150),stream=True)as r:
                if r.status_code!=200:continue
                x=r.content
            if len(x)==SIZE and hashkey(x)==CHECKSUM:
                save(RAW,x)
                return
        except requests.RequestException:continue
    raise RuntimeError('could not verify '+URL)


def groups(cut):
    acquire(True)
    f=pq.read_table(RAW,columns=list(COLUMNS),use_threads=False).to_pandas(use_threads=False)
    assert str(f.knowledge_date.dt.tz)=='UTC'and (f.item_code=='2.02').all()
    assert f.accession_no.is_unique
    first=int(datetime(START,1,1,tzinfo=timezone.utc).timestamp())
    f['issued']=f.knowledge_date.astype('int64')//10**9
    f['usable']=f.issued+DELAY
    rows=f.loc[(f.issued>=first)&(f.usable<cut)]
    a=rows.loc[~rows.knowledge_estimated&~rows.is_amendment].copy()
    a=a.sort_values(['usable','accession_no'])
    prefixes='https://www.sec.gov/Archives/edgar/data/'+a.cik.astype(int).astype(str)+'/'
    targets=prefixes+a.accession_no.str.replace('-','',regex=False)
    assert (targets==a.source_url).all()
    assert np.all(np.diff(a.usable)>=0)and a.usable.max()<cut
    v=dict(time=a.usable.to_numpy(np.int64),issued=a.issued.to_numpy(np.int64),
        identity=a.cik.to_numpy(str),record=a.accession_no.to_numpy(str))
    return v,dict(input=len(f),inside=len(rows),estimated=int(rows.knowledge_estimated.sum()),
        amended=int(rows.is_amendment.sum()),eligible=len(a),companies=int(a.cik.nunique()),
        clock=TIMING,first=first,cut=int(cut))


def between(ts,start,end):
    i,j=np.searchsorted(ts,[start,end],'left')
    return int(i),int(j)


def evidence(ts,clock,period):
    # A lagged comparison is drawn from public history even for the forward-looking window.
    assert 0<period<YEARS
    end=int(clock);a,b=between(ts,end-DAY,end)
    if b==0 or end-ts[b-1]>7*DAY:return None
    prefix=ts[:b]
    assert prefix[-1]<end
    def count(lo,hi):
        assert lo<=hi<=end
        p,q=between(prefix,lo,hi)
        return q-p
    current=b-a
    prev=count(end-2*DAY,end-DAY)
    advance=count(end-YEARS,end+period-YEARS)
    last=count(end-DAY-YEARS,end-YEARS)
    week=count(end-7*DAY,end)
    old=np.array([count(end-DAY-7*j*DAY,end-7*j*DAY)for j in range(1,14)])
    usual=float(np.median(old))
    delta=float((current-usual)/(1.+np.sqrt(usual)))
    daily=count(end-period,end)
    return dict(values=[current,prev,advance,last,week,usual,delta,daily],
             through=int(prefix[-1]),rows=[a,b],older=len(prefix))


def description(r):
    v=r['values']
    return (f'{HEADLINE}. Latest 24h: {int(v[0])}. Prior 24h: {int(v[1])}. '
      f'In the same weekday interval 52 weeks earlier, following period: {int(v[2])}, '
      f'preceding 24h: {int(v[3])}. Last seven days: {int(v[4])}. '
      f'Prior 13 weekday count median: {v[5]:g}. Standardized deviation: {v[6]:.6f}. '
      f'Last period: {int(v[7])}. Counts of filings only, not earnings figures or company statements.')


def config():
    return dict(program=sha(Path(__file__)),clock=sha(SETUP),proposed=sha(discovery('cal')),
       seed=SEED,reference=PAGE,revision=REV,canonical=URL,source_hash=CHECKSUM,bytes=SIZE,
       publication=TIMING,pyarrow=pa.__version__,pandas=pd.__version__,min_year=START,delay=DELAY,
       fields=list(TERMS),read_columns=list(COLUMNS))


def build(offline):
    tic=monotonic()
    acquire(offline)
    f=MARK.with_suffix('.npz');cfg=config()
    if MARK.is_file():
        assert read(MARK)['spec']==cfg and read(MARK)['hash']==sha(f)
        return
    assert not (OUT/'frozen.json').is_file()
    cut=int(max(data(t)['times'].max()for t in TASKS))
    inputs,info=groups(cut)
    dates=[]
    for t in TASKS:
        d=data(t)
        for j in np.flatnonzero(d['source']!='support'):
            dates.append((int(d['times'][j]),int(d['end'][j]-d['start'][j])))
    records=[];series=[]
    for clock,p in sorted(set(dates)):
        r=evidence(inputs['time'],clock,p)
        if not r:continue
        v=r['values'];v[6]=round(v[6],6)
        text=description(r)
        assert r['through']<clock and len(text)<1500
        records.append(dict(cut=clock,period=p,published=r['through'],begin=r['rows'][0],end=r['rows'][1],
            digest=hashkey(text.encode())))
        series.append(v)
    storage=inputs|dict(clock=np.array([r['cut']for r in records]),period=np.array([r['period']for r in records]),
        latest=np.array([r['published']for r in records]),x=np.array(series))
    if f.exists():
        with np.load(f,allow_pickle=False)as prev:
            for k,v in storage.items():np.testing.assert_array_equal(prev[k],v)
    else:save_npz(f,**storage)
    publish(MARK,dict(spec=cfg,info=info,hash=sha(f),receipts=table(f.with_suffix('.csv'),records),
           count=len(records),seconds=monotonic()-tic,utc=utc()))
    print(utc(),info,len(records),round(monotonic()-tic,2))


@lru_cache(1)
def load():
    f=MARK.with_suffix('.npz');r=read(MARK)
    assert r['spec']==config()and r['hash']==sha(f)and r['receipts']==sha(f.with_suffix('.csv'))
    assert sha(RAW)==CHECKSUM
    with np.load(f,allow_pickle=False)as src:
        assert np.all(src['latest']<src['clock'])
        return {(int(a),int(b)):(int(c),x)for a,b,c,x in zip(src['clock'],src['period'],src['latest'],src['x'],strict=True)}


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true')
    build(p.parse_args().offline)
