"""TFX Nikkei and DJIA daily futures. Only older days, never a bar settling at prediction time."""
from value_data import (OUT,TASKS,SPEC,SEED,SEEDS,SETUP,Path,sha,digest,read,publish,table,np,CACHE,
      monotonic,utc,ArgumentParser,data,save_npz,lru_cache,defaultdict,Counter,DAY)
from value_mosaic import SITES,REGIONS,locations
from value_sources import SESSION,save,hashkey
from value_outreach import FILE,CASES,PLAN,plans_ as prompts
import value_outreach,value_mosaic
import re,json,csv,os,gzip,io,time,requests
from urllib.parse import urlencode,urlparse,urljoin
from datetime import datetime,timezone,timedelta
from collections import OrderedDict
from hashlib import sha256
from fcntl import flock,LOCK_EX,LOCK_NB
from contextlib import contextmanager
from zoneinfo import ZoneInfo
from math import radians,degrees,atan2,cos,sin,asin,hypot

ROOM=PLAN/'derivatives'
LOCAL=CACHE/'derivatives'
PROOF=ROOM/'confirmation.json'
WEBSITE='https://www.tfx.co.jp/en/historical/cfd/'
SERVICE='https://www.tfx.co.jp/historical/cfd/result'
TERMS='https://www.tfx.co.jp/publication/pdf/kaishya1910_e.pdf'
HOUR=3600
LAG=30*HOUR # D 00:00 UTC + 30h, at least 9h after the main US close of trading date D
SPAN=7*DAY
PERIODS=(('2019-01-01','2019-12-31'),('2020-01-01','2020-12-31'),
         ('2021-01-01','2021-12-31'),('2022-01-01','2022-01-05'))
SYMBOLS=('NKY/JPY','DJI/JPY','N21/JPY','D21/JPY','N22/JPY','D22/JPY')
OPTIONS=('settlement_price open high low last day_settlement_price day_before_ratio equivalent_rate '
         'divident_equivalent trading_volume open_interest').split()
HEADER='商品名,Product,取引日,前日清算価格,始値,高値,安値,終値,当日清算価格,前日比,金利相当額,配当相当額,取引数量,建玉数量'.split(',')
ASSETS=('Nikkei 225','DJIA')
PATTERN=re.compile(r'^(Nikkei 225|DJIA) Daily Futures contract(?: with Reset Date(20\d\d))?$')
UTC=timezone.utc


def clock(text):return int(datetime.fromisoformat(text).replace(tzinfo=UTC).timestamp())


def address(lo,hi):
    par={'submit_type':'csv','period_start_type':'date','period_end_type':'date'}
    for side,d in (('start',lo),('end',hi)):
        for k,v in zip(('year','month','day'),d.split('-'),strict=True):par['period_'+side+']['+k]=int(v)
    par['product_type2][']=list(SYMBOLS)
    par['get_preference][']=OPTIONS
    args={'HistoricalCfdData['+k+']':v for k,v in par.items()}
    return SERVICE+'?'+urlencode(args,doseq=True)


def amount(q):
    val=q.strip().replace(',','')
    if val in ('','-','ー','--'):return None
    return float(val)


def records(raw,lo,hi):
    lines=csv.reader(io.StringIO(raw.decode('cp932')))
    start=next(lines)
    assert start[0]=='期間指定'and start[1].replace('/','-')==lo+'～'+hi,start
    next(lines)
    title=next(lines)
    assert title==HEADER,title
    for line,q in enumerate(lines,4):
        if not q:continue
        assert len(q)==len(title)
        kind=PATTERN.fullmatch(q[1])
        assert kind,q[1]
        day=q[2].replace('/','-')
        assert lo<=day<=hi
        prev,open_,high,low,close,price,move,rate,div,volume,interest=map(amount,q[3:])
        valid=all(v is not None and v>0 for v in (open_,high,low,close,price))
        if valid:
            assert low<=open_<=high and low<=close<=high
        yield dict(index=kind[1],expiry=kind[2],line=line,day=day,issued=clock(day)+LAG,previous=prev,
            first=open_,high=high,low=low,close=close,price=price,move=move,rate=rate,dividend=div,
            volume=volume,interest=interest,admit=valid and volume is not None and volume>0)


def acquire(lo,hi,offline):
    now=monotonic();url=address(lo,hi);p=LOCAL/(lo+'_'+hi+'.csv')
    if p.is_file():buf=p.read_bytes()
    else:
        if offline:raise FileNotFoundError(p)
        r=SESSION.get(url,timeout=(12,90),allow_redirects=False)
        if r.status_code!=200:raise RuntimeError('TFX HTTP '+str(r.status_code))
        if 'cfd_result.csv'not in r.headers.get('Content-Disposition',''):raise ValueError('No TFX archive for '+lo)
        buf=r.content
        time.sleep(max(0.,2.-(monotonic()-now)))
    rows=list(records(buf,lo,hi))
    assert rows and set(r['index']for r in rows)==set(ASSETS)
    assert len(set((r['index'],r['expiry'],r['day'])for r in rows))==len(rows)
    if not p.is_file():save(p,buf)
    d=dict(url=url,file=p.name,sha=sha(p),n=len(rows),admit=sum(x['admit']for x in rows),dates=[lo,hi])
    save(p.with_suffix('.json'),d)
    return d,rows


def spec():
    return dict(program=sha(Path(__file__)),seed=SEED,proposal=sha(FILE),prefix=sha(SETUP),source=WEBSITE,
        hours=TERMS,service=SERVICE,delay=LAG,venues=list(SYMBOLS),periods=[list(x)for x in PERIODS])


def run(offline):
    cfg=spec();start=monotonic();files=[];counts=Counter()
    if PROOF.is_file():
        assert read(PROOF)['spec']==cfg
        return
    assert not(OUT/'frozen.json').exists()
    cap=max(int(data(t)['times'].max())for t in TASKS if SPEC[t]['calendar']=='C2')
    assert clock(PERIODS[-1][1])+LAG<cap<=clock(PERIODS[-1][1])+LAG+DAY
    LOCAL.mkdir(exist_ok=True,parents=True)
    with (LOCAL/'acquire.lock').open('a+')as f:
        flock(f,LOCK_EX|LOCK_NB)
        for lo,hi in PERIODS:
            d,rows=acquire(lo,hi,offline)
            files.append(d)
            c=Counter(' '.join([x['index'],x['expiry']or 'perpetual'])for x in rows if x['admit'])
            print(utc(),lo,d['n'],d['admit'],dict(c),flush=True)
            counts.update(c)
    publish(PROOF,dict(spec=cfg,files=files,counts=dict(counts),utc=utc(),seconds=monotonic()-start))


@lru_cache(1)
def journal():
    note=read(PROOF)
    assert note['spec']==spec()
    rows=[]
    for j,(d,(lo,hi))in enumerate(zip(note['files'],PERIODS,strict=True)):
        path=LOCAL/d['file']
        assert d['url']==address(lo,hi) and sha(path)==d['sha']
        rows.extend(item|dict(part=j)for item in records(path.read_bytes(),lo,hi)if item['admit'])
    return rows


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--offline',action='store_true')
    run(p.parse_args().offline)
