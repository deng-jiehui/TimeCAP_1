"""Public monthly VX contracts to cover every historical US-close decision plus six maturities."""
from value_sources import RAW,SESSION,save,hashkey,stamp,read
from argparse import ArgumentParser
from datetime import date,datetime,timedelta,timezone,time
from fcntl import flock,LOCK_EX,LOCK_NB
from time import monotonic,sleep
from zoneinfo import ZoneInfo
from pathlib import Path
import csv,io,json,requests,math

ROOT=RAW/'cfe'
LISTING=ROOT/'listing.json'
CATALOG='https://www-api.cboe.com/us/futures/market_statistics/historical_data/product/list/VX/'
SOURCE='https://www.cboe.com/markets/us/futures/market-statistics/historical-data/futures/'
BASE='https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/'
FIELDS=('Trade Date','Futures','Open','High','Low','Close','Settle','Change','Total Volume','EFP','Open Interest')
FIRST='2019-02'
LAST='2022-07'
SEED=2026
WAIT=2.6
NY=ZoneInfo('America/New_York')


def get(f,url,offline):
    info=f.with_suffix('.meta')
    if info.exists():
        entry=read(info)
        assert entry['url']==url and hashkey(f.read_bytes())==entry['sha256']
        return 'cached'
    if offline:raise FileNotFoundError(f)
    for pause in [0,5,16]:
        if pause:sleep(pause)
        start=monotonic()
        try:
            if f.exists():body=f.read_bytes()
            else:
                res=SESSION.get(url,timeout=(23,60),allow_redirects=False)
                assert res.url==url
                res.raise_for_status()
                if res.status_code!=200:raise ValueError('unexpected redirect')
                body=res.content
            if f==LISTING:assert '2019' in json.loads(body)
            else:assert body.startswith(b'Trade Date,Futures,Open')and b'<html'not in body
            save(f,body)
            save(info,dict(url=url,sha256=hashkey(body),source=SOURCE,seed=SEED,utc=stamp(),seconds=monotonic()-start))
            return 'new'
        except requests.RequestException as e:
            if pause==16:raise RuntimeError(type(e).__name__+' at '+url)from None
        finally:sleep(max(0.,WAIT-(monotonic()-start)))


def contracts():
    get(LISTING,CATALOG,True)
    all_=read(LISTING)
    inventory={}
    for y in range(2019,2023):
        for a in all_[str(y)]:
            if a['duration_type']!='M':continue
            day=a['expire_date']
            assert a['contract_dt']==day and a['futures_root']=='VX'
            if not FIRST<=day[:7]<=LAST:continue
            path='VX_'+day+'.csv'
            assert a['path']=='data/us/futures/market_statistics/historical_data/VX/'+path
            assert day[:7]not in inventory
            inventory[day[:7]]=(date.fromisoformat(day),ROOT/path,BASE+path)
    assert len(inventory)==42
    for key in sorted(inventory):yield inventory[key]


def available(day):
    # Use only after the end of the trade date. The NY session on the trade date never gets that close.
    return int(datetime.combine(day+timedelta(days=1),time(9,30),tzinfo=NY).timestamp())


def parse(body,expiry):
    bank={}
    it=csv.DictReader(io.StringIO(body.decode('utf8')))
    assert tuple(it.fieldnames)==FIELDS
    for a in it:
        when=date.fromisoformat(a['Trade Date'])
        assert when<=expiry and when not in bank and a['Futures']
        if when==expiry:continue
        r={k:float(a[k])if a[k].strip()else None for k in FIELDS[2:]}
        if r['Settle']is None or r['Settle']<=0.:continue
        assert all(v is None or math.isfinite(v)for v in r.values())
        bank[when]=dict(price=r,trade=when.isoformat(),expiry=expiry.isoformat(),available=available(when))
    assert len(bank)>35
    return bank


def obtain(offline):
    ROOT.mkdir(parents=True,exist_ok=True)
    start=monotonic()
    with (ROOT/'access.lock').open('a+')as f:
        flock(f,LOCK_EX|LOCK_NB)
        get(LISTING,CATALOG,offline)
        for expiry,file,url in contracts():
            status=get(file,url,offline)
            rows=parse(file.read_bytes(),expiry)
            print(stamp(),expiry,status,len(rows),round(monotonic()-start,1))


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--offline',action='store_true')
    obtain(p.parse_args().offline)
