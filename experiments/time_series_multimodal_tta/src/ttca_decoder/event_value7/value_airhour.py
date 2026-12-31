"""Hourly meteorological bulletins by cycle. Keep the bytes of the full archive locally."""
from value_sources import RAW,SESSION,stamp,hashkey,save,read
from pathlib import Path
from datetime import date
from time import monotonic,sleep
from fcntl import flock,LOCK_EX,LOCK_NB
from argparse import ArgumentParser
from io import BytesIO
import gzip,os,requests

STORE=RAW/'hourly'
DIRECTORY='https://lamp.mdl.nws.noaa.gov/lamp/Data/archives/'
CATALOG='https://vlab.noaa.gov/web/mdl/lamp-archived-bulletins'
CLOCK='https://www.weather.gov/media/mdl/pub/lamp_hrrr_ams_new_orleans_1_6_16_final.pdf'
PRODUCT='https://vlab.noaa.gov/documents/6609493/36173392/LAMP_overview_paper_AMS2005_final.pdf'
CYCLES=(22,16)
MONTHS=tuple(f'{year:04d}{month:02d}'for year in range(2012,2016) for month in range(1,13)
             if date(2012,12,1)<=date(year,month,1)<=date(2015,11,1))
SECONDS=3.


def path(month,hour):
    assert month in MONTHS and hour in CYCLES
    return STORE/f'lmp_lavtxt.{month}.{hour:02d}z.gz'


def verify(file):
    entry=read(file.with_suffix('.json'))
    assert entry['url']==DIRECTORY+file.name
    assert entry['sha256']==hashkey(file.read_bytes())
    return entry


def get(month,hour,offline):
    dest=path(month,hour)
    url=DIRECTORY+dest.name
    if dest.with_suffix('.json').exists():return verify(dest),'saved'
    assert not offline
    for pause in (0,12,45):
        if pause:sleep(pause)
        start=monotonic()
        try:
            response=SESSION.get(url,timeout=(12,75),allow_redirects=False)
            if response.status_code in (403,429):
                raise RuntimeError('archive access unavailable '+str(response.status_code))
            if response.status_code==404:return dict(bytes=0),'not_in_archive'
            response.raise_for_status()
            body=response.content
            assert len(body)<50000000
            with gzip.GzipFile(fileobj=BytesIO(body))as f:
                chunk=f.read(65536)
                assert b'LAMP' in chunk and b'UTC'in chunk
            save(dest,body)
            record=dict(url=url,sha256=hashkey(body),directory=CATALOG,utc=stamp(),
                    seconds=monotonic()-start,bytes=len(body),cycle=hour,month=month)
            save(dest.with_suffix('.json'),record)
            return record,'new'
        except (requests.RequestException,EOFError,gzip.BadGzipFile)as err:
            if pause==45:raise RuntimeError(type(err).__name__+' at '+url)from None
        finally:sleep(max(0.,SECONDS-(monotonic()-start)))


def collect(hours,months,offline):
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    STORE.mkdir(exist_ok=True,parents=True)
    begin=monotonic()
    with (STORE/'access.lock').open('a+')as f:
        flock(f,LOCK_EX|LOCK_NB)
        for hour in hours:
            for month in months:
                rec,status=get(month,hour,offline)
                print(stamp(),month,hour,status,rec['bytes'],round(monotonic()-begin,1),flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--hours',type=int,nargs='+',choices=CYCLES,default=CYCLES)
    p.add_argument('--months',nargs='+',choices=MONTHS,default=MONTHS)
    p.add_argument('--offline',action='store_true')
    collect(**vars(p.parse_args()))
