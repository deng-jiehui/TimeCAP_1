"""Freeze the issue-time archive for the analog experiment. No event labels are used."""
import argparse
import hashlib
import io
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ablation_stats import RUNS, read, sha, write

DEFAULT = RUNS / 'timecap_issued_analogs_k32_seed2026'
STATIONS = dict(weather_ny='KLGA', weather_sf='KSFO', weather_hs='KHOU', Boston='KBOS', Dallas='KDAL')
URL = 'https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py'


def archive(out):
    dest = out / 'issues'
    dest.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=5, backoff_factor=4, status_forcelist=[429, 502, 503, 504])))
    for city, station in STATIONS.items():
        path = dest / (city + '.csv')
        manifest = path.with_suffix('.json')
        if path.exists() and manifest.exists():
            if sha(path) != read(manifest)['sha256']:
                raise ValueError(f'Archive checksum mismatch: {path}')
            continue
        dates = ('2017-01-20', '2017-11-02') if city in ('Boston', 'Dallas') else ('2012-09-20', '2016-11-17')
        a, b = map(pd.Timestamp, dates)
        response = session.get(URL, params=dict(station=station, model='GFS', year1=a.year, month1=a.month,
            day1=a.day, hour1=12, year2=b.year, month2=b.month, day2=b.day, hour2=12), timeout=(12, 90))
        response.raise_for_status()
        f = pd.read_csv(io.BytesIO(response.content), parse_dates=['runtime','ftime'], low_memory=False)
        assert set(f.station) == {station} and set(f.model) == {'GFS'}
        target = f.runtime.dt.normalize() + pd.Timedelta(days=1)
        lead = (f.ftime - target).dt.total_seconds() / 3600
        take = (f.runtime.dt.hour == 12) & lead.isin([6,12,18,24])
        data = f.assign(day=target, hour=lead).loc[take,['runtime','day','hour','p06','q06']].drop_duplicates()
        sources = [dict(url=response.url, raw_sha256=hashlib.sha256(response.content).hexdigest())]
        assert not data.duplicated(['day','hour']).any() and (data.runtime < data.day).all()
        temp = path.with_suffix('.part')
        data.to_csv(temp, index=False)
        temp.replace(path)
        write(manifest, dict(sources=sources, sha256=sha(path)))
        print(city, len(data), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    archive(parser.parse_args().out)
