"""Task-directed evidence queries for the released TimeCAP prediction head."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import requests

from ablation_stats import DATASETS, sha
from all_sources_data import RAW, sunday
from issued_analog import DEFAULT, outlook
from issued_analog_data import STATIONS, URL as MOS_URL
from timecap_context_v1 import checked_batch, predict

ILI_URL = 'https://delphi.cmu.edu/epidata/v5/archive/'
VIX_URL = 'https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv'


class Sources:
    """Pin parsed source responses to immutable snapshots for offline replay."""

    def __init__(self, directory, offline=False, session=None):
        self.directory = Path(directory)
        self.offline = offline
        self.session = session or requests.Session()
        self.trace = []

    def csv(self, url, params, scope, columns):
        request = requests.Request('GET', url, params=params).prepare().url
        key = hashlib.sha256((request + '|' + scope).encode()).hexdigest()
        path = self.directory / (key + '.json')
        if not path.exists():
            if self.offline:
                raise FileNotFoundError('No saved response for ' + request)
            response = self.session.get(url, params=params, timeout=(5, 25))
            response.raise_for_status()
            body = response.content
            frame = pd.read_csv(io.BytesIO(body), low_memory=False)
            if not set(columns) <= set(frame):
                raise ValueError('Unexpected columns from ' + url)
            snapshot = dict(url=request, scope=scope, fetched=datetime.now(timezone.utc).isoformat(),
                            sha256=hashlib.sha256(body).hexdigest(), body=body.decode('utf-8'))
            # An empty current-day response may be filled on a later attempt.
            if frame.empty:
                self.trace.append(dict(url=request, mode='live-empty', sha256=snapshot['sha256']))
                return frame
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode='w', dir=self.directory, delete=False) as f:
                json.dump(snapshot, f)
            try:
                os.link(f.name, path)
                mode = 'live'
            except FileExistsError:
                mode = 'snapshot'
            finally:
                os.unlink(f.name)
        else:
            mode = 'snapshot'
        saved = json.loads(path.read_text())
        body = saved['body'].encode()
        if saved['url'] != request or saved['scope'] != scope or hashlib.sha256(body).hexdigest() != saved['sha256']:
            raise ValueError('Snapshot integrity check failed: ' + key)
        self.trace.append(dict(url=request, mode=mode, snapshot=key, sha256=saved['sha256'], fetched=saved['fetched']))
        return pd.read_csv(io.BytesIO(body), usecols=columns, low_memory=False)


def missing(days, width):
    return np.full((len(days), width), np.nan), np.full(len(days), np.datetime64('NaT'), dtype='datetime64[ns]')


def weather(task, days, source):
    # Targets begin at 00 UTC. Keep only the preceding 12 UTC cycle.
    a, b = days.min() - pd.Timedelta(hours=12), days.max() - pd.Timedelta(hours=11)
    params = dict(station=STATIONS[task], model='GFS', year1=a.year, month1=a.month, day1=a.day, hour1=a.hour,
                  year2=b.year, month2=b.month, day2=b.day, hour2=b.hour)
    f = source.csv(MOS_URL, params, '', ['station','model','runtime','ftime','p06','q06'])
    f = f[(f.station == STATIONS[task]) & (f.model == 'GFS')].copy()
    f['runtime'] = pd.to_datetime(f.runtime, utc=True).dt.tz_localize(None)
    f['ftime'] = pd.to_datetime(f.ftime, utc=True).dt.tz_localize(None)
    f = f.drop_duplicates().set_index(['runtime','ftime']).sort_index()
    if not f.index.is_unique:
        raise ValueError('Conflicting MOS records for the same cycle and period')
    out, issued = missing(days, 12)
    for i, day in enumerate(days):
        runtime = day - pd.Timedelta(hours=12)
        keys = [(runtime, day+pd.Timedelta(hours=h)) for h in (6,12,18,24)]
        v = f.reindex(keys)[['p06','q06']].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        if np.isfinite(v).all() and (v>=0).all() and (v <= [100,6]).all():
            v /= [100,6]
            out[i] = np.r_[v.ravel(), v.max(0), v.mean(0)]
            issued[i] = runtime.to_datetime64()
    return out, issued


def finance(task, days, source):
    records = []
    for symbol in ('VIX9D','VIX3M'):
        f = source.csv(VIX_URL.format(symbol), {}, str(days.max().date()), ['DATE','CLOSE'])
        close = pd.to_numeric(f.CLOSE, errors='coerce')
        close.index = pd.to_datetime(f.DATE)
        if not close.index.is_unique:
            raise ValueError('Duplicate Cboe close')
        records.append(close)
    return market_features(days, records)


def market_features(days, records):
    f = pd.concat(records,axis=1).dropna().sort_index()
    f = np.log(f[f.min(axis=1)>0])
    out, issued = missing(days,4)
    for i,day in enumerate(days):
        j = f.index.searchsorted(day,side='left') - 1
        if j >= 1 and day-f.index[j] <= pd.Timedelta(days=7):
            short,long = f.iloc[j]
            out[i] = [short,long,short-long,short-f.iloc[j-1,0]]
            issued[i] = f.index[j].to_datetime64()
    return out, issued


def healthcare(task, days, source):
    first = (days.min()-pd.Timedelta(weeks=9)).date()
    last = (days.max()-pd.Timedelta(days=1)).date()
    params = dict(source='fluview_ilinet',signal='wili',geo_type='nation',geo_value='us',
                  reference_times=f'{first}:{last}',report_time_query=f'{first}:{last}',format='csv')
    f = source.csv(ILI_URL,params,'',['signal','geo_type','geo_value','age_group',
                                       'fill_method','reference_time','report_time','value'])
    f = f[(f.signal=='wili') & (f.geo_type=='nation') & (f.geo_value=='us') &
          (f.age_group=='all') & (f.fill_method=='source')].copy()
    f['end'] = pd.to_datetime(f.reference_time,utc=True).dt.tz_localize(None)
    f['released'] = pd.to_datetime(f.report_time,utc=True).dt.tz_localize(None)
    f['value'] = pd.to_numeric(f.value,errors='coerce')
    # The CDC issue week is the latest surveillance week in the bulletin.
    # Its publication date may be later, particularly over holidays.
    f = f[f.end < f.released]
    issue_end = f.groupby('released').end.transform('max')
    f = f[(issue_end-f.end==pd.Timedelta(weeks=1)) & f.value.between(0,100)].sort_values(['end','released'])
    return ili_features(days, f)


def ili_features(days, f):
    out, issued = missing(days,3)
    for i,day in enumerate(days):
        past = f[f.released<day].drop_duplicates('end').tail(4)
        if len(past)!=4 or day-past.released.iloc[-1]>pd.Timedelta(days=21):
            continue
        if not past.end.diff().dropna().eq(pd.Timedelta(weeks=1)).all():
            continue
        v = past.value.to_numpy()
        out[i] = [v[-1], v[-1]-v[-2], v[-1]-v[0]]
        issued[i] = past.released.max().to_datetime64()
    return out, issued


TOOLS = {'weather': (weather,12), 'finance': (finance,4), 'healthcare': (healthcare,3)}


def archived(task, days, source):
    """Second tool: recover missing rows from verified published experiment sources."""
    def load(path, digest_key):
        meta_path = path.with_suffix('.json') if digest_key=='sha256' else path.with_name(path.name+'.source.json')
        meta = json.loads(meta_path.read_text())
        if sha(path) != meta[digest_key]:
            raise ValueError('Archive digest mismatch: ' + path.name)
        source.trace.append(dict(mode='project_archive', file=str(path), sha256=meta[digest_key],
                                 manifest=str(meta_path)))
        return path
    if task.startswith('weather'):
        path = load(DEFAULT/'issues'/(task+'.csv'), 'sha256')
        vals = outlook(path, days)
        ok = np.isfinite(vals).all(1)
        stamps = np.where(ok,(days-pd.Timedelta(hours=12)).to_numpy(),np.datetime64('NaT'))
        return vals, stamps
    if task.startswith('finance'):
        records = []
        for symbol in ('VIX9D','VIX3M'):
            path = load(RAW/(symbol+'.csv'),'digest')
            records.append(pd.read_csv(path,parse_dates=['DATE']).set_index('DATE').CLOSE)
        return market_features(days,records)
    path = load(RAW/'ili.json','digest')
    f = pd.DataFrame(json.loads(path.read_text())['epidata'])
    f = f[(f.region=='nat') & (f.lag==1)].copy()
    f['released'] = pd.to_datetime(f.release_date)
    f['end'] = [sunday(int(w)//100,int(w)%100)+pd.Timedelta(days=6) for w in f.epiweek]
    f['value'] = pd.to_numeric(f.wili,errors='coerce')
    f = f[f.value.between(0,100) & (f.end < f.released)].sort_values(['end','released'])
    return ili_features(days,f)


def query_context(task, origins, sources, archive_lookup=None):
    """Run the dated query plan independently of the encoder and case bank."""
    if archive_lookup is None:
        archive_lookup = archived
    origins = pd.DatetimeIndex(origins)
    days = origins.normalize()
    if origins.hasnans or task not in DATASETS:
        raise ValueError('Invalid task or prediction time')
    if task.startswith('weather') and not origins.equals(days):
        raise ValueError('Weather targets must start at 00 UTC')
    tool, width = TOOLS[task.split('_')[0]]
    values, stamps = missing(days,width)
    audit = []
    groups = np.zeros(len(days),int) if tool == finance else days.to_period('M').to_numpy()
    for key in np.unique(groups):
        unresolved = np.flatnonzero(groups==key)
        for lookup in (tool, archive_lookup):
            if not len(unresolved):
                break
            start = len(sources.trace)
            error = ''
            try:
                values[unresolved],stamps[unresolved] = lookup(task,days[unresolved],sources)
            except (FileNotFoundError, requests.RequestException, ValueError, KeyError) as exc:
                error = str(exc)
            ok = np.isfinite(values[unresolved]).all(1) & (stamps[unresolved] < origins.to_numpy()[unresolved])
            audit.append(dict(tool=lookup.__name__,rows=unresolved.tolist(),error=error,
                              sources=sources.trace[start:],accepted_rows=unresolved[ok].tolist()))
            unresolved = unresolved[~ok]
        values[unresolved] = np.nan
        stamps[unresolved] = np.datetime64('NaT')
        if len(unresolved):
            audit.append(dict(tool='baseline', rows=unresolved.tolist(),
                              reason='No complete evidence dated before the forecast origin was available.'))
    return values, stamps, audit


def predict_with_agent(task, bank, query, reader, sources):
    """Query dated public sources and return ordinary predictions with evidence provenance."""
    origins = checked_batch(query,task)
    values, stamps, audit = query_context(task, origins, sources)
    if np.asarray(bank['context']).shape[1] != values.shape[1]:
        raise ValueError('Bank features do not match the selected evidence tool')
    # An experiment pack may contain prefilled evidence. Ignore it explicitly.
    enriched = {k:query[k] for k in ('task','ids','origin','windows','window_end','encoder')}
    enriched.update(context=values, issued=stamps)
    result = predict(task,bank,enriched,reader)
    return dict(**result, context=values, issued=stamps, evidence_audit=json.dumps(audit,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',required=True,choices=DATASETS)
    for arg in ('bank','queries','snapshots','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--offline',action='store_true',help='Use saved evidence responses only')
    a=p.parse_args()
    with np.load(a.bank,allow_pickle=False) as bank, np.load(a.queries,allow_pickle=False) as query:
        result=predict_with_agent(a.task,bank,query,lambda i:query['reader_votes'][i],Sources(a.snapshots,a.offline))
    with a.out.open('xb') as stream:
        np.savez_compressed(stream,**result)
