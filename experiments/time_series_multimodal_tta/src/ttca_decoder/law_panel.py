"""Read-only clocks for multi-step maximum-change ablations.

panels() materializes only past histories. After locking every prediction,
outcomes() returns the future raw measurements in the identical ID order.
Both include 64 history-only warm-up queries. Missing outcomes are never
used to admit or reject a forecast; the scorer handles them after prediction.
"""
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

import ground_data as gd
import unify_replication as prior
from weather_holdout import CITIES, ORIGINAL, ORIGIN, ZIP, ZIP_SHA

WARM = 64
WIDTH = 17
HORIZON = 4
EXCLUDED = frozenset((*CITIES, *ORIGINAL.values()))
EARLIER = gd.AREA / 'runs_timecap_ttca/timecap_unify_m3_d48_lr-2e3_bs512_i1800_s2022-26_replication/panels.json'
PREVIOUS_HASH = 'ff279cc665ebee26bacb8eccdb624c592555219aee918a4996922512ac342604'


def _stamp(t):
    return pd.Timestamp(t).isoformat(timespec='minutes')


def _city(final,group):
    """Split by nominal issue time before dropping incomplete histories."""
    assert gd.sha(ZIP) == ZIP_SHA
    times = pd.date_range(ORIGIN, '2017-11-30T00:00', freq='h')
    positions = np.flatnonzero(times.hour % 6 == 0)
    positions = positions[(positions >= WIDTH) & (positions + HORIZON <= len(times))]
    n = len(positions)
    a, b = 3*n//5, 4*n//5
    assert positions[a-1]+HORIZON <= positions[a] and positions[b-1]+HORIZON <= positions[b]
    # Prior observations can enter later histories. The final query's four
    # future measurements are unnecessary during prediction.
    nrows = len(times) if final else int(positions[-1])
    with ZipFile(ZIP) as z, z.open('temperature.csv') as f:
        data = pd.read_csv(f, nrows=nrows, parse_dates=['datetime']).set_index('datetime')
    pd.testing.assert_index_equal(data.index, times[:nrows], check_names=False)
    assert len(data.columns)==36 and EXCLUDED.issubset(data.columns)
    data = data.drop(columns=list(EXCLUDED)).reindex(times)
    assert len(data.columns)==28
    info = dict(split='last fifth of chronological 00/06/12/18 UTC origins',
                source='temperature.csv', source_sha256=ZIP_SHA, excluded=sorted(EXCLUDED),
                nominal_counts=[a,b-a,n-b], first_allowed=_stamp(times[positions[b]]),
                last_target=_stamp(times[positions[-1]+HORIZON-1]))
    if group in ('two','three'):
        # Train queries were of length one and four only. Disjoint calendar
        # halves of the reserved select segment exercise intermediate lengths.
        select=a+(b-a)//2
        middle=select+(b-select)//2
        first,stop,k=(select,middle,2) if group=='two' else (middle,b,3)
        info.update(split='first half of select' if k==2 else 'second half of select',
                    first_allowed=_stamp(times[positions[first]]),last_target=_stamp(times[positions[stop-1]+k-1]))
        return data,positions[:stop],int(positions[first]),info
    return data, positions, int(positions[b]), info


def _select(group):
    """Reconstruct only the date boundaries of the previous validation split.

    The old one-step panel required 21 finite consecutive readings for each
    historical record. Use that condition only to locate its split boundaries.
    Within the shared [start,stop) interval, the new candidates are generated
    by the clock, not by the old eligible row IDs or by future completeness.
    """
    assert gd.sha(EARLIER)==PREVIOUS_HASH
    old = gd.read(EARLIER)
    data = prior.sources()[group]
    edges = {}
    for key in data:
        v = data[key].to_numpy(dtype=float)
        finite = np.lib.stride_tricks.sliding_window_view(np.isfinite(v),21).all(1)
        previous = np.flatnonzero(finite)+20
        n = len(previous)
        a, b = 3*n//5, 4*n//5
        rec = old[key]
        assert [a,b-a,n-b] == [rec[x] for x in ('tr','val','test')]
        select = previous[a+(b-a)//2:b]
        assert len(select) and _stamp(data.index[previous[b]])==rec['first']
        # End at the last validation timestamp, even if missing records
        # create a further gap before the first old test timestamp.
        edges[key] = (int(select[0]),int(select[-1]+1),int(previous[b]))
    start = max(s for s,e,t in edges.values())
    stop = min(e for s,e,t in edges.values())
    assert start < stop <= min(t for s,e,t in edges.values())
    if group=='air':
        assert data.index.equals(pd.date_range(data.index[0],data.index[-1],freq='h'))
        origins = np.flatnonzero(data.index.hour % 6 == 0)
    else:
        assert data.index.is_unique and data.index.is_monotonic_increasing
        origins = np.arange(len(data))
    positions = origins[(origins>=WIDTH) & (origins+HORIZON<=stop)]
    assert np.all(positions[-1]+HORIZON-1 < np.array([t for s,e,t in edges.values()]))
    info = dict(split='common intersection of the previous latter validation halves',
                previous_sha256=PREVIOUS_HASH, source_sha256=prior.AIR if group=='air' else prior.FX,
                first_allowed=_stamp(data.index[start]), last_target=_stamp(data.index[stop-1]),
                per_field_edges={k:dict(first_select=_stamp(data.index[s]),
                                        last_select=_stamp(data.index[e-1]),
                                        first_test=_stamp(data.index[t]))
                                 for k,(s,e,t) in edges.items()})
    return data, positions, start, info


def _history(v, positions, start):
    """Only the 17 strictly earlier observations determine eligibility."""
    history = positions[:,None] - np.arange(WIDTH,0,-1)
    assert history.min()>=0 and history.max()<len(v)
    allowed = positions[np.isfinite(v[history]).all(1)]
    b = int(np.searchsorted(allowed,start))
    if b<WARM or b==len(allowed):
        raise ValueError('Insufficient history or no eligible evaluation candidates')
    ix = allowed[b-WARM:]
    assert ix[WARM-1]<start<=ix[WARM] and (np.diff(ix)>0).all()
    return ix


def _read(group,final):
    if group not in ('city','two','three','air','fx'):
        raise ValueError(group)
    frame,positions,start,meta = _city(final,group) if group in ('city','two','three') else _select(group)
    length = {'two':2,'three':3}.get(group,HORIZON)
    stamps = frame.index.strftime('%Y-%m-%dT%H:%M').to_numpy(str)
    result = {}
    for key in frame:
        v = frame[key].to_numpy(dtype=float)
        ix = _history(v,positions,start)
        dates = stamps[ix]
        ids = np.char.add(f'{group}:{key}:',dates)
        if final:
            # No imputation and no filtering on whether the outcome exists.
            result[key] = (ids,v[ix[:,None]+np.arange(length)])
            continue
        x = v[ix[:,None]-np.arange(WIDTH,0,-1)]
        clock = ix if group=='fx' else ix//6
        assert x.shape==(len(ix),WIDTH) and np.isfinite(x).all()
        assert len(set(ids))==len(ix) and (np.diff(clock)>0).all()
        assert (dates[1:]>dates[:-1]).all() and dates[0]>'2012-06-01'
        nominal = int((positions>=start).sum())
        info = dict(**meta, group=group, field=key, history=WIDTH, horizon=length, warm=WARM,
                    clock_unit='common trading row' if group=='fx' else '6 hours',
                    candidates=len(ix)-WARM, excluded_history=nominal-(len(ix)-WARM),
                    warm_start=str(dates[0]), first=str(dates[WARM]), last=str(dates[-1]))
        result[key] = SimpleNamespace(ids=ids,dates=dates,clock=clock,x=x,warm=WARM,info=info)
    return result


def panels(group):
    """Unlabelled forecasts, indexed by the first of four future times."""
    return _read(group,False)


def outcomes(group):
    """Final scoring only. Includes warm-up IDs, followed by all evaluation IDs."""
    return _read(group,True)
