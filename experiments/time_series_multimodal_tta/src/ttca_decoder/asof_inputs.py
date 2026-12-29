"""As-of contracts for the seven tasks. No evaluation labels."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import ground_data as gd
from paper_evidence import load, align, sources
from bias_pre import SRC, T, F, FIN
from paper_tools_cache import RUNS
from asof_health import repair
from asof_calendar import calendar_features
from bias_calendar import tokyo_sessions
from mass_features import design, transform
from interval_law import inputs
from transport_preflight import verified


def finance_rows(d, s):
    """Append the existing three out-of-period sets, retaining the original training period."""
    items = [dict(ids=d.ids, dates=d.dates, x=d.x, events=s.events, pivot=s.p,
                  cutoff=s.cut, issued=s.issued, period=np.repeat('author', len(d.x)))]
    for folder in [T/'later', F/'inputs']:
        path = folder/(d.ds+'.npz')
        assert gd.sha(path) == gd.read(path.with_suffix('.json'))['sha256']
        with np.load(path) as f:
            a = dict(f)
            a.setdefault('period', np.repeat('later', len(f['ids'])))
            items.append(a)
    ix = np.argsort(np.concatenate([r['dates'] for r in items]))
    np.testing.assert_array_equal(ix[:len(d.x)], np.arange(len(d.x)))
    z = {k:np.concatenate([i[k] for i in items])[ix] for k in items[0]}
    d.x, d.ids, d.dates = z['x'], z['ids'], z['dates']
    d.q = np.arange(len(d.tr), len(ix))
    s = SimpleNamespace(events=z['events'], p=z['pivot'], issued=z['issued'],
                        cut=z['cutoff'], ok=z['issued']!='')
    assert (s.ok & (s.issued <= s.cut[:,None])).all() and (s.cut < d.dates).all()
    np.testing.assert_array_equal(s.cut[1:].astype('datetime64[D]'), d.dates[:-1].astype('datetime64[D]'))
    return d, s, dict(author=d.test, **{p:np.flatnonzero(z['period']==p) for p in ('gap','later','future')})


def intraday(d, s, tags):
    quotes = sources(SRC/'agent', d.ds)
    codes = [spec['code'] for spec, _ in quotes]
    ret = np.empty((len(d.x), len(codes)))
    cutoff = s.cut.astype('datetime64[D]').astype(str)
    def read(f, sel, j):
        r = f.set_index('date').loc[cutoff[sel]]
        assert (r.issued.to_numpy(str) <= s.cut[sel]).all()
        ret[sel,j] = 100*np.log(r.close.astype(float)/r.open.astype(float))
    for j, (_, f) in enumerate(quotes):
        read(f, np.arange(d.test[-1]+1), j)
    for root, folder, periods in [(T,'later',['later']), (F,'inputs',['gap','future'])]:
        receipt = gd.read(root/folder/(d.ds+'.json'))
        sel = np.concatenate([tags[t] for t in periods])
        for j, r in enumerate(receipt['sources']):
            path = root/'raw/market'/r['file']
            assert gd.sha(path)==r['sha256']
            data = gd.read(path)['chart']['result'][0]
            assert data['meta']['symbol']==codes[j] and data['meta']['exchangeTimezoneName']=='America/New_York'
            days = pd.to_datetime(data['timestamp'], unit='s', utc=True).tz_convert('America/New_York').strftime('%Y-%m-%d')
            frame = pd.DataFrame(data['indicators']['quote'][0])
            read(frame.assign(date=days, issued=days+'T16:00'),sel,j)
    assert np.isfinite(ret).all()
    return ret


def vol_curve(cut):
    """Only use closing data strictly BEFORE the last US trading day."""
    folder = RUNS/'timecap_all_sources_k8_alpha05_ridge1_seed2026/sources'
    frames = []
    for key in ['VIX9D','VIX3M']:
        p = folder/(key+'.csv')
        assert gd.sha(p)==gd.read(p.with_suffix('.csv.source.json'))['digest']
        frames.append(pd.read_csv(p,parse_dates=['DATE']).set_index('DATE').CLOSE.rename(key))
    z = pd.concat(frames,axis=1).dropna().sort_index()
    t = cut.astype('datetime64[D]')
    idx = z.index.searchsorted(pd.to_datetime(t))-1
    age = (t-z.index.values[idx].astype('datetime64[D]')).astype(int)
    assert (idx>0).all() and age.min()>=1 and age.max()<=7
    a,b = np.log(z.values[idx]).T
    return np.c_[a, a-b, a-np.log(z.values[idx-1,0])]


def weather(d,s):
    runs = {}
    for spec, f in sources(SRC/'agent', d.ds):
        r = f.set_index('date').reindex(d.dates)
        def cols(key):
            return r[[key+str(i) for i in range(1,5)]].astype(float).to_numpy()
        if spec['tool']=='mos':
            runs[spec['cycle']] = np.stack([cols('p')/100,cols('q')],axis=2)
        else:
            rain, cov = cols('rain_q'),cols('covered_q')
    ready = (cov>0) & np.isfinite(rain)
    late, early = runs[18], runs[12]
    use = np.where(np.isfinite(late),late,early)
    paired = np.isfinite(late[:,:,0]) & np.isfinite(early[:,:,0])
    p = np.nan_to_num(use[:,:,0])
    q = np.nan_to_num(use[:,:,1])
    update = np.where(paired,p-early[:,:,0],0.)
    covered = np.where(ready,cov,0.)
    delta = np.where(ready,rain-p,0.)
    # No report is different from an observed dry forecast.
    slots = np.stack([np.log((p+.01)/(1.01-p)),p,q,update,delta,covered,
                      np.isfinite(use[:,:,0]),paired],2)
    anchor = np.c_[s.events[:,[0,1,3,4]],d.compact,s.events]
    assert (s.issued[s.ok] < np.broadcast_to(s.cut[:,None],s.ok.shape)[s.ok]).all()
    return dict(base=d.compact, slots=slots, anchor=anchor, events=s.events, valid=s.ok)


def encode(d,s,tags):
    if d.group=='weather':
        return 'occurrence', weather(d,s)
    loc,vol,n = inputs(d,s)
    if d.group=='healthcare':
        assert (s.issued[:,0]<d.dates).all()
        age = (d.dates.astype('datetime64[D]')-s.issued[:,0].astype('datetime64[D]')).astype(int)
        # Proxy is retroactive and does not cover the target week.
        return 'level', dict(base=loc, scale=vol, sessions=n, events=np.c_[s.events,age])
    late = intraday(d,s,tags)
    pr = d.x[:,-1,0]
    us = 100*np.log(pr/d.x[:,-2,0])
    if d.ds==FIN[1]:
        # Day t US ETF movements include the already realized local close.
        # The day and residual parts sum back to the daily FX-adjusted gap.
        local = 100*np.log(d.x[:,-1,2]/d.x[:,-2,2])
        daily = 100*np.log1p(s.events[:,1:4]/100)
        def hedged(r):
            return (r[:,0]-r[:,2]+r[:,1])/2
        gap = hedged(daily)-local
        slots = np.c_[gap-hedged(late),hedged(late),-daily[:,2]+late[:,2],-late[:,2]]
        np.testing.assert_allclose(slots[:,0]+slots[:,1],gap,atol=1e-10)
        np.testing.assert_array_equal(n,tokyo_sessions(s.cut,d.dates))
        return 'delayed', dict(base=local[:,None],scale=vol,sessions=n,
                               events=np.c_[us,gap,-daily[:,2]],slots=slots)
    # Synchronous closes cannot report tomorrow's direction. Separate risk-only evidence.
    parts = design(d,s)
    state = transform(parts,d.dates,d.tr)
    history = transform(parts,d.dates,d.tr,'history')
    cal = calendar_features(d.dates,s.cut)
    return 'synchronous',dict(base=history, events=state, curve=vol_curve(s.cut), calendar=cal,
                              slots=np.c_[np.abs(late.mean(1)),late.std(1)])


def load_rows(ds, raw=False):
    verified(SRC,ds)
    d = load(SRC,ds)
    if ds==gd.MORT and not raw:
        d = repair(d)
    s = align(d,SRC/'agent')
    tags = dict(author=d.test)
    if ds in FIN:
        d,s,tags = finance_rows(d,s)
    np.testing.assert_array_equal(np.concatenate(list(tags.values())),d.q[len(d.val):])
    if not raw:
        assert (d.dates[1:]>d.dates[:-1]).all()
    assert len(set(d.ids))==len(d.dates)==len(set(d.dates))
    kind, x = encode(d,s,tags)
    assert all(len(f)==len(d.x) and np.isfinite(f).all() for f in x.values())
    return d,tags,kind,x


CLEAN = RUNS/'timecap_asof_clean_bert_d64_lr-1e4_bs-16_ep100_s2022-26'


def language(d,raw=False):
    """Identical five-shot evidence for the paired arms. No outcomes from any query."""
    from paper_api import PARAM, URL
    clean = d.ds==gd.MORT and not raw
    src = CLEAN if clean else SRC
    root = src/'bert_run'
    key = d.ds+'.npz'
    f = root/'votes'/key
    if clean:
        plan = gd.read(src/'requests.json')
        assert plan['params']==PARAM and plan['endpoint']==URL
        assert gd.sha(f)==gd.read(root/'lock.json')['files']['votes/'+key]
    else:
        rec = gd.read(f.with_suffix('.json'))
        assert gd.sha(f)==rec['sha256'] and rec['params']==PARAM and rec['endpoint']==URL
    with np.load(f) as v:
        parts = [(v['ids'],v['p4'])]
    if d.ds in FIN:
        for folder in [T/'later_reader',F/'reader']:
            p = folder/key
            assert gd.sha(p)==gd.read(p.with_suffix('.json'))['sha256']
            with np.load(p) as z:
                parts.append((z['ids'],z['llm']))
    names = np.concatenate([n for n,r in parts])
    assert len(set(names))==len(names)==len(d.q)
    lookup = {uid:i for i,uid in enumerate(names)}
    ix = [lookup[uid] for uid in d.ids[d.q]]
    return np.concatenate([r for n,r in parts],1)[:,ix]
