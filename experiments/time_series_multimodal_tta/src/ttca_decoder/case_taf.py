"""Reproduce timestamped public TAF snapshots and query only pre-midnight editions."""
import argparse
import csv
import gzip
import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic, sleep
import numpy as np
import requests

RUNS = Path(__file__).resolve().parents[2] / "runs_timecap_ttca"
SOURCE = RUNS / "timecap_eventcap_d32_lr-1e3_bs-64_ep10_k5_s2022-26_gateway_v4flash"
OUT = RUNS / "timecap_cases_d16_k32_lr-2e3_s2022-26" / "taf"
STATIONS = {"weather_hs": "KHOU", "weather_ny": "KLGA", "weather_sf": "KSFO"}
URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/taf.py"
RANGES = ("2012-10-01", "2014-01-01", "2015-01-01", "2016-05-11")
DAY = timedelta(days=1)
MARGIN = timedelta(minutes=10)


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def fetch(out, station, begin, end, offline=False):
    dest = out / "raw" / f"{station}_{begin}_{end}.csv.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    info = dest.with_suffix(".json")
    params = dict(station=station, sts=begin+"T00:00Z", ets=end+"T00:00Z", tz="UTC", fmt="csv")
    if not info.exists():
        if offline:
            raise FileNotFoundError(info)
        start = monotonic()
        with requests.Session() as session:
            session.trust_env = False
            for attempt in range(3):
                try:
                    r = session.get(URL, params=params, timeout=(8, 50))
                    r.raise_for_status()
                    if r.content.startswith(b"station,valid,") and r.content.count(b"\n") > 100:
                        break
                    raise ValueError("unexpected TAF response")
                except (requests.RequestException, ValueError):
                    if attempt == 2:
                        raise
                    sleep(2**attempt)
        with dest.open("xb") as f:
            f.write(gzip.compress(r.content, mtime=0))
        save(info, dict(url=r.url, params=params, sha256=sha(dest),
                        fetched=datetime.now(timezone.utc).isoformat(), seconds=monotonic()-start))
        print(dest.name, len(r.content), flush=True)
    assert read(info)["params"] == params and read(info)["sha256"] == sha(dest)
    return dest


def archive(out, station, offline):
    return [fetch(out, station, a, b, offline) for a, b in zip(RANGES, RANGES[1:])]


def products(paths, station):
    sections = defaultdict(set)
    issue, amd = {}, {}
    audit = Counter()
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                assert row["station"] == station
                key = row["product_id"]
                try:
                    t = max(datetime.strptime(key[:12], "%Y%m%d%H%M"),
                            datetime.fromisoformat(row["valid"]))
                except ValueError:
                    audit["invalid_header"] += 1
                    continue
                issue[key] = max(issue.get(key,t), t)
                amd[key] = amd.get(key,False) or row["is_amendment"] == "True"
                typ = row["ftype"]
                audit[typ] += 1
                if typ == "Observation":
                    continue
                if typ not in ("Forecast", "Temporary", "Probability 30", "Probability 40"):
                    audit["unparsed"] += 1
                    continue
                try:
                    start = datetime.fromisoformat(row["fx_valid"])
                    end = datetime.fromisoformat(row["fx_valid_end"]) if row["fx_valid_end"] else start
                except ValueError:
                    audit["invalid_time"] += 1
                    continue
                sections[key].add((start, end, typ, row["raw"]))
    index = sorted((t, k) for k, t in issue.items())
    audit["products"] = len(index)
    return index, sections, amd, dict(audit)


FIELDS = ("rain", "moderate_or_heavy", "showers", "thunder", "vicinity", "rain_tempo",
          "rain_probability", "low_ceiling", "covered")


def flags(typ, raw):
    words = raw.split()
    wet = [w for w in words if re.fullmatch(r"[+-]?(?:SH|TS|FZ)?(?:DZ|RA|SN|PL|GR|GS){1,3}",w)
           and "RA" in w]
    prob = int(typ[-2:])/100 if typ.startswith("Probability") else 0.
    return np.array([bool(wet), any(not w.startswith("-") for w in wet),
                     any("SH" in w for w in wet), any("TS" in w and not w.startswith("VC") for w in words),
                     any(w.startswith(("VCSH","VCTS","VCRA")) for w in words),
                     bool(wet) and typ=="Temporary", prob if wet else 0.,
                     bool(re.search(r"(?:BKN|OVC)0[01]\d", raw)), True],float)


def quarter(sections, t):
    # No bulletin expiration in this CSV. Carry each FM segment until the next
    # unambiguous FM start. The last one marks only its onset quarter.
    counts = Counter(a for a,b,kind,_ in sections if kind == "Forecast")
    starts = sorted(counts)
    h = np.zeros((4,len(FIELDS)))
    for a,b,kind,raw in sorted(sections):
        if kind == "Forecast":
            if counts[a] > 1:
                continue
            pos = bisect_right(starts,a)
            if b == a and pos < len(starts):
                b = starts[pos]
        if b < a or (b <= t and a < t) or a >= t+DAY:
            continue
        for q in range(4):
            left = t+timedelta(hours=q*6)
            right = left+timedelta(hours=6)
            if left <= a < right or (a < right and b > left and b > a):
                h[q] = np.maximum(h[q],flags(kind,raw))
    return h


NAMES = [f"max_{k}" for k in FIELDS]+[f"frac_{k}" for k in FIELDS]
NAMES += [f"{name}_q{i+1}" for name in ("rain","moderate_or_heavy","covered") for i in range(4)]
NAMES += [f"revision_{k}" for k in FIELDS[:4]]+["paired_coverage","amended","missing"]


def iso(t):
    return t.isoformat(timespec="minutes") if t else ""


def features(index, sections, amd, t):
    times, keys = index
    def lookup(at):
        j = bisect_right(times,at)-1
        if j<0 or times[j] <= t-DAY:
            return "", None, np.zeros((4,len(FIELDS)))
        key = keys[j]
        return key, times[j], quarter(sections[key],t)
    key, ts, fresh = lookup(t-MARGIN)
    oldkey, oldtime, old = lookup(t-timedelta(hours=6)-MARGIN)
    if oldtime == ts:
        oldkey, oldtime, old = "", None, np.zeros_like(old)
    both = (fresh[:,-1]*old[:,-1]).astype(bool)
    delta = (fresh[both,:4]-old[both,:4]).mean(0) if both.any() else np.zeros(4)
    ok = bool(fresh[:,-1].any())
    assert ts is None or ts+MARGIN <= t
    assert oldtime is None or oldtime < ts
    x = np.r_[fresh.max(0),fresh.mean(0),fresh[:,0],fresh[:,1],fresh[:,-1],delta,
              both.mean(),ok and amd[key],not ok]
    assert len(x)==len(NAMES)
    return x, ok, dict(product=key, issued=iso(ts), previous=oldkey, previous_issued=iso(oldtime),
                       quarters=int(fresh[:,-1].sum()), paired=int(both.sum()))


def derive(out, source, ds, paths):
    start = monotonic()
    station = STATIONS[ds]
    src = source/"texts"/(ds+".json")
    data = read(src)["rows"][:1317]
    assert len(data)==1317 and data[-1]["date"]==RANGES[-1]
    index, sections, amd, audit = products(paths,station)
    idx = tuple(zip(*index))
    ledger, x, valid = [], [], []
    for r in data:
        t = datetime.fromisoformat(r["date"])
        assert r["ds"]==ds and datetime.fromisoformat(r["origin"])==t
        row, ok, trace = features(idx, sections, amd, t)
        x.append(row)
        valid.append(ok)
        ledger.append(dict(id=r["id"],origin=iso(t),valid=ok,**trace))
    x = np.array(x,dtype=np.float32)
    valid = np.array(valid,bool)
    ids = np.array([r["id"] for r in ledger])
    issued = np.array([r["issued"] if r["valid"] else "" for r in ledger])
    assert np.isfinite(x).all() and np.array_equal(valid,x[:,-1]==0)
    assert len(set(ids))==len(ids)
    dest = out/(ds+".npz")
    ledger_path = dest.with_suffix(".ledger.json")
    save(ledger_path,ledger)
    with dest.open("xb") as f:
        np.savez_compressed(f,ids=ids,x=x,valid=valid,issued=issued)
    save(dest.with_suffix(".json"),dict(station=station, ds=ds, code=sha(Path(__file__)),
        source=sha(src), archives={p.name:read(p.with_suffix(".json")) for p in paths},
        columns=NAMES, valid=int(valid.sum()), n=len(ids), missing=ids[~valid].tolist(),
        coverage=dict(Counter(r["quarters"] for r in ledger)),
        paired=sum(r["paired"]>0 for r in ledger), audit=audit, seconds=monotonic()-start,
        arrays=sha(dest), ledger=sha(ledger_path), clock="UTC",
        policy="Latest max(valid, product timestamp) in last day with 10 minutes dissemination. "
               "Compare to latest eligible six hours earlier on shared forecast quarters. "
               "Drop Observation, terminal FM onset only. Coverage means at least one forecast segment per quarter. "
               "Missing is distinct from dry. Archived products may be backfilled."))
    print(ds, x.shape, valid.sum(), dict(Counter(r["quarters"] for r in ledger)), flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--datasets",nargs="+",choices=STATIONS,default=list(STATIONS))
    a = parser.parse_args()
    for ds in a.datasets:
        paths = archive(a.out, STATIONS[ds], a.offline)
        derive(a.out,a.source,ds,paths)

