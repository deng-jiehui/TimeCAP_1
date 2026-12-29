"""Download dated public alerts and institutional notices independently of target outcomes."""

import argparse
from datetime import date, timedelta
from pathlib import Path
from time import monotonic
from zipfile import BadZipFile, ZipFile
import io
import requests

from common import RUNS, HERE, read, publish, receipt, sha
from public_archive import get

PREVIOUS = RUNS / "timecap_search7_tab2_n4_h64_q2_tok48_s2022-26"
PARENT = PREVIOUS / "public/institutions"
OFFICES = {"OKX": "New York City NY", "MTR": "San Francisco CA", "HGX": "Houston TX"}
HAZARDS = {
    "NPW": "non precipitation warning",
    "WSW": "winter storm snow weather",
    "RFW": "fire weather",
    "FLS": "flood statement",
    "FFW": "flash flood warning",
    "CFW": "coastal flood warning",
    "SPS": "special weather statement",
    "SVR": "severe thunderstorm warning",
    "FFA": "flood watch",
    "FLW": "flood warning",
    "TOR": "tornado warning",
    "AQA": "air quality alert",
    "HLS": "hurricane local statement",
}
AFOS = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"
START, END = date(2012, 8, 1), date(2017, 12, 1)
LAST = "2024-04-30"
assert set(HAZARDS) == set(read(HERE.parent / "search8/streams.json")["warnings"])


def institutions(s, folder):
    parent = read(PARENT / "receipt.json")["receipts"]
    for k, v in parent.items():
        assert sha(PARENT / k) == v
        assert sha((PARENT / k).with_suffix("")) == read(PARENT / k)["sha256"]
    for yr in range(2023, 2025):
        get(
            s,
            folder,
            f"ecb-{yr}.html",
            f"https://www.ecb.europa.eu/press/pr/date/{yr}/html/index_include.en.html",
        )
    for stream, field in [
        ("diseaseoutbreaknews", "PublicationDate"),
        ("newsitems", "PublicationDateAndTime"),
    ]:
        nums = [int(k.split("-")[1].split(".")[0]) for k in parent if k.startswith(stream + "-")]
        assert sorted(nums) == list(range(max(nums) + 1))
        # Repeat the last page, deduplicate later by canonical document identifier.
        for i in range(max(nums), 200):
            name = f"{stream}-{i:03}.json"
            url = "https://www.who.int/api/news/" + stream
            path = get(
                s,
                folder,
                name,
                url,
                {
                    "$select": f"Title,{field},UrlName",
                    "$orderby": f"{field} asc,UrlName asc",
                    "$top": 100,
                    "$skip": i * 100,
                },
            )
            rows = read(path)["value"]
            dates = [str(r[field])[:10] for r in rows if r[field]]
            print(name, len(dates), min(dates), max(dates), flush=True)
            if len(rows) < 100 or min(dates) > LAST:
                break
    rec = {k: sha(PARENT / k) for k in parent if not (folder / k).is_file()}
    return {
        "existing": rec,
        "extensions": {
            p.name: sha(p) for p in folder.glob("*.json") if p.name.endswith((".html.json", ".json.json"))
        },
    }


def alerts(s, folder):
    keys = ",".join(p + o for o in OFFICES for p in HAZARDS)
    start = START
    record = {}
    while start < END:
        end = min(start + timedelta(days=90), END)
        params = dict(
            pil=keys, fmt="zip", sdate=f"{start}T00:00Z", edate=f"{end}T00:00Z", limit=9999, order="asc"
        )
        name = f"hazard-{start}-{end}.zip"
        f = folder / name
        note = f.with_suffix(".zip.json")
        if not note.exists():
            t = monotonic()
            for retry in range(5):
                try:
                    r = s.get(AFOS, params=params, timeout=(15, 220))
                    r.raise_for_status()
                    with ZipFile(io.BytesIO(r.content)) as z:
                        n = len(z.namelist())
                        assert 0 < n < 9999 and z.testzip() is None
                        assert all(k.split("_")[0] in keys.split(",") for k in z.namelist())
                    break
                except (requests.RequestException, ValueError, AssertionError, BadZipFile) as exc:
                    print(start, retry, type(exc).__name__, flush=True)
                    if retry == 4:
                        raise
            if f.exists():
                assert f.read_bytes() == r.content
            else:
                with f.open("xb") as w:
                    w.write(r.content)
            publish(note, dict(sha256=sha(f), params=params, url=r.url, count=n, **receipt(t)))
        d = read(note)
        assert sha(f) == d["sha256"] and d["params"] == params
        record[note.name] = sha(note)
        print(name, d["count"], flush=True)
        start = end
    return record


def collect(root, source):
    dest = root / "public" / source
    dest.mkdir(exist_ok=True, parents=True)
    stamp = dest / "index.json"
    assert not stamp.exists()
    t = monotonic()
    with requests.Session() as s:
        record = {"institutions": institutions, "alerts": alerts}[source](s, dest)
    publish(stamp, dict(files=record, **receipt(t), code=sha(Path(__file__))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--source", choices=["alerts", "institutions"], required=True)
    collect(**vars(p.parse_args()))
