"""Content-addressed receipts for public, read-only historical data requests."""
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit
import requests

from ground_reader import metadata, publish, sha

RUNS = Path(__file__).resolve().parents[2] / "runs_timecap_ttca"
ROOT = RUNS / "timecap_agent_original_k5_k32_s2022-26" / "raw"
HOSTS = {"mesonet.agron.iastate.edu", "api.delphi.cmu.edu", "query1.finance.yahoo.com"}


def read(path):
    return json.loads(path.read_text())


def get(folder, endpoint, params, kind, offline=False):
    """Resolve requests only to approved HTTPS origins. Incoming parameters never specify URLs."""
    parts = urlsplit(endpoint)
    if parts.scheme != "https" or parts.netloc not in HOSTS:
        raise ValueError("unsupported public origin")
    url = requests.Request("GET", endpoint, params=params).prepare().url
    key = hashlib.sha256(url.encode("utf8")).hexdigest()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (key + (".csv.gz" if kind != "json" else ".json"))
    record = folder / (key + ".meta.json")
    if not record.exists():
        if offline:
            raise FileNotFoundError(url)
        start = monotonic()
        for i in range(3):
            try:
                response = requests.get(url, headers={"User-Agent":"Mozilla/5.0"},
                                        timeout=(12,75), allow_redirects=False)
                response.raise_for_status()
                body = response.content
                if kind == "json":
                    doc = json.loads(body)
                    if not doc.get("epidata") and not doc.get("chart",{}).get("result"):
                        raise ValueError("No usable observations in public response")
                elif not body.startswith(kind.encode()):
                    raise ValueError("Unexpected CSV header")
                break
            except (ValueError,requests.RequestException):
                if i == 2:
                    raise
                sleep(2**i)
        data = body if kind=="json" else gzip.compress(body,mtime=0)
        try:
            publish(path, lambda f:f.write(data))
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError("Historical archive has changed; use a new output directory")
        if not record.exists():
            try:
                metadata(record,dict(url=url,sha256=sha(path),bytes=len(body),kind=kind,
                       received=datetime.now(timezone.utc).isoformat(),seconds=monotonic()-start))
            except FileExistsError:
                pass
    r=read(record)
    if r["url"] != url or r["sha256"] != sha(path) or r["kind"]!=kind:
        raise ValueError(f"Cache integrity error {path.name}")
    return path,dict(r,file=path.name)


def mos_year(root,station,year,offline=False):
    if not isinstance(station,str) or not station.isalnum() or len(station)!=4:
        raise ValueError("Expected four-character ICAO station")
    url="https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py"
    query=dict(station=station,model="GFS",year1=year,month1=1,day1=1,hour1=0,
               year2=year+1,month2=1,day2=1,hour2=0)
    return get(Path(root)/"mos",url,query,"runtime,ftime,model,",offline)
