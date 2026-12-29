"""Public WFO text for three *original target cities* only. No labels or post-cutoff seeks."""
import argparse
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile
import requests

PILS = {'weather_ny': ('ZFPOKX', 'NYZ072'), 'weather_sf': ('ZFPMTR', 'CAZ006'),
        'weather_hs': ('ZFPHGX', 'TXZ213')}
HOST = 'https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py'
START = dt.date(2012, 10, 1)
END = dt.date(2014, 5, 26)  # exclusive, latest blind query starts at 2014-05-26T00:00Z
STAMP = '%Y%m%d%H%M'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def members(payload, pil, start, end):
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        entries = z.infolist()
        assert 0 < len(entries) < 9999
        for rec in entries:
            assert rec.filename.startswith(pil+'_') and rec.file_size < 2_000_000
            date = dt.datetime.strptime(rec.filename[len(pil)+1:][:12], STAMP)
            body = z.read(rec)
            assert start <= date.date() < end
            assert pil.encode() in body[:200]
            yield date, body


def download(session, root, pil, start, end, offline, preview=None):
    q = dict(pil=pil, fmt='zip', sdate=f'{start}T00:00Z', edate=f'{end}T00:00Z',
             limit=9999, order='asc')
    path = root/f'{pil}_{start}_{end}.zip'
    spec = path.with_suffix('.json')
    url = requests.Request('GET', HOST, params=q).prepare().url
    if path.is_file():
        meta = json.loads(spec.read_text())
        assert sha(path.read_bytes()) == meta['sha256'] and meta['url'] == url
        return
    if offline:
        raise FileNotFoundError(path)
    tic = time.monotonic()
    for j in range(10):
        try:
            if preview:
                payload = preview.read_bytes()
            else:
                r = session.get(url, timeout=(12, 150), allow_redirects=False)
                r.raise_for_status()
                payload = r.content
            rows = list(members(payload, pil, start, end))
            break
        except (requests.RequestException, zipfile.BadZipFile) as e:
            print(pil, start, j, type(e).__name__, str(e)[-110:], flush=True)
            if j == 9:
                raise
            time.sleep(1+min(j, 5))
    # The server returns stored files. Recompress identical bytes with unique member keys.
    with zipfile.ZipFile(path.with_suffix('.part'), 'x', compression=zipfile.ZIP_DEFLATED) as f:
        for i, (t, body) in enumerate(rows):
            info = zipfile.ZipInfo(f'{pil}_{t.strftime(STAMP)}_{i:05d}.txt', t.timetuple()[:6])
            f.writestr(info, body, compress_type=zipfile.ZIP_DEFLATED)
    tmp = path.with_suffix('.part')
    assert list(members(tmp.read_bytes(), pil, start, end)) == rows
    item = dict(url=url, response_sha256=sha(payload), sha256=sha(tmp.read_bytes()),
                member_sha256=sha(b''.join(b for _, b in rows)), count=len(rows),
                utc=dt.datetime.now(dt.timezone.utc).isoformat(), seconds=time.monotonic()-tic)
    with spec.open('x') as f:
        json.dump(item, f, indent=2)
    tmp.rename(path)
    print(pil, start, end, len(rows), round(item['seconds'], 1), flush=True)


def ranges():
    t = START
    while t < END:
        e = min(t + dt.timedelta(days=45), END)
        yield t, e
        t = e


def read(root, ds):
    pil, _ = PILS[ds]
    for a, b in ranges():
        file = root/f'{pil}_{a}_{b}.zip'
        meta = json.loads(file.with_suffix('.json').read_text())
        data = file.read_bytes()
        assert sha(data) == meta['sha256']
        for t, body in members(data, pil, a, b):
            yield t, body.decode('latin1').replace('\r','')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--offline', action='store_true')
    a = p.parse_args()
    root = a.out/'zones'
    root.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    def work(pil):
        bad = []
        with requests.Session() as s:
            s.trust_env = False
            for start, end in ranges():
                preview = a.out/'format_sample_HGX.zip'
                use = pil=='ZFPHGX' and start==START and preview.exists()
                try:
                    download(s, root, pil, start, end, a.offline, preview if use else None)
                except requests.RequestException:
                    bad.append([pil, str(start)])
        return bad
    with ThreadPoolExecutor(max_workers=2) as pool:
        failures = sum(pool.map(work, [PILS[d][0] for d in ('weather_ny','weather_hs','weather_sf')]), [])
    if failures:
        raise RuntimeError(failures)


if __name__ == '__main__':
    main()
