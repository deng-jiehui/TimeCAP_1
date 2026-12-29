"""Freeze public record metadata independently of any benchmark, model, query or label."""
import argparse
from datetime import date, timedelta
from pathlib import Path
from time import monotonic
import json
import requests
from common import receipt, read, publish, sha

START, LAST = date(2012, 1, 1), date(2022, 7, 8)


def get(s, folder, name, url, params=None):
    f = folder / name
    log = f.with_suffix(f.suffix+'.json')
    if log.exists():
        info = read(log)
        assert info['sha256'] == sha(f) and info['request'] == [url, params]
        return f
    t = monotonic()
    for trial in range(3):
        try:
            r = s.get(url, params=params, timeout=(7, 25))
            r.raise_for_status()
            if name.endswith('.zip') and not r.content.startswith(b'PK'):
                raise ValueError('Expected ZIP')
            if name.endswith('.json'):
                json.loads(r.content)
            break
        except (requests.RequestException, ValueError):
            if trial == 2:
                raise
    with f.open('xb') as stream:
        stream.write(r.content)
    publish(log, dict(url=r.url, request=[url, params], sha256=sha(f), **receipt(t)))
    return f


def institutions(s, folder):
    for stream in ('press', 'speeches'):
        get(s, folder, f'board-{stream}.json', f'https://www.federalreserve.gov/json/ne-{stream}.json')
    for year in range(START.year, LAST.year+1):
        get(s, folder, f'ecb-{year}.html',
            f'https://www.ecb.europa.eu/press/pr/date/{year}/html/index_include.en.html')
    for stream, field in [('diseaseoutbreaknews', 'PublicationDate'), ('newsitems', 'PublicationDateAndTime')]:
        for i in range(200):
            name = f'{stream}-{i:03}.json'
            url = f'https://www.who.int/api/news/{stream}'
            path = get(s, folder, name, url, {
                '$select':f'Title,{field},UrlName', '$orderby':f'{field} asc,UrlName asc',
                '$top':100, '$skip':i * 100})
            rows = read(path)['value']
            if i % 10 == 0:
                print(name, len(rows), flush=True)
            if len(rows) < 100 or min(str(r[field] or '') for r in rows)[:10] > LAST.isoformat():
                break
    return []


def coverage(s, folder):
    # A reproducible, topic-agnostic sample of the global mentions index. No linked pages fetched.
    d = date(2015, 2, 20)
    gaps = []
    while d <= LAST:
        name = d.strftime('%Y%m%d120000.mentions.CSV.zip')
        url = 'https://data.gdeltproject.org/gdeltv2/' + name
        try:
            get(s, folder, name, url)
        except (requests.RequestException, ValueError) as error:
            print(name, type(error).__name__, flush=True)
            gaps.append(name)
        if d.month == 1 and d.day <= 3:
            print('year', d.year, 'missing', len(gaps), flush=True)
        d += timedelta(days=3)
    return gaps


def fetch(args):
    t = monotonic()
    folder = args.out / 'public' / args.collection
    folder.mkdir(parents=True, exist_ok=True)
    assert not (folder / 'receipt.json').exists()
    with requests.Session() as s:
        gaps = globals()[args.collection](s, folder)
    indexes = {p.name:sha(p) for p in sorted(folder.glob('*.*.json'))}
    publish(folder/'receipt.json', dict(start=str(START), end=str(LAST), code=sha(__file__),
                                       receipts=indexes, gaps=gaps, **receipt(t)))
    print('files', len(indexes), 'gaps', len(gaps), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--collection', choices=('institutions','coverage'), required=True)
    fetch(parser.parse_args())
