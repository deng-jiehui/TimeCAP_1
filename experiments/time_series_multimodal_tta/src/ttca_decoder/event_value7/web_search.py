"""Discover public archives with the official standalone search API. No model completions or label uploads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from getpass import getpass
from datetime import datetime, timezone
import time
import requests

CACHE = Path('/disk/dengjiehui/.cache/timecap-research/value_v1/discovery')
ENDPOINT = 'https://api.deepseek.com/v1/tools/search'


def public_search(query, token, count=30):
    """Return candidates for publisher validation. Snippets are never accepted as evidence."""
    query = ' '.join(query.split())
    if not query or len(query)>450 or not 1<=count<=50:
        raise ValueError('invalid query or limit')
    body = dict(query=query, count=count, need_content=False)
    label = hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
    CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = CACHE/(label+'.json')
    if dest.exists():
        meta=json.loads(dest.read_text())
        assert meta['request']==body
        return meta
    headers={'Authorization':'Bearer '+token}
    with requests.Session() as session:
        session.trust_env=False
        resp=session.post(ENDPOINT, json=body, headers=headers, allow_redirects=False, timeout=(8,40))
        if resp.status_code!=200:
            raise RuntimeError('Official search HTTP ' + str(resp.status_code))
        rows=resp.json()['results']
    records=[]
    for r in rows:
        addr=r.get('url','')
        if urlsplit(addr).scheme=='https':
            records.append(dict(url=addr, title=r.get('title',''), published_at=r.get('published_at')))
    meta=dict(request=body, results=records, utc=datetime.now(timezone.utc).isoformat(),
              raw_sha256=hashlib.sha256(resp.content).hexdigest(), for_discovery_only=True)
    with dest.open('x',encoding='utf-8') as f:
        json.dump(meta,f,ensure_ascii=False)
    return meta


def run():
    p=argparse.ArgumentParser()
    p.add_argument('query',nargs='+',help='Public query strings only')
    p.add_argument('--count',type=int,default=30)
    p.add_argument('--request-limit',type=int,default=1)
    opt=p.parse_args()
    if len(opt.query)>opt.request_limit:
        p.error('Explicit request limit required for a batch')
    token=os.environ.get('DEEPSEEK_API_KEY') or getpass('Search credential (hidden): ')
    if not token.strip():
        raise ValueError('empty credential')
    for q in opt.query:
        try:
            result=public_search(q,token.strip(),opt.count)
        except requests.RequestException as e:
            raise SystemExit('Search transport unavailable: '+type(e).__name__) from None
        except RuntimeError as e:
            raise SystemExit(str(e)) from None
        print('Search results',len(result['results']),'domains',
              sorted(set(urlsplit(x['url']).hostname or '' for x in result['results']))[:5],flush=True)
        time.sleep(.35)


if __name__=='__main__':
    run()
