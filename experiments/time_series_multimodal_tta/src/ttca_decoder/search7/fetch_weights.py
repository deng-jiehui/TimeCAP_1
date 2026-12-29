"""Fetch the public, unmodified TabICL checkpoint. Verify content before use."""
from hashlib import sha256
from pathlib import Path
import argparse
import requests

CHECKSUM = 'bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0'
URL = ('https://huggingface.co/jingang/TabICL/resolve/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/'
       'tabicl-classifier-v2-20260212.ckpt')
SIZE = 110368038


def download(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        assert sha256(dest.read_bytes()).hexdigest() == CHECKSUM
        return
    part = dest.with_suffix('.ckpt.part')
    start = part.stat().st_size if part.exists() else 0
    with requests.Session() as s, part.open('ab') as stream:
        while start < SIZE:
            end = min(SIZE, start + 4 * (1 << 20)) - 1
            for retry in range(5):
                try:
                    resp = s.get(URL, headers={'Range': f'bytes={start}-{end}'}, timeout=(10, 50))
                    resp.raise_for_status()
                    if resp.headers.get('content-range') != f'bytes {start}-{end}/{SIZE}':
                        raise ValueError('Cannot verify requested byte range')
                    if len(resp.content) != end - start + 1:
                        raise ValueError('truncated')
                    stream.write(resp.content)
                    start = end + 1
                    print(start, 'of', SIZE, flush=True)
                    break
                except (requests.RequestException, ValueError):
                    if retry == 4:
                        raise
    if sha256(part.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError('wrong checkpoint')
    part.rename(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    download(parser.parse_args().dest)
