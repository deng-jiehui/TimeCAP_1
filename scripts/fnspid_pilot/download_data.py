import argparse
import shutil
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import config
from utils import ensure_dirs, file_size


def head_size(url: str):
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        length = response.headers.get("Content-Length")
        return int(length) if length else None


def download(url: str, dst: Path, skip_existing: bool = True) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if skip_existing and dst.exists() and dst.stat().st_size > 0:
        return {"path": str(dst), "status": "exists", "bytes": dst.stat().st_size}

    part = dst.with_suffix(dst.suffix + ".part")
    downloaded = part.stat().st_size if part.exists() else 0
    headers = {}
    mode = "wb"
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"
        mode = "ab"

    request = urllib.request.Request(url, headers=headers)
    started = time.time()
    with urllib.request.urlopen(request, timeout=120) as response, part.open(mode + "") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)
    part.replace(dst)
    return {
        "path": str(dst),
        "status": "downloaded",
        "bytes": dst.stat().st_size,
        "seconds": round(time.time() - started, 2),
    }


def write_manifest(raw_dir: Path, price_meta: dict, news_meta: dict) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = raw_dir / "data_manifest.md"
    now = datetime.now(timezone.utc).isoformat()
    content = f"""# FNSPID Raw Data Manifest

Generated at: `{now}`

## Sources

- GitHub: {config.FNSPID_GITHUB_URL}
- Hugging Face: {config.FNSPID_HF_URL}
- Price URL: {config.FNSPID_PRICE_URL}
- News URL: {config.FNSPID_NEWS_URL}

## Local Files

| File | Status | Bytes |
| --- | --- | ---: |
| `{config.PRICE_ZIP.name}` | {price_meta.get("status")} | {price_meta.get("bytes", 0)} |
| `{config.NEWS_CSV.name}` | {news_meta.get("status")} | {news_meta.get("bytes", 0)} |

## License and Citation Notes

The upstream repository states that the dataset is released for research and commercial use as of its 2025-07-24 README update, while older disclaimer text mentions commercial-use restrictions. Verify the current upstream license before redistribution.

Citation from upstream README:

```bibtex
@misc{{dong2024fnspid,
      title={{FNSPID: A Comprehensive Financial News Dataset in Time Series}},
      author={{Zihan Dong and Xinyu Fan and Zhiyuan Peng}},
      year={{2024}},
      eprint={{2402.06698}},
      archivePrefix={{arXiv}},
      primaryClass={{q-fin.ST}}
}}
```
"""
    manifest.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download FNSPID raw files.")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-news", action="store_true", help="Download only the price zip.")
    parser.add_argument("--no-price", action="store_true", help="Download only the news csv.")
    args = parser.parse_args()

    ensure_dirs(args.raw_dir)
    price_path = args.raw_dir / config.PRICE_ZIP.name
    news_path = args.raw_dir / config.NEWS_CSV.name

    price_meta = {"status": "skipped", "bytes": file_size(price_path)}
    news_meta = {"status": "skipped", "bytes": file_size(news_path)}

    print("Checking remote sizes...")
    if not args.no_price:
        expected = head_size(config.FNSPID_PRICE_URL)
        print(f"Price remote size: {expected}")
        price_meta = download(config.FNSPID_PRICE_URL, price_path, args.skip_existing)
        print(price_meta)
    if not args.no_news:
        expected = head_size(config.FNSPID_NEWS_URL)
        print(f"News remote size: {expected}")
        news_meta = download(config.FNSPID_NEWS_URL, news_path, args.skip_existing)
        print(news_meta)

    write_manifest(args.raw_dir, price_meta, news_meta)
    print(f"Wrote {args.raw_dir / 'data_manifest.md'}")


if __name__ == "__main__":
    main()

