"""Timestamped public sources. Never opens a benchmark sample or label.

Original primary agencies are retained. These optional streams are event
bulletins (outlooks, local reports and short-fuse notices) and a public
research corpus of dated press reports. Do not redistribute article text.
"""

import argparse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from time import monotonic, sleep
from zipfile import ZipFile, BadZipFile
import re
import lzma
import requests
from collect_public import AFOS, OFFICES
from index_public import HEADER, CLOCK, visible
from common import sha, publish, read, receipt, digest

REV = "6d997eb7c8293502ac3533fe559285531f5c3619"
REPO = "https://huggingface.co/datasets/luckycat37/financial-news-dataset"
KINDS = {"HWO": "Hazardous weather outlook", "NOW": "Short term forecast", "LSR": "Local storm report"}
ZONE = timezone.utc


def fetch(client, path, url, params=None):
    note = path.with_suffix(path.suffix + ".json")
    if note.exists():
        check = read(note)
        assert sha(path) == check["sha256"] and check["params"] == params and check["url"] == url
        return check
    tmp = path.with_suffix(path.suffix + ".part")
    tick = monotonic()
    for i in range(4):
        try:
            with client.get(url, params=params, timeout=(12, 120), stream=True) as response:
                response.raise_for_status()
                with tmp.open("wb") as f:
                    for block in response.iter_content(256 * 1024):
                        f.write(block)
            if tmp.name.endswith("zip.part"):
                with ZipFile(tmp) as z:
                    assert 0 < len(z.infolist()) < 9999 and z.testzip() is None
                    assert all(k.split("_")[0] in params["pil"].split(",") for k in z.namelist())
            if tmp.name.endswith("xz.part"):
                with lzma.open(tmp, "rt") as h:
                    assert h.read(1) in "[{"
            break
        except (requests.RequestException, BadZipFile, AssertionError, lzma.LZMAError) as exc:
            print(path.name, i, type(exc).__name__, str(exc)[:64], flush=True)
            if i == 3:
                raise
            sleep(2 + i)
    assert not path.exists()
    tmp.rename(path)
    data = dict(url=url, params=params, sha256=sha(path), size=path.stat().st_size, **receipt(tick))
    publish(note, data)
    print(path.name, data["size"], round(data["seconds"], 1), flush=True)
    return data


def acquire(root, part):
    dest = root / "public" / part
    dest.mkdir(exist_ok=True, parents=True)
    start = monotonic()
    notes = {}
    with requests.Session() as client:
        if part == "press":
            for year in range(2019, 2023):
                name = f"{year}_processed.json.xz"
                notes[name] = fetch(client, dest / name, REPO + "/resolve/" + REV + "/" + name)
        elif part == "bulletins":
            a = date(2012, 9, 1)
            stop = date(2016, 5, 14)
            while a < stop:
                b = min(stop, a + timedelta(days=120))
                params = dict(
                    pil=",".join(x + y for x in KINDS for y in OFFICES),
                    fmt="zip",
                    order="asc",
                    limit=9999,
                    sdate=str(a) + "T00:00Z",
                    edate=str(b) + "T00:00Z",
                )
                name = f"{a}_{b}.zip"
                notes[name] = fetch(client, dest / name, AFOS, params)
                a = b
    publish(dest / "index.json", dict(files=notes, **receipt(start)))


def bulletins(path, note, exclude):
    with ZipFile(path) as z:
        for row in sorted(z.infolist(), key=lambda e: e.filename):
            kind, stamp = row.filename.split("_")[:2]
            base = datetime.strptime(stamp[:12], "%Y%m%d%H%M").replace(tzinfo=ZONE)
            name, office = kind[:3], kind[3:]
            raw = z.read(row).decode("ascii", "replace").replace("\r", "").upper()
            latter = visible(base, raw)
            clock = CLOCK.search(raw[:3000])
            if (
                not clock
                or not HEADER.search(raw[:550])
                or not latter
                or re.search(r"\bTEST (MESSAGE|WARNING)\b", raw)
            ):
                exclude["date_or_test"] += 1
                continue
            # These are dated publications only, not verified ongoing alerts.
            # Special reports may cover past events. No future observation is imported.
            body = " ".join(raw[clock.end() :].split())
            ts = latter + 3600
            assert ts >= int(base.timestamp()) + 5400
            title = f"NWS {OFFICES[office]} {KINDS[name]}"
            yield dict(
                uid=digest([kind, ts, body])[:24],
                ts=ts,
                issuer=kind,
                stream=name,
                body=body,
                title=title,
                url=note["url"] + "?" + requests.compat.urlencode(note["params"]) + "#" + row.filename,
                sha256=note["sha256"],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--part", choices=["press", "bulletins"], required=True)
    acquire(**vars(p.parse_args()))
