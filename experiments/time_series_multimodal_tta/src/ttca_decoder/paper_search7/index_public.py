"""A global, chronological index of issuer records. No prediction target enters this job."""

import argparse
from pathlib import Path
from datetime import datetime, timezone, timedelta
from time import monotonic
from urllib.parse import urljoin
from zoneinfo import ZoneInfo
from zipfile import ZipFile
import json
import re
from collections import Counter, defaultdict
from calendar import monthrange
from bs4 import BeautifulSoup
from catalog import tidy, iso
from common import sha, read, load, digest, publish, receipt
from collect_public import OFFICES, HAZARDS, PARENT

UTC = timezone.utc
HEADER = re.compile(r"(?m)^[A-Z]{4}\d\d [A-Z]{4} (\d\d)(\d\d)(\d\d)\b")
CLOCK = re.compile(r"(?im)^\s*(\d{1,4})\s?([AP]M)\s+([A-Z]{3})\s+\w{3}\s+(\w{3} +\d{1,2} +\d{4})\b")
ZONES = {"EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "PST": -8, "PDT": -7, "MST": -7, "MDT": -6}
END = int(datetime(2024, 5, 1, tzinfo=UTC).timestamp())
BEGIN = int(datetime(2012, 1, 1, tzinfo=UTC).timestamp())


def visible(stamp, raw):
    clocks = [stamp]
    for h in HEADER.finditer(raw[:550]):
        day, hour, minute = map(int, h.groups())
        options = []
        for off in range(-1, 2):
            n = stamp.month - 1 + off
            y, m = stamp.year + n // 12, n % 12 + 1
            if 1 <= day <= monthrange(y, m)[1] and hour < 24 and minute < 60:
                options.append(datetime(y, m, day, hour, minute, tzinfo=UTC))
        if not options:
            return None
        clocks.append(min(options, key=lambda x: abs(x - stamp)))
    m = CLOCK.search(raw[:3000])
    if m and m[3] in ZONES:
        try:
            h = datetime.strptime(m[4] + " " + m[1].zfill(4) + m[2].upper(), "%b %d %Y %I%M%p")
        except ValueError:
            return None
        clocks.append(h.replace(tzinfo=timezone(timedelta(hours=ZONES[m[3]]))))
    if any(abs(v - stamp) > timedelta(hours=18) for v in clocks):
        return None
    return int(max(clocks).timestamp()) + 1800


def files(folder, ledger):
    for key, h in sorted(ledger.items()):
        sign = folder / key
        assert sha(sign) == h
        meta = read(sign)
        path = sign.with_suffix("")
        assert sha(path) == meta["sha256"]
        yield path, meta["sha256"], meta["url"]


def day(s):
    # Date-only entries become eligible at noon UTC on the following day.
    return int(datetime.fromisoformat(s[:10]).replace(tzinfo=UTC).timestamp()) + 36 * 3600


def clean(s):
    return tidy(re.sub(r"<[^>]*>", " ", s or ""))


def statements(files, emit):
    for p, h, url in files:
        if p.name.startswith("board-"):
            for x in read(p):
                if not x.get("d"):
                    continue
                fmt = "%m/%d/%Y"
                if " " in x["d"]:
                    when = datetime.strptime(x["d"], fmt + " %I:%M:%S %p")
                    ts = int(when.replace(tzinfo=ZoneInfo("America/New_York")).timestamp()) + 1800
                else:
                    ts = day(datetime.strptime(x["d"], fmt).isoformat())
                emit(
                    ts,
                    "Fed",
                    p.stem,
                    "US Federal Reserve " + clean(x["t"]),
                    " ".join(clean(x.get(k)) for k in ("pt", "t", "s", "lo")),
                    urljoin(url, x["l"]),
                    h,
                )
        elif p.name.startswith("ecb-"):
            blocks = re.split(r'<dt isoDate="([0-9-]+)"', load(p))
            for date, page in zip(blocks[1::2], blocks[2::2]):
                link = re.search(r'class="title">\s*<a [^>]*?href="([^"]+)"[^>]*>(.*?)</a>', page, re.S)
                if link:
                    title = clean(link[2])
                    emit(
                        day(date),
                        "ECB",
                        "press",
                        "European Central Bank " + title,
                        title,
                        urljoin(url, link[1]),
                        h,
                    )
        elif p.name.startswith("jp-"):
            for row in BeautifulSoup(load(p), "html.parser").select("tr"):
                cells = row.select("td")
                if not cells:
                    continue
                assert len(cells) == 2
                a = cells[1].find("a")
                date = tidy(cells[0].get_text()).replace(",", "").split()
                date[0] = date[0][:3]
                date = datetime.strptime(" ".join(date), "%b %d %Y").date().isoformat()
                title = tidy(a.get_text()).split("[PDF")[0].strip()
                emit(
                    day(date),
                    "BoJ",
                    "policy",
                    "Bank of Japan monetary policy " + title,
                    title,
                    urljoin(url, a["href"]),
                    h,
                )
        elif p.name.startswith(("diseaseoutbreaknews-", "newsitems-")):
            for x in read(p)["value"]:
                date = x.get("PublicationDate", x.get("PublicationDateAndTime"))
                if not date or not x.get("Title") or not x.get("UrlName"):
                    continue
                page = "emergencies/disease-outbreak-news/item/" if "PublicationDate" in x else "news/item/"
                title = clean(x["Title"])
                emit(
                    day(date),
                    "WHO",
                    "outbreak" if "PublicationDate" in x else "news",
                    "World Health Organization " + title,
                    title,
                    "https://www.who.int/" + page + x["UrlName"],
                    h,
                )
        else:
            assert p.name in ("us-han.html", "han-archive.json")  # truncated archive, excluded


def hazards(files, emit, excluded):
    for p, h, url in files:
        with ZipFile(p) as z:
            for member in z.infolist():
                name, date = member.filename.split("_")[:2]
                product, office = name[:3], name[3:]
                stamp = datetime.strptime(date[:12], "%Y%m%d%H%M").replace(tzinfo=UTC)
                raw = z.read(member).decode("ascii", "replace").replace("\r", "")
                ts = visible(stamp, raw)
                if ts is None:
                    excluded["conflicting_clock"] += 1
                    continue
                if re.search(r"(?im)\bTEST (MESSAGE|WARNING)\b|/T\.[A-Z]{3}\.", raw[:3000]):
                    excluded["test_notice"] += 1
                    continue
                lines = [tidy(v) for v in raw.splitlines() if v.strip()]
                if len(lines) < 5:
                    excluded["short"] += 1
                    continue
                heading = "NWS " + OFFICES[office] + " regional office " + HAZARDS[product] + " " + lines[3]
                emit(ts, "NWS", office + " " + product, heading, raw, url + "#" + member.filename, h)


def run(root):
    start = monotonic()
    out = root / "notices.jsonl"
    assert not out.exists()
    docs = {}
    excluded = Counter()
    sources = defaultdict(list)

    def emit(ts, issuer, stream, title, body, url, h):
        if not BEGIN <= ts < END:
            return
        text = tidy(body)[:2000]
        title = tidy(title)[:280]
        assert title and text and url.startswith(("http://", "https://"))
        key = digest([ts, issuer, stream, title, text])[:24]
        if key in docs:
            excluded["duplicate"] += 1
            return
        docs[key] = dict(
            uid=key, ts=ts, issuer=issuer, stream=stream, title=title, body=text, url=url, sha256=h
        )
        sources[issuer].append(ts)

    base = root / "public"
    index = {d: base / d / "index.json" for d in ("alerts", "institutions", "national")}
    corp = read(index["institutions"])["files"]
    for d, r in (
        (PARENT, corp["existing"]),
        (base / "institutions", corp["extensions"]),
        (base / "national", read(index["national"])["files"]),
    ):
        statements(files(d, r), emit)
    hazards(files(base / "alerts", read(index["alerts"])["files"]), emit, excluded)
    assert set(sources) == {"Fed", "BoJ", "ECB", "WHO", "NWS"}
    with out.open("x", encoding="utf-8") as f:
        for x in sorted(docs.values(), key=lambda v: (v["ts"], v["uid"])):
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    meta = {s: dict(first=iso(min(v)), last=iso(max(v)), n=len(v)) for s, v in sources.items()}
    print(meta, len(docs), excluded)
    publish(
        root / "notices.json",
        dict(
            n=len(docs),
            sources=meta,
            excluded=excluded,
            index={k: sha(v) for k, v in index.items()},
            sha256=sha(out),
            code=sha(Path(__file__)),
            **receipt(start),
        ),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--root", type=Path, required=True)
    run(**vars(a.parse_args()))
