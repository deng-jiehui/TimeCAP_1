"""A chronological, publication-level record store with no routing by task."""

import html
import json
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from math import log
from pathlib import Path
from urllib.parse import urlparse
from common import digest, read, sha

DAY = 86400
HORIZON = 30  # maximum query span in calendar days, independent of domain
K = 5
SCHEMA = """
CREATE TABLE docs (
 id TEXT PRIMARY KEY, ts INTEGER NOT NULL, family TEXT NOT NULL, stream TEXT NOT NULL,
 title TEXT NOT NULL, body TEXT NOT NULL, numbers TEXT NOT NULL, url TEXT NOT NULL,
 provenance TEXT NOT NULL, series INTEGER NOT NULL
);
"""
INDEX = """
CREATE INDEX clock ON docs(ts,series);
CREATE INDEX series_clock ON docs(stream,ts,id);
"""
SPACE = re.compile(r"\s+")
WORDS = re.compile(r"[^\W_]+", re.UNICODE)
COMMON = frozenset(
    "the a an was for if with be next it to above below this on at us will in of and or is how"
    " do does are that have by over within has from there their what past last new latest".split()
) - {"new", "us"}


def tidy(s):
    return SPACE.sub(" ", html.unescape(str(s))).strip()


def iso(t):
    return datetime.fromtimestamp(int(t), tz=timezone.utc).isoformat()


def words(s):
    return tuple(w for w in WORDS.findall(s.casefold()) if w not in COMMON and len(w) > 1)


@dataclass(frozen=True)
class Card:
    id: str
    ts: int
    family: str
    stream: str
    title: str

    def shown(self, cutoff):
        return dict(
            id=self.id, title=self.title, family=self.family, hours_ago=(int(cutoff) - self.ts) // 3600
        )


@dataclass(frozen=True)
class Article(Card):
    body: str
    numbers: str
    url: str
    provenance: str
    series: int

    def visible(self):
        return self.title + "\n" + self.body


class Writer:
    def __init__(self, path):
        if path.exists():
            raise FileExistsError(path)
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)
        self.stats = Counter()
        self.ignored = Counter()

    def add(self, ts, family, stream, title, body, url, provenance, values=(), series=True):
        title, body = tidy(title)[:280], tidy(body)[:2000]
        if not title or not body or not words(title):
            self.ignored[family] += 1
            return
        assert len(provenance) == 64 and urlparse(url).scheme in ("http", "https")
        nums = json.dumps(list(values), allow_nan=False)
        key = digest([int(ts), family, stream, title, body, nums, url])[:24]
        rec = (key, int(ts), family, stream, title, body, nums, url, provenance, int(series))
        count = self.db.execute("INSERT OR IGNORE INTO docs VALUES (?,?,?,?,?,?,?,?,?,?)", rec).rowcount
        self.stats[family] += count
        self.ignored[family] += 1 - count

    def finish(self):
        self.db.commit()
        self.db.executescript(INDEX)
        assert self.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        self.db.close()
        return dict(counts=dict(self.stats), duplicates_or_empty=dict(self.ignored))


def bm25(query, cards, limit):
    """Local document frequencies come only from the visible snapshot, with no future IDF."""
    query = set(words(query))
    if not query or not cards:
        return []
    labels = [words(c.title) for c in cards]
    freq = Counter(w for row in labels for w in query.intersection(row))
    n = len(cards)
    avg = max(1.0, sum(map(len, labels)) / n)
    score = {w: log((n + 1) / (m + 0.5)) for w, m in freq.items()}
    matches = []
    for card, label in zip(cards, labels):
        common = query.intersection(label)
        if not common:
            continue
        den = 1.2 * (0.25 + 0.75 * len(label) / avg)
        s = sum(score[w] * (2.2 * label.count(w)) / (label.count(w) + den) for w in sorted(common))
        matches.append((-s, -card.ts, card.id, card))
    return [m[-1] for m in sorted(matches)[:limit]]


class Catalog:
    """The planner sees only search cards and explicitly opened bodies."""

    def __init__(self, path):
        self.db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
        self.db.execute("PRAGMA query_only=ON")

    @lru_cache(maxsize=24)
    def snapshot(self, cutoff, days):
        assert 1 <= days <= HORIZON
        sql = (
            "SELECT id,ts,family,stream,title,series FROM docs WHERE ts>=? AND ts<? ORDER BY ts DESC,id DESC"
        )
        seen = set()
        cards = []
        for *row, series in self.db.execute(sql, (int(cutoff) - DAY * days, int(cutoff))):
            c = Card(*row)
            if not series or c.stream not in seen:
                cards.append(c)
            seen.add(c.stream)
        return tuple(cards)

    def search(self, query, cutoff, days, exclude=(), limit=K, omit=()):
        if not isinstance(query, str) or not 1 <= len(query) <= 210 or not 1 <= days <= HORIZON:
            raise ValueError("Invalid search request")
        candidates = [
            x
            for x in self.snapshot(int(cutoff), int(days))
            if x.stream not in exclude and x.family not in omit
        ]
        return bm25(query, candidates, limit)

    def open_id(self, uid, cutoff):
        r = self.db.execute("SELECT * FROM docs WHERE id=? AND ts<?", (uid, int(cutoff))).fetchone()
        if not r or r[1] < cutoff - HORIZON * DAY:
            raise LookupError("Record outside allowed clock")
        return Article(*r)

    def open_rank(self, cards, rank, cutoff):
        if not 1 <= rank <= len(cards):
            raise LookupError("Unknown rank")
        return self.open_id(cards[rank - 1].id, cutoff)

    def matched(self, stream, cutoffs):
        # Historical analogue for this one released series, never the future target window.
        sql = "SELECT * FROM docs WHERE stream=? AND ts<? AND ts>=? ORDER BY ts DESC,id DESC LIMIT 1"
        out = []
        for t in cutoffs:
            args = (stream, int(t), int(t) - HORIZON * DAY)
            row = self.db.execute(sql, args).fetchone()
            out.append(Article(*row) if row else None)
        return out


def open_archive(out):
    manifest = read(out / "catalog.json")
    path = out / "archive.sqlite"
    assert manifest["sha256"] == sha(path) and manifest["counts"]
    return Catalog(path)
