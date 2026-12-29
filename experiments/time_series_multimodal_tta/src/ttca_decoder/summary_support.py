"""Lexical coverage and numerical endpoint traceability in archived training summaries.

No outcome files, embeddings, models, or scores. No automatic claim labels.
"""
import argparse
import csv
import hashlib
import json
import pickle
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
ARCHIVE = (Path(__file__).resolve().parents[2] / "runs_timecap_ttca" /
           "timecap_research15_d16_lr-1e3_bs-64_ep8_s2022-2030")
CALENDAR = ARCHIVE / "mortality_calendar_d16_lr-1e3_bs64_ep8"
MORT = "healthcare_mortality"
# Deliberately narrow. Example: "from 2.36% to 5.78%". No spelled numbers or units.
NUMBER = r"(\d+(?:,\d{3})*\.\d{2})"
PAIR = re.compile(r"\bfrom\s+\$?" + NUMBER + r"(%)?\s+to\s+\$?" + NUMBER + r"(%)?(?![\d%])", re.I)
PART = re.compile(r"\b(?:morning|afternoon|evening|overnight|midday|noon|midnight|dawn|dusk)\b", re.I)
SUB = re.compile(r"\b(?:past|last|first|final|initial|next|previous|recent)\s+(\d+)[ -]+"
                 r"(?:market |trading )?(hour|day|week)s?\b", re.I)
WEEK = re.compile(r"\bweek\s+(\d{1,2})\b", re.I)
PCT_WEEK = re.compile(r"\b(\d{1,2}\.\d{2})% (?:in|at|during|by) (?:the )?week (\d{1,2})\b", re.I)
YEAR = re.compile(r"(?<![\d.])20\d{2}(?![\d.])")
COUNTS = {"weather_hs": 1128, "weather_ny": 1128, "weather_sf": 1128,
          "finance_sp500": 722, "finance_nikkei": 722, "healthcare_positive": 236, MORT: 205}


def rows():
    for folder in [ARCHIVE, CALENDAR]:
        with (folder / "split_manifest.csv").open() as f:
            for r in csv.DictReader(f):
                ds = r["dataset"]
                if r["strict"] == "train" and (ds == MORT) == (folder == CALENDAR):
                    assert r["original"] == "train" and r["sample_id"].startswith(ds + "_")
                    yield r


def text_for(r, rebuilt):
    key = r["sample_id"].rsplit("_", 1)[1]
    domain, sub = r["dataset"].split("_", 1)
    if r["dataset"] == MORT:
        assert r["target_ready_time"].replace("-", "") == key
        return rebuilt[r["sample_id"]]
    assert int(key) == int(r["input_start_row"])
    stem = {"weather": f"{sub}_{key}", "finance": key, "healthcare": f"{key}_positive"}[domain]
    return (ROOT / "dataset" / domain / "gpt_summary" / (stem + ".txt")).read_text()


def pairs(text):
    for start, pct1, end, pct2 in PAIR.findall(text):
        if pct1 == pct2:
            yield Decimal(start.replace(",", "")), Decimal(end.replace(",", "")), bool(pct1)


def endpoints(ds, raw, i, j):
    # Recreate prompt precision. No lookup outside this historical input window.
    if ds.startswith("finance"):
        columns = range(1, 10)
    elif ds == "healthcare_positive":
        columns = (4, 5, 6)
    else:
        columns = range(5)
    def value(t, c):
        return Decimal(f"{float(raw[t,c]):.2f}")
    return {(value(i, c), value(j, c), ds == "healthcare_positive" or
             (ds.startswith("weather") and c == 0)) for c in columns}


def collect():
    selected = list(rows())
    assert Counter(r["dataset"] for r in selected) == COUNTS
    assert len({r["sample_id"] for r in selected}) == len(selected)
    def records(ds):
        return [(r["input_start_row"], r["input_end_row"], r["sample_id"].split("_")[-1])
                for r in selected if r["dataset"] == ds]
    assert records("finance_sp500") == records("finance_nikkei")
    # main.json has one serialized key/value per line in chronological order.
    # Stop at the final strict training ID, without reading subsequent summaries.
    rebuilt = {}
    with (ARCHIVE / "mortality_calendar_inputs/main.json").open() as f:
        assert next(f).strip() == "{"
        for _ in range(COUNTS[MORT]):
            rebuilt.update(json.loads("{" + next(f).strip().rstrip(",") + "}"))
    results, seen = {}, {}
    for ds in COUNTS:
        source = "finance" if ds.startswith("finance") else ds
        if source in seen:
            results[ds] = {**seen[source], "same_inputs_as": "finance_sp500"}
            continue
        domain, sub = ds.split("_", 1)
        suffix = "" if domain == "finance" else "_" + sub
        if ds != MORT:
            with (ROOT / "dataset" / domain / ("time_series" + suffix + ".pkl")).open("rb") as f:
                raw = pickle.load(f)
        count = Counter(n=0, daypart=0, numbered_subwindow=0, numbered_week=0,
                        pair_docs=0, pairs=0, matched_docs=0, matched_pairs=0,
                        two_different_matched_pairs=0)
        digest = hashlib.sha256()
        for r in selected:
            if r["dataset"] != ds:
                continue
            i, j = int(r["input_start_row"]), int(r["input_end_row"])
            n = j + 1 - i
            text = text_for(r, rebuilt)
            assert text.strip() and n == (24 if domain == "weather" else 20)
            unit = dict(weather="hour", healthcare="week", finance="day")[domain]
            count["n"] += 1
            count["daypart"] += bool(PART.search(text))
            count["numbered_subwindow"] += any(0 < int(k) < n and u.lower() == unit
                                               for k, u in SUB.findall(text))
            count["numbered_week"] += any(0 < int(k) <= 20 for k in WEEK.findall(text))
            extracted = list(pairs(text))
            count["pair_docs"] += bool(extracted)
            count["pairs"] += len(extracted)
            digest.update(json.dumps([i, j, text]).encode())
            if ds == MORT:
                count["year_like_after_input"] += any(int(y) > int(r["input_end_time"][:4])
                                                      for y in YEAR.findall(text))
                continue
            if ds == "healthcare_positive":
                values = [{f"{float(raw[t,c]):.2f}" for c in (4, 5, 6)} for t in range(i, j+1)]
                digest.update(str([sorted(v) for v in values]).encode())
                links = [(x, int(w)-1) for x, w in PCT_WEEK.findall(text) if 1 <= int(w) <= n]
                matched = [(x, w) for x, w in links if x in values[w]]
                count["week_pct_docs"] += bool(links)
                count["week_pct_links"] += len(links)
                count["week_pct_matched"] += len(matched)
                count["week_pct_matched_docs"] += bool(matched)
                count["week_pct_two_distinct_matched_weeks"] += len({w for _, w in matched}) >= 2
                count["week_pct_matches_over_all_20_rotations"] += sum(
                    x in v for x, _ in links for v in values)
            pool = endpoints(ds, raw, i, j)
            digest.update(str(sorted(pool)).encode())
            hits = [item for item in extracted if item in pool]
            count["matched_docs"] += bool(hits)
            count["two_different_matched_pairs"] += len(set(hits)) >= 2
            count["matched_pairs"] += len(hits)
        if ds == MORT:
            for k in ("matched_docs", "matched_pairs", "two_different_matched_pairs"):
                del count[k]
        results[ds] = seen[source] = {**count, "selected_hash": digest.hexdigest()}
    return dict(scope="Strict train summaries only. Endpoint match ignores variable identity. "
                      "Lexical pattern counts are not claim verification scores.",
                source=ARCHIVE.name, code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                datasets=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="New JSON output, otherwise stdout.")
    args = ap.parse_args()
    report = json.dumps(collect(), ensure_ascii=False, indent=2) + "\n"
    if args.out:
        with args.out.open("x") as target:
            target.write(report)
    else:
        print(report, end="")

