"""Original US announcement plans only. All input dates are New York dates.

The following five indicators are *scheduled* between closes, not realized.
OMB's September schedule for the following year (CPI, employment situation,
PPI, personal income & outlays including PCE) and Fed's advance FOMC meeting
plans (day 2) are never updated using actual releases or emergency meetings.
Use a conservative availability date of 31 December of the preceding year.
An American event planned on a Tokyo target day falls AFTER the Tokyo close.
For that use case pass the date of the last US close before the Tokyo target
as the upper endpoint. Equal endpoints give zero exposure.

Run this file to check the transcription against all original government
documents (pypdf==6.12.1); inference only needs NumPy and the dates below.
Each original document's URL and checksum is in asof_calendar_sources/sources.json.
"""
import hashlib
import json
import re
from datetime import date
from pathlib import Path
import numpy as np

COLUMNS = ("cpi", "employment", "fomc", "ppi", "pce")
SOURCES = Path(__file__).with_name("asof_calendar_sources")
DIGEST = "9277282e19032534c2f95891b269105a2c84710d0f6d93d9331f8719d142232e"

# Calendar days by month. A dash means no entry, '/' means two in one month.
# FOMC columns use MMDD because they are not monthly.
_PLANS = {
    2019: ("11 13 12 10 10 12 11 13 12 10 13 11", "4 1 8 5 3 7 5 2 6 4 1 6",
           "0130 0320 0501 0619 0731 0918 1030 1211", "15 14 13 11 9 11 12 9 11 8 14 12",
           "31 - 1/29 29 31 28 30 30 27 31 27 20"),
    2020: ("14 13 11 10 12 10 14 12 11 13 12 10", "10 7 6 3 8 5 2 7 4 2 6 4",
           "0129 0318 0429 0610 0729 0916 1105 1216", "15 19 12 9 13 11 10 11 10 14 13 11",
           "31 28 27 30 29 26 31 28 - 1/30 25 23"),
    2021: ("13 10 10 13 12 10 13 11 14 13 10 10", "8 5 5 2 7 4 2 6 3 8 5 3",
           "0127 0317 0428 0616 0728 0922 1103 1215", "15 17 12 9 13 15 14 12 10 14 9 14",
           "29 26 26 30 28 25 30 27 - 1/29 24 23"),
    2022: ("12 10 10 12 11 10 13 10 13 13 10 13", "7 4 4 1 6 3 8 5 2 7 4 2",
           "0126 0316 0504 0615 0727 0921 1102 1214", "13 15 15 13 12 14 14 11 14 12 15 9",
           "28 25 31 29 27 30 29 26 30 28 - 1/23"),
    2023: ("12 14 14 12 10 13 12 10 13 12 14 12", "6 3 10 7 5 2 7 4 1 6 3 8",
           "0201 0322 0503 0614 0726 0920 1101 1213", "18 16 15 13 11 14 13 11 14 11 15 13",
           "27 24 31 28 26 30 28 31 29 27 30 22"),
    2024: ("11 13 12 10 15 12 11 14 11 10 13 11", "5 2 8 5 3 7 5 2 6 4 1 6",
           "0131 0320 0501 0612 0731 0918 1107 1218", "12 16 14 11 14 13 12 13 12 11 14 12",
           "26 29 29 26 31 28 26 30 27 31 27 20"),
    2025: ("15 12 12 10 13 11 15 12 11 15 13 10", "10 7 7 4 2 6 3 1 5 3 7 5",
           "0129 0319 0507 0618 0730 0917 1029 1210", "14 13 13 11 15 12 16 14 10 16 14 11",
           "31 28 28 30 30 27 31 29 26 31 26 19"),
    2026: ("13 11 11 10 12 10 14 12 11 14 10 10", "9 6 6 3 8 5 2 7 4 2 6 4",
           "0128 0318 0429 0617 0729 0916 1028 1209", "14 12 12 14 13 11 15 13 10 15 13 15",
           "29 26 27 30 28 25 30 26 30 29 25 23"),
}


def _scheduled(year, column):
    cells = _PLANS[year][column].split()
    if COLUMNS[column] == "fomc":
        return [date(year, int(v[:2]), int(v[2:])) for v in cells]
    return [date(year, month, int(day)) for month, value in enumerate(cells, 1)
            for day in value.split("/") if day != "-"]


def calendar_features(dates, cut):
    """Return n x 5 float flags for pre-announced events in (cut, dates].

    Only defined for 2019–2026. A cutoff before the conservative knowledge
    date for a schedule cannot see any of that schedule's events.
    """
    target, origin = [np.asarray(a, dtype="datetime64[D]") for a in (dates, cut)]
    if target.ndim != 1 or target.shape != origin.shape:
        raise ValueError("Expected date and cutoff vectors of equal length")
    if np.any(np.isnat(origin) | np.isnat(target) | (target < origin)):
        raise ValueError("Invalid or reversed interval")
    if np.any((target < np.datetime64("2019-01-01")) | (target > np.datetime64("2026-12-31"))):
        raise ValueError("No US calendar for that target year")
    x = np.zeros((len(target), len(COLUMNS)), dtype=bool)
    for year in _PLANS:
        known = origin >= np.datetime64(f"{year-1}-12-31")
        for col in range(len(COLUMNS)):
            plan = np.asarray(_scheduled(year, col), dtype="datetime64[D]")
            x[:, col] |= known & (plan.searchsorted(origin, "right") < plan.searchsorted(target, "right"))
    return x.astype(float)


def audit():
    """Validate input snapshots, dates, table rows and calendar boundary cases."""
    from pypdf import PdfReader
    manifest = (SOURCES / "sources.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == DIGEST
    sources = json.loads(manifest)
    for name, record in sources.items():
        assert hashlib.sha256((SOURCES / name).read_bytes()).hexdigest() == record["sha256"]
    fed = sorted(k for k in sources if k.startswith("fed_"))
    months = "January February March April May June July August September October November December".split()
    for year, rows in _PLANS.items():
        pdf = PdfReader(SOURCES / f"omb_{year}.pdf")
        for attr in ("/CreationDate", "/ModDate"):
            assert pdf.metadata[attr].startswith(f"D:{year-1}09")
        text = " ".join(" ".join(p.extract_text() for p in pdf.pages).split())
        titles = {0: ("Consumer Price Index", "Real Earnings"), 1: ("Employment Situation", "Producer Price"),
                  3: ("Producer Price Indexes", "Consumer Price"), 4: ("Personal Income and Outlays", "Gross Domestic")}
        for k, (start, end) in titles.items():
            line = text.split(start, 1)[1].split(end, 1)[0]
            line = re.sub(r"^\d+|10 a\.m\.", "", line)
            # Some PDFs split individual digits. Verify the digits and the
            # month placement separately (PCE can have two dates per month).
            assert re.sub(r"\D", "", line) == re.sub(r"\D", "", rows[k]), (year, k, line)
            entries = _scheduled(year, k)
            assert len(rows[k].split()) == len(entries) == 12
            assert all(d.weekday() < 5 for d in entries)
        notice = fed[min(year-2019, 6)]
        assert int(notice[4:8]) < year
        html = (SOURCES / notice).read_text(encoding="utf8")
        if year < 2025:
            parts = re.findall(r"<p>(\w+) \d+-(?:(\w+) )?(\d+) \(", html)
            days = [(other or first, day) for first, other, day in parts]
        else:
            days = re.findall(r"and Wednesday, (\w+) (\d+)", html.split(f"<p>For {year}:</p>")[1])[:8]
        assert [date(year, months.index(m)+1, int(day)) for m, day in days] == _scheduled(year, 2), year
        print(year, "verified", flush=True)

    # March 2020 emergency decisions and later changes to October 2025 CPI
    # must not backfill the prior year's original calendar.
    x = calendar_features(["2020-03-03", "2020-03-18", "2025-10-15", "2025-10-24", "2023-02-01",
                           "2023-02-01", "2023-01-12"],
                          ["2020-03-02", "2020-03-17", "2025-10-14", "2025-10-23", "2023-01-31T16:00",
                           "2023-02-01", "2022-11-01"])
    np.testing.assert_array_equal(x[:2, 2], [0, 1])
    np.testing.assert_array_equal(x[2:4, 0], [1, 0])
    np.testing.assert_array_equal(x[4:6, 2], [1, 0])
    assert x[-1, 0] == 1  # November and December 2022 were already scheduled.
    assert calendar_features(["2023-01-12"], ["2022-12-29"])[0, 0] == 0


if __name__ == "__main__":
    audit()
