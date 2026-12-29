"""Scheduled Tokyo cash-equity sessions by *target* date, 2012–2026.

National holidays (weekday MMDD, including observed and special holidays)
come from the Japanese Cabinet Office, 2026-02-02 CSV snapshot
https://www8.cao.go.jp/chosei/shukujitsu/syukujitsu.csv
SHA256 cec37a743c96995cdb9cb52b685c9003634682a9b0e1a640a6b9b96881fe964a

JPX also closes on weekends, January 2–3 and December 31.
https://www.jpx.co.jp/english/corporate/about-jpx/calendar/index.html
Unscheduled halts cannot be known at the prior New York close. In particular
2020-10-01 remains a scheduled session despite the hardware failure.
https://www.jpx.co.jp/english/news/1030/20201001-05.html
"""

import numpy as np


_WEEKDAY_HOLIDAYS = {
    2012: "0102 0109 0320 0430 0503 0504 0716 0917 1008 1123 1224",
    2013: "0101 0114 0211 0320 0429 0503 0506 0715 0916 0923 1014 1104 1223",
    2014: "0101 0113 0211 0321 0429 0505 0506 0721 0915 0923 1013 1103 1124 1223",
    2015: "0101 0112 0211 0429 0504 0505 0506 0720 0921 0922 0923 1012 1103 1123 1223",
    2016: "0101 0111 0211 0321 0429 0503 0504 0505 0718 0811 0919 0922 1010 1103 1123 1223",
    2017: "0102 0109 0320 0503 0504 0505 0717 0811 0918 1009 1103 1123",
    2018: "0101 0108 0212 0321 0430 0503 0504 0716 0917 0924 1008 1123 1224",
    2019: "0101 0114 0211 0321 0429 0430 0501 0502 0503 0506 0715 0812 0916 0923 1014 1022 1104",
    2020: "0101 0113 0211 0224 0320 0429 0504 0505 0506 0723 0724 0810 0921 0922 1103 1123",
    2021: "0101 0111 0211 0223 0429 0503 0504 0505 0722 0723 0809 0920 0923 1103 1123",
    2022: "0110 0211 0223 0321 0429 0503 0504 0505 0718 0811 0919 0923 1010 1103 1123",
    2023: "0102 0109 0223 0321 0503 0504 0505 0717 0811 0918 1009 1103 1123",
    2024: "0101 0108 0212 0223 0320 0429 0503 0506 0715 0812 0916 0923 1014 1104",
    2025: "0101 0113 0211 0224 0320 0429 0505 0506 0721 0811 0915 0923 1013 1103 1124",
    2026: "0101 0112 0211 0223 0320 0429 0504 0505 0506 0720 0811 0921 0922 0923 1012 1103 1123",
}
_TOKYO = np.busdaycalendar(holidays=[
    f"{year}-{md[:2]}-{md[2:]}"
    for year, days in _WEEKDAY_HOLIDAYS.items()
    for md in days.split() + ["0102", "0103", "1231"]
])


def _days(dates: np.ndarray, *, cutoff=False) -> np.ndarray:
    raw = np.asarray(dates)
    days = raw.astype("datetime64[D]")
    if raw.dtype.kind != "M":
        text, iso = raw.astype(str), days.astype(str)
        valid = text == iso
        if cutoff:
            valid = valid | (text == np.char.add(iso, "T16:00"))
        if not np.all(valid):
            raise ValueError("Expected dates in YYYY-MM-DD format")
    # The first US session of 2012 follows the Friday 2011-12-30 close.
    # 2011-12-31 and 2012-01-01 were both weekend days.
    first = np.datetime64("2011-12-30" if cutoff else "2012-01-01")
    if np.any(np.isnat(days) | (days < first)
              | (days >= np.datetime64("2027-01-01"))):
        raise ValueError("Tokyo calendar covers 2012-01-01 through 2026-12-31")
    return days


def tokyo_open(dates: np.ndarray) -> np.ndarray:
    """Return a same-shape boolean array for ISO target dates in Tokyo."""
    return np.is_busday(_days(dates), busdaycal=_TOKYO)


def tokyo_sessions(cutoff: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Count Tokyo sessions after the last NY date through the target date.

    Accept the saved NY cutoff format YYYY-MM-DDT16:00 or plain dates.
    A Tokyo session during a US holiday can change the carried close even
    when Tokyo is closed on the next US trading day.
    """
    start, end = _days(cutoff, cutoff=True), _days(dates)
    if start.shape != end.shape or np.any(start >= end):
        raise ValueError("Expected one earlier cutoff per target date")
    return np.busday_count(start + 1, end + 1, busdaycal=_TOKYO)
