"""Reuse the same rate-limited timestamp, checksum and georeference checks for later times."""
from windows_release import *
from unittest.mock import patch
import radar_fetch,observed

RECORDS=RUN/"radar_receipts.json"
STORE=EXTRA_HOME/"n0r"


def times():
    values=[clock(t)["times"].tolist() for t in TASKS if PLACES[t]]
    assert values and all(v==values[0] for v in values)
    return values[0]


def radar():
    assert read(RECORDS)["n"]==len(times())*2
    with patch.object(observed,"FOLDER",STORE):
        for i,cut in enumerate(times()):
            records=observed.extract(cut)
            for t in TASKS:
                if PLACES[t] in records:yield t,i,records[PLACES[t]]


if __name__=="__main__":
    with patch.multiple(radar_fetch,times=times,FOLDER=STORE,RECEIPT=RECORDS):
        radar_fetch.run()
