"""A separate supplemental catalogue. No review labels or original test labels."""
from pathlib import Path
import sys
CODE=Path(__file__).resolve().parent
sys.path.insert(1,str(CODE.parent/"event_stream7"))
from stream_config import *
from build_bank import archive
from stream_base import load
from records import CLOCK,dated,card,values,PLACES,check,stamp,readouts,surface
from functools import lru_cache
from collections import defaultdict,Counter
from datetime import datetime,timezone
from scores import table
from collect_bodies import save

RUN=ROOT/"timecap_event_release7_qwen35_9b_h64_b2_tok48_s2022-26"
EXTRA_HOME=ARCHIVE.parent/"release_v1"
CHARTS=EXTRA_HOME/"tables"
RECEIPTS=RUN/"chart_receipts.json"


def weekly_reports():
    return {d["headline"][-10:]:d for d in archive()[0].values() if d["source"]=="FluView"}
