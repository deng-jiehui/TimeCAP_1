"""Canonical clock audit from the existing lag estimates. The prototype compared seconds and minutes."""
from value_quotelag import (PLACE,READY as RAW,MIN,PROBES,config,read,publish,sha,Path,table,monotonic,
    utc,Counter,SEED,UTC_OFFSET,ZoneInfo,datetime,DAY,H)
import csv

VALID=PLACE/'calendar_check.json'


def corrected(r):
    ts=int(r['ts']);h=int(r['lag'])
    assert h in PROBES
    summer=int(datetime.fromtimestamp(ts,ZoneInfo(UTC_OFFSET)).dst().total_seconds())
    assert (summer>0)==bool(int(r['eu']))
    assert (ts%DAY==20*H)==bool(int(r['us']))
    return {k:v for k,v in r.items()if k!='calendar'}|dict(eu_agrees=int(-summer==h*MIN),
          us_agrees=int(h==-60*int(r['us'])))


def run():
    tic=monotonic()
    x=read(RAW)
    assert x['cfg']==config()
    for k,s in x['files'].items():assert sha(PLACE/(k+'.csv'))==s
    spec=dict(version=sha(Path(__file__)),seed=SEED,derived=sha(RAW),lag_units='minutes')
    f=VALID.with_suffix('.csv')
    if not VALID.exists():
        with (PLACE/'changes.csv').open()as h:data=[corrected(r)for r in csv.DictReader(h)]
        counts=Counter()
        for r in data:
            for j in ('eu_agrees','us_agrees'):counts[j]+=r[j]
            counts['rows']+=1
            counts['earlier']+=int(r['lag'])<0
            counts['later']+=int(r['lag'])>0
        publish(VALID,dict(cfg=spec,table=table(f,data),summary=dict(counts),seconds=monotonic()-tic,utc=utc()))
    d=read(VALID);assert d['cfg']==spec and d['table']==sha(f)
    print(d['summary'])


if __name__=='__main__':run()
