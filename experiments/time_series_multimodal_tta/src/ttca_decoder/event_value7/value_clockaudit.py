"""Diagnostic only. Matched observed-weather verification on expired training days; no import into the predictor."""
from value_data import (np,SETUP,TASKS,OUT,DAY,data,sha,Path,read,table,publish,limits,
    utc,training,SEED,monotonic)
from value_local import AVIATION,AIR
import pandas as pd

ROOT=OUT/'discovery/arrival/audit'
OFFSETS=(-24,-12,-6,0,6,12,24)
HOUR=3600


def observations(f,before):
    frame=pd.read_csv(f,usecols=['valid','wxcodes'],parse_dates=['valid'])
    subset=frame[frame.valid<pd.Timestamp(int(before),unit='s')]
    assert pd.Timestamp(int(before),unit='s')>subset.valid.max()
    wet=subset.wxcodes.fillna('').str.contains('RA',regex=False).astype(float)
    return wet.groupby(subset.valid.dt.floor('h')).max()


def compare(y,clock,delay,events,end):
    mature=(clock+max(OFFSETS)*HOUR+DAY<end)
    idx=np.flatnonzero(mature)
    times=clock[idx]
    assert np.all(times%HOUR==0)
    labels=y[idx]
    grids=[]
    for shift in OFFSETS:
        grid=times[:,None]//HOUR+shift+np.arange(24)
        grids.append(events.reindex(grid.astype('datetime64[h]').ravel()).values.reshape(grid.shape))
    a=np.stack(grids,1)
    # Use the intersection of covered examples across windows. No missing hour becomes a rain observation.
    complete=(np.isfinite(a).sum(2)>=20).all(1)
    rows=[]
    for gap in np.unique(delay[idx]):
        pos=complete&(delay[idx]==gap)
        if pos.sum()<24 or len(np.unique(labels[pos]))<2:continue
        for j,start in enumerate(OFFSETS):
            x=np.nanmax(a[pos,j],axis=1)
            if np.ptp(x)<1:continue
            rows.append(dict(gap=int(gap//HOUR),after=start,n=int(pos.sum()),
                correlation=float(np.corrcoef(x,labels[pos])[0,1]),cooccurrence=int(np.sum((x==1)&(labels[pos]==1))),
                agreement=float(np.mean(x==labels[pos])),rain=int(x.sum()),target=int(labels[pos].sum()),
                excluded=int(np.sum((~complete)&(delay[idx]==gap)))))
    return rows


def run():
    start=monotonic()
    p=ROOT/'weather.json'
    cfg=dict(software=sha(Path(__file__)),input=sha(SETUP),seed=SEED,overlap=list(OFFSETS))
    if p.is_file():
        assert read(p)['cfg']==cfg and read(p)['rows']==sha(p.with_suffix('.csv'))
        return
    assert not (OUT/'frozen.json').exists()
    records=[];used={}
    for t in TASKS:
        if t not in AIR:continue
        u=data(t);a=limits(t)[0]
        h=u['times'][:a];delay=u['start'][:a]-h
        cutoff=int(u['times'][a]);y=training(t)[:a]
        for port in AIR[t]:
            f=AVIATION/(port+'_surface.csv.gz')
            if not f.is_file():continue
            used[port]=sha(f)
            assert used[port]==read(AVIATION/(port+'_surface.json'))['sha256']
            for item in compare(y,h,delay,observations(f,cutoff),cutoff):
                records.append(dict(task=t,station=port,cutoff=cutoff,**item))
    report=pd.DataFrame(records)
    print(report.groupby(['task','gap','after']).correlation.mean().unstack(-1).round(3))
    publish(p,dict(cfg=cfg,observation=used,rows=table(p.with_suffix('.csv'),records),
              utc=utc(),seconds=monotonic()-start,usage='expired fit-only quality diagnostic'))


if __name__=='__main__':run()
