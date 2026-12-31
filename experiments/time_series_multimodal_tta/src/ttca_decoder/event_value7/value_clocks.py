"""Reconstruct the inherited release clocks using only previously available temperature measurements."""
from value_data import (OUT,ROOT,HERE,SETUP,TASKS,PARTS,DAY,Path,np,table,publish,utc,data,read,sha,
                         prefix,input_path,limits,monotonic,positions)
from value_local import AVIATION
import pandas as pd
import registry

DOC=OUT/'catalogue/timing/check.json'


def inherited(t):
    # The project registry already restricts the fixed background and search cutoff to this clock.
    inventory=registry.meta(t,False)['sources']
    if 'clock'not in inventory:return None
    n=limits(t)[-1]
    x=prefix(input_path(t),'x',n).reshape(n,24,-1)
    z=data(t)
    day=z['dates'].astype('datetime64[h]')
    lag=z['start']-z['times']
    assert set(lag)<={0,DAY}
    assert np.array_equal(z['start'],day.astype('datetime64[s]').astype(np.int64))
    # On issue i+1 the only historical observation used comes from input i.
    grid=day[:,None]-np.arange(24,0,-1).astype('timedelta64[h]')
    dates=grid[:-1,:,None]+np.asarray([-25,-1]).astype('timedelta64[h]')
    latest=dates.max(axis=(1,2))+np.timedelta64(1,'h')
    assert np.all(latest.astype('datetime64[s]').astype(np.int64)<=z['times'][1:]-3600)
    files={}
    residuals=[]
    for port,info in inventory.items():
        if not port.endswith('_surface'):continue
        f=AVIATION/(port+'.csv.gz')
        files[port]=sha(f)
        assert files[port]==info['sha256']
        vals=pd.read_csv(f,usecols=['valid','tmpf'],parse_dates=['valid'])
        vals=vals[vals.valid<pd.Timestamp(latest.max())]
        temp=(pd.to_numeric(vals.tmpf,errors='coerce').values-32.)*5./9.+273.15
        s=pd.Series(temp,index=vals.valid.dt.floor('h')).groupby(level=0).mean()
        anchor=s.reindex(dates.ravel()).to_numpy().reshape(dates.shape)
        valid=np.isfinite(anchor).all(-1)
        e=np.where(valid[...,None],abs(x[:-1,:,2,None]-anchor),0.)
        residuals.append(e.sum(1)/np.maximum(valid.sum(1,keepdims=True),1))
    error=np.median(np.stack(residuals)[:,:,0]-np.stack(residuals)[:,:,1],axis=0)
    state=-np.log(20.)
    odds=[state]
    scheme=inventory['clock']
    for value in error:
        state=state*.5**(1./scheme['half_life'])+np.clip(value,-3.,3.)
        odds.append(state)
    shift=(np.asarray(odds)<=0).astype(int)
    np.testing.assert_array_equal(shift*DAY,lag)
    return dict(files=files,delay=scheme['delay_hours'],decisions=n,
        changes=int((np.diff(shift)!=0).sum()),shift=int(shift.sum()),
        evidence='historical temperature alone, whole hour ends before decision, no outcomes')


def main():
    tic=monotonic()
    config=dict(background=sha(SETUP),source=sha(Path(__file__)),registry=sha(Path(registry.__file__)))
    if DOC.exists():
        assert config==read(DOC)['spec']
        return
    checks={};rows=[]
    for t in TASKS:
        checked=inherited(t)
        if checked:checks[t]=checked
        z=data(t)
        for phase in PARTS:
            ix=positions(t,phase)
            offsets=z['start'][ix]-z['times'][ix]
            if not checked:assert (offsets==0).all()
            rows.append(dict(task=t,part=phase,n=len(ix),as_scheduled=int((offsets==0).sum()),
                           deferred=int((offsets>0).sum()),maximum=int(offsets.max())))
    print(utc(),'clocks',[(k,v['decisions'],v['shift'])for k,v in checks.items()])
    print({part:sum(v['deferred']for v in rows if v['part']==part)for part in PARTS})
    publish(DOC,dict(spec=config,checks=checks,table=table(DOC.with_suffix('.csv'),rows),
            utc=utc(),seconds=monotonic()-tic))


if __name__=='__main__':main()
