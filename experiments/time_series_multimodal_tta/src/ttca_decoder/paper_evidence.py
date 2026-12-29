"""Join only eligible, dated observations. Trace the issue and cutoff of every agent query."""
from pathlib import Path
from types import SimpleNamespace
import pickle
import numpy as np
import pandas as pd

import ground_data as gd
from paper_tools_cache import read
from ground_reader import sha


def sources(root,ds):
    folder=root/ds
    p=folder/"plan.json"
    plan=read(p)
    assert plan["dataset"]==ds
    if root.name=="agent":
        assert plan["model"]=="deepseek-flash"
        for j,h in enumerate(plan["messages_sha"]):
            assert sha(folder/f"round{j}.json")==h
    data=[]
    for j in plan["keep"]:
        path=folder/f"series_{j}.csv"
        rec=read(path.with_suffix(".json"))
        assert rec["sha256"]==sha(path) and rec["plan"]==sha(p)
        assert rec["request"]==plan["calls"][j]["request"] and plan["calls"][j]["ok"]
        frame=pd.read_csv(path,keep_default_na=False)
        assert len(frame)==rec["rows"] and frame.valid.sum()==rec["valid"]
        data.append((rec["request"],frame[frame.valid]))
    return data


def weather(d,src):
    blocks={}
    airports=set()
    for r,frame in src:
        airports.add(r["code"])
        f=frame.set_index("date").reindex(d.dates)
        ok=f.valid.fillna(False).to_numpy(bool)
        ts=f.issued.fillna("").to_numpy(str)
        assert np.all(ts[ok]<d.dates[ok])
        if r["tool"]=="mos":
            m=f[["p1","p2","p3","p4","q1","q2","q3","q4"]].astype(float).fillna(0).to_numpy()
            blocks[r["cycle"]]=(m,ok,ts)
        else:
            assert r["tool"]=="taf"
            t=f[["max_rain","frac_rain"]].astype(float).fillna(0).to_numpy()
            assert np.all(ts[ok].astype("datetime64[m]")+np.timedelta64(10,"m")
                          <=d.dates[ok].astype("datetime64[m]"))
            blocks["taf"]=(t,ok,ts)
    assert len(airports)==1
    m,early,ts0=blocks[12]
    late,valid,ts1=blocks[18]
    flags,taf,ts2=blocks["taf"]
    now=np.where(valid[:,None],late,m)
    def reduce(z):
        return np.c_[z[:,:4].max(1),z[:,:4].mean(1),z[:,4:].max(1)]
    e=np.c_[reduce(m),reduce(now),flags]
    receipts=np.c_[ts0,ts1,ts2]
    avail=np.c_[early,valid,taf]
    text=[]
    for j,(row,yes) in enumerate(zip(now,valid|early)):
        sentence=f"{next(iter(airports))} prior-day numerical forecast. "
        if yes:
            sentence+=f"Rain probabilities (%) in successive 6-hour slots: {row[:4].astype(int).tolist()}. "
            sentence+=f"Maximum precipitation amount category (0 to 6): {int(e[j,5])}. "
        else:
            sentence+="Numerical guidance missing. "
        if taf[j]:
            sentence+=f"Airport bulletin mentions rain: {bool(flags[j,0])}, fraction of day: {flags[j,1]:.2f}."
        else:
            sentence+="Airport bulletin unavailable."
        text.append(sentence)
    return e,np.zeros(len(e)),avail,receipts,d.dates,np.array(text)


def finance(d,src):
    with (gd.ROOT/"dataset/finance/time_series.pkl").open("rb") as f:
        raw=pickle.load(f)
    dates=np.array([str(t)[:10] for t in raw[:,0]])
    assert np.array_equal(d.dates,dates[20:20+len(d.dates)])
    prev,now=[dates[j:j+len(d.ids)] for j in (18,19)]
    assert np.all(now<d.dates)
    asset=2 if d.ds.endswith("nikkei") else 0
    local=100*(d.x[:,-1,asset]/d.x[:,-2,asset]-1)
    returns,stamps,ok,roles,codes=[],[],[],[],[]
    for r,frame in src:
        a,b=[frame.set_index("date").reindex(ix) for ix in [prev,now]]
        good=(a.valid.fillna(False)&b.valid.fillna(False).to_numpy()).to_numpy(bool)
        close=b.close.to_numpy(float)/a.close.to_numpy(float)
        ts=b.issued.fillna("").to_numpy(str)
        assert np.all(ts[good]<=np.char.add(now[good],"T16:00"))
        returns.append(np.where(good,100*(close-1),0))
        stamps.append(np.where(good,ts,""))
        ok.append(good)
        roles.append(r["role"])
        codes.append(r["code"])
    avail=np.stack(ok,1)
    all_ok=avail.all(1)
    rawret=np.stack(returns,1)
    if asset==2:
        currency=returns[roles.index("currency")]
        moves=[v if tag=="hedged" else 100*((100+v)/(100+currency)-1)
               for tag,v in zip(roles,returns) if tag in ("hedged","unhedged")]
        pivot=np.where(all_ok,np.mean(moves,0)-local,0.)
    else:
        pivot=np.zeros(len(local))
    events=np.c_[pivot,rawret,rawret-local[:,None]]
    events[~all_ok]=0
    text=[]
    for j,r in enumerate(rawret):
        s="US ETF returns at last observed NY close: "+", ".join(
            f"{code} {v:+.2f}%" for code,v in zip(codes,r))+"."
        if asset==2:
            s+=f" Japan equity proxy move after subtracting the observed Nikkei move: {pivot[j]:+.2f} percentage points."
        text.append(s if all_ok[j] else "Incomplete market data.")
    return events,pivot,avail,np.stack(stamps,1),np.char.add(now,"T16:00"),np.array(text)


def health(d,src):
    [(query,frame)]=src
    assert query["tool"]=="ili"
    f=frame.sort_values(["epiweek","issued"]).drop_duplicates("epiweek")
    vals,stamps,text=[],[],[]
    for t in d.dates:
        past=f[f.issued<t].tail(4)
        assert len(past)==4
        a=past.wili.astype(float).to_numpy()
        v=past.ili.astype(float).to_numpy()
        stamps.append(past.issued.max())
        vals.append([*a,v[-1],v[-1]-v[-2],v[-1]-v[0]])
        text.append("Public US outpatient influenza-like illness percentages in four prior reports: "+
                    ", ".join(f"{item:.2f}%" for item in a)+". This is a separate proxy, not the target measure.")
    assert np.all(np.array(stamps)<d.dates)
    threshold=6.26 if d.ds.endswith("positive") else 7.84
    pivot=d.x[:,-1,3]-threshold
    return np.array(vals),pivot,np.ones((len(vals),1),bool),np.array(stamps)[:,None],d.dates,np.array(text)


def history(d):
    x=d.x
    past=x[:,-1]
    tr=d.tr
    if d.group=="weather":
        compact=np.c_[past[:,0],x[:,-6:,0].mean(1),past[:,1]-x[:,-6,1],past[:,2]]
        actual=d.train_y.astype(float)
    elif d.group=="finance":
        index=0 if d.ds.endswith("500") else 2
        r=100*(x[:,1:]/x[:,:-1]-1)
        hist=r[:,:,index]
        compact=np.c_[r[:,-1,[0,1,2,3,7]],past[:,1],hist[:,-5:].std(1),hist.std(1)]
        actual=100*(past[tr+1,index]/past[tr,index]-1)
        np.testing.assert_array_equal(np.digitize(actual,[-1,1]),d.train_y)
    else:
        threshold=6.26 if d.ds.endswith("positive") else 7.84
        gap=past[:,3]-threshold
        compact=np.c_[gap,past[:,3]-x[:,-2,3],past[:,3]-x[:,-4,3],np.sign(gap)]
        actual=past[tr+1,3]-threshold
        np.testing.assert_array_equal(actual>0,d.train_y)
    return gd.scaled(compact,tr),actual


def load(out,ds):
    with np.load(out/"encoder"/(ds+".npz")) as a:
        fields={k:a[k] for k in ["ids","tr","val","test","train_y","val_y","dates","x"]}
    d=SimpleNamespace(ds=ds,group=ds.split("_")[0],**fields)
    d.x=d.x.astype(float)
    d.k=3 if d.group=="finance" else 2
    d.q=np.r_[d.val,d.test]
    d.compact,d.actual=history(d)
    return d

def align(d,source):
    tool=dict(finance=finance,weather=weather,healthcare=health)[d.group]
    e,p,ok,ts,cut,text=tool(d,sources(source,d.ds))
    assert np.isfinite(e).all() and np.isfinite(p).all() and np.array_equal(ts!="",ok)
    return SimpleNamespace(events=e,p=p,ok=ok,issued=ts,cut=cut,text=text)
