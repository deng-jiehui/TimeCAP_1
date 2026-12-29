"""Three-seed GPU multinomial logistic controls on the same chronological split."""
import argparse
import os
import re
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import numpy as np
import ground_data as gd
from ground_reader import metadata
from features import numeric_cards,scaled
from eventllm_data import N,SIZES,AIR

CONFIG=dict(C=.1,optimizer="LBFGS",lr=1.,max_iter=200,dtype="float64",seeds=gd.SEEDS,
            decision="argmax; no threshold search",scale="standardize on training, clip to +/-12")
NUMERIC="numeric_c0.1_lbfgs200_s2022-26"


def vector(ds,v):
    if ds.startswith("weather"):
        return v["p"]+v["q"] if v else [0]*8
    if not v:
        return [0]*4
    numbers=re.findall(r"[+-]?\d+\.\d{2}",v["text"])
    assert len(numbers)==4
    return list(map(float,numbers))


def dataset(ds,records,out,station):
    cal=np.array([r["i"] for r in records if r["split"]=="cal"])
    hold=np.array([r["i"] for r in records if r["split"]=="hold"])
    ix=np.r_[cal,hold]
    if station:
        import taf_cond_data as t
        d=t.weather(ds,t.END)
        tr=np.arange(N*3//5-2)
        assert tr[-1]+1<cal[0]-1 and cal[-1]+1<hold[0]-1
        x=d["x"]
        full=np.r_[tr,ix]
        event=d["event"][full]
        ids=d["ids"]
        y=t.targets(ds,np.r_[tr,cal])
    else:
        with patch.object(gd,"prefix_label",lambda ds,n:np.full(n,-1,int)):
            d=gd.load(ds)
        n=SIZES.get(ds,N)
        assert len(hold)==n-n*4//5 and d.ready[cal[-1]]<d.start[hold[0]]
        tr=np.flatnonzero(d.ready<d.start[cal[0]])
        assert tr[-1]<cal[0]
        ids,x=d.ids,d.x
        history=gd.read(out/"training_sources.json")["events"]
        recent=gd.read(out/"sources.json")["events"]
        assert not set(history)&set(recent)
        full=np.r_[tr,ix]
        events=[history[ids[i]]["evidence"] for i in tr]+[recent[ids[i]]["evidence"] for i in ix]
        event=np.array([vector(ds,e)+[int(bool(e))] for e in events])
        y=gd.prefix_label(ds,cal[-1]+1)[np.r_[tr,cal]]
    np.testing.assert_array_equal(ids[ix],[r["id"] for r in records])
    cards=np.column_stack(numeric_cards(ds,x[full].astype("float32")))
    assert (y[:len(tr)]>=0).all() and np.isfinite(cards).all() and np.isfinite(event).all()
    assert ix[:len(cal)][y[len(tr):]<0].tolist()==([292] if station and ds=="weather_hs" else [])
    train=np.arange(len(tr))
    hist,ext=scaled(cards,train),scaled(event,train)
    return (dict(numeric=hist,event_only=ext,numeric_event=np.column_stack([hist,ext])),
            y[:len(tr)],y[len(tr):],ids[tr].tolist(),ids[ix].tolist())


def fit(x,y,k,seed,dest):
    import torch
    start=monotonic()
    torch.manual_seed(seed)
    net=torch.nn.Linear(x.shape[1],k,dtype=torch.float64,device="cuda")
    xx=torch.tensor(x,device="cuda",dtype=torch.float64)
    yy=torch.tensor(y,device="cuda",dtype=torch.long)
    opt=torch.optim.LBFGS(net.parameters(),lr=CONFIG["lr"],max_iter=CONFIG["max_iter"],
                          line_search_fn="strong_wolfe",tolerance_change=1e-11)
    def loss():
        opt.zero_grad()
        value=torch.nn.functional.cross_entropy(net(xx[:len(y)]),yy,reduction="sum")
        value=value+net.weight.square().sum()/(2*CONFIG["C"])
        value.backward()
        return value
    opt.step(loss)
    final=float(loss().detach())
    assert np.isfinite(final)
    with dest.open("xb") as f:
        torch.save(net.state_dict(),f)
    with torch.no_grad():
        probs=net(xx[len(y):]).softmax(1).cpu().numpy()
    return dict(seed=seed,loss=final,seconds=monotonic()-start,weights=gd.sha(dest),probs=probs.tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--physical-gpu",type=int,choices=gd.GPU,default=0)
    ap.add_argument("--group",choices=("stations","seven"),required=True)
    args=ap.parse_args()
    start=monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"]=str(gd.GPU[args.physical_gpu])
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    import torch
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    np.random.seed(2026)
    out=args.out
    station=args.group=="stations"
    path=out/(args.group+".json")
    rows=gd.read(path)["rows"]
    results={}
    root=out/NUMERIC/(args.group+"_validcal" if station else args.group)
    root.mkdir(parents=True)
    for ds in (AIR if station else gd.DS):
        records=[r for r in rows if r["ds"]==ds]
        k=records[0]["k"]
        cards,y,cal,tr,ix=dataset(ds,records,out,station)
        assert set(y)==set(range(k))
        ans={}
        for arm,x in cards.items():
            ans[arm]=[]
            for seed in gd.SEEDS:
                r=fit(x,y,k,seed,root/f"{ds}_{arm}_{seed}.pt")
                mask=cal>=0
                r["validation"]=gd.metrics(cal[mask],np.array(r["probs"])[:len(cal)].argmax(1)[mask],k)
                ans[arm].append(r)
        results[ds]=dict(tr=tr,ids=ix,models=ans)
        print(ds,len(y),len(cal),len(ix)-len(cal),round(monotonic()-start,1),flush=True)
    metadata(out/(args.group+"_numeric.json"),dict(inputs=gd.sha(path),params=CONFIG,results=results,
        code=gd.sha(Path(__file__)),physical=args.physical_gpu,logical=gd.GPU[args.physical_gpu],
        gpu=torch.cuda.get_device_name(),seconds=monotonic()-start))


if __name__=="__main__":
    main()

