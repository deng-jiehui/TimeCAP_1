"""Join the prior blind inputs by exact ID and date. No forecast may use a later window."""
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import ground_data as gd
from bias_pre import SRC,T,F,FIN,archive,ba
from bias_calendar import tokyo_sessions
from paper_evidence import history
from transport_freeze import read_inputs
from bias_state import EXISTING
from ground_reader import metadata
from eventcap_report import table
from paper_memory import bank


def transfer():
    import bias_transfer as alt
    ds=FIN[1]
    path=alt.OUT/"inputs"/(ds+".npz")
    assert gd.sha(path)==gd.read(path.with_suffix(".json"))["sha256"]
    with np.load(path) as z:
        a,b=alt.A,alt.B
        y=alt.outcomes(alt.OUT,ds,"trainval")
        d=SimpleNamespace(ds=ds,k=3,group="finance",x=z["x"],ids=z["ids"],dates=z["dates"],
            tr=np.arange(a),val=np.arange(a,b),test=np.arange(b,len(z["x"])),
            q=np.arange(a,len(z["x"])),train_y=y[:a],val_y=y[a:])
        s=SimpleNamespace(events=z["events"],p=z["pivot"],issued=z["issued"],cut=z["cutoff"],ok=z["issued"]!="")
    d.compact,d.actual=history(d)
    return d,s


def transfer_skill(out,dev):
    d,s=transfer()
    d.q=d.val[:len(d.val)//2]
    v=bank(d,s,"full",dev)
    a=gd.skill(d.val_y[:len(d.q)],v["pooled"].argmax(1),3,2026)
    ok=bool(a["kappa"]>0 and a["kappa_permutation_p"]<.05)
    print("1308.T skill",a,ok,flush=True)
    rows=[dict(dataset="1308.T",base="no_llm",eligible=ok,**a)]
    table(out/"transfer_skill.csv",rows)


def previous(ds,root,period):
    name=ds+".npz"
    lock=gd.read(root/"lock.json")
    assert gd.sha(root/"protocol.json")==lock["protocol"]
    folder=root/"blind"/period if root==T else root/"blind"
    def checked(name):
        path=folder/name
        digest=lock["files"][str(path.relative_to(root))] if root==T else lock["predictions"][name]
        assert gd.sha(path)==digest
        return np.load(path)
    with checked(name) as z,checked(ds+"_trace.npz") as t:
        ids,dates=t["ids"],t["dates"]
        if root==T:
            np.testing.assert_array_equal(z["ids"],ids)
            np.testing.assert_array_equal(z["dates"],dates)
        take=list(EXISTING)+["lr","domain","transport","no_llm"]
        return ids,dates,{k:z[k] for k in take}


def full(ds,device):
    d,s,rule,old=read_inputs(SRC,ds,device)
    ids,dates,p=previous(ds,T,"author")
    np.testing.assert_array_equal(d.ids[d.test],ids)
    np.testing.assert_array_equal(d.dates[d.test],dates)
    n=len(d.val)
    for key in old:
        np.testing.assert_array_equal(p[key],old[key][:,n:])
    if ds not in FIN:
        return d,s,dict(author=d.test),p
    pieces=[dict(ids=d.ids,dates=d.dates,x=d.x,events=s.events,pivot=s.p,cutoff=s.cut,issued=s.issued,
                 period=np.array(["author"]*len(d.ids)))]
    preds=[p]
    for folder,root,name in [(T/"later",T,"later"),(F/"inputs",F,"extra")]:
        path=folder/(ds+".npz")
        assert gd.sha(path)==gd.read(path.with_suffix(".json"))["sha256"]
        ids,dates,pred=previous(ds,root,name)
        with np.load(path) as z:
            np.testing.assert_array_equal(ids,z["ids"])
            np.testing.assert_array_equal(dates,z["dates"])
            obj=dict(z)
            if root==T:
                obj["period"]=np.array(["later"]*len(ids))
            pieces.append(obj)
        preds.append(pred)
    order=np.argsort(np.concatenate([obj["dates"] for obj in pieces]))
    z={k:np.concatenate([obj[k] for obj in pieces])[order] for k in pieces[0]}
    np.testing.assert_array_equal(order[:len(d.x)],np.arange(len(d.x)))
    h=SimpleNamespace(**{**vars(d),"ids":z["ids"],"x":z["x"],"dates":z["dates"],"q":np.arange(len(d.tr),len(order))})
    assert h.q[-1]==len(h.x)-1 and np.array_equal(h.q,np.arange(len(d.tr),len(order)))
    h.compact,h.actual=history(h)
    np.testing.assert_array_equal(d.actual,h.actual)
    v=SimpleNamespace(events=z["events"],p=z["pivot"],cut=z["cutoff"],issued=z["issued"],ok=z["issued"]!="")
    visits={"author":d.test,**{k:np.flatnonzero(z["period"]==k) for k in ["gap","later","future"]}}
    indices=order[d.test[0]:]-d.test[0]
    saved={k:np.concatenate([r[k] for r in preds],axis=1)[:,indices] for k in preds[0]}
    np.testing.assert_array_equal(np.concatenate(list(visits.values())),h.q[n:])
    assert len(set(h.ids))==len(h.ids)
    return h,v,visits,saved

