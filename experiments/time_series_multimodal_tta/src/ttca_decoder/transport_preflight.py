"""Read validation labels and the training bank only. Reproduce the base diagnostics first."""
import argparse
from pathlib import Path
from time import monotonic
import numpy as np
from sklearn.metrics import roc_auc_score
import ground_data as gd
from guard_decode import majority
from ground_reader import metadata
from eventcap_report import table
from paper_decode import edit,shared
from paper_tools_cache import ROOT,RUNS
from paper_evidence import load,align

OUT=RUNS/"timecap_transport_k32_s2022-26"
FIN=("finance_sp500","finance_nikkei")
def verified(src,ds):
    root=src/"bert_run"
    protocol=gd.read(root/"protocol.json")
    lock=gd.read(root/"lock.json")
    assert lock["protocol"]==gd.sha(root/"protocol.json") and gd.sha(root/"skill.csv")==protocol["skill"]
    m=protocol["tasks"][ds]
    name=ds+".npz"
    assert m["encoder"]==gd.sha(src/"bert"/name)
    assert m["reader"]==gd.sha(root/"votes"/name)
    assert gd.sha(src/"encoder"/name)==gd.read(src/"protocol.json")["tasks"][ds]["encoder"]
    for ending in (".json",".npz"):
        key="blind/"+ds+ending
        assert lock["files"][key]==gd.sha(root/key)
    prev=gd.read(root/"blind"/(ds+".json"))
    assert prev["memory"]==gd.sha(src/"memory"/name)
    return m,prev


def market(d,s,votes,mem,orig,margin):
    pos=0 if d.ds==FIN[0] else 2
    ix=np.r_[d.tr,d.val]
    raw=d.x[:,-1,pos]
    ret=100*(raw[ix+1]/raw[ix]-1)
    assert np.array_equal(np.digitize(ret,[-1,1]),np.r_[d.train_y,d.val_y])
    assert (s.issued[ix]<=s.cut[ix,None]).all() and (s.cut[ix]<d.dates[ix]).all()
    vix=d.x[:,-1,1]
    vol=np.diff(d.x[:,:,pos],axis=1)/d.x[:,:-1,pos]*100
    train=d.train_y
    ranks=np.array_split(np.argsort(vix[d.tr],kind="stable"),4)
    n=len(d.val)
    q=mem["full_local"][:n]
    v=votes[:,:n]
    prev=edit(shared(q),v,margin)
    tail=train!=1
    strong=(q[:,1]-q[:,[0,2]].max(1)>margin)
    def counts(p):
        return np.bincount(p,minlength=3).tolist()
    result=dict(training=counts(train),validation=counts(d.val_y),checked=len(ix),
        all_sources=int(s.ok[ix].all(1).sum()),vix_quartiles=[counts(train[g]) for g in ranks],
        vix_medians=[float(np.median(vix[g])) for g in [d.tr,d.val]],
        realized_sd=[float(np.median(vol[g].std(1))) for g in [d.tr,d.val]],
        vix_tail_auc=roc_auc_score(tail,vix[d.tr]),
        vix_sign_auc=roc_auc_score(train[tail]==2,vix[d.tr][tail]),
        local_wins=counts(q.argmax(1)),local_mean_tail=float(1-q[:,1].mean()),
        median_neutral_neighbors=float(np.median((train[mem["top"][:n]]==1).sum(1))),
        forced_neutral=int(strong.sum()),forced_tail=int((strong&(d.val_y!=1)).sum()),
        non_neutral=int((v!=1).sum()),overridden=int(((v!=1)&(prev==1)).sum()),
        zero_anchor=bool((s.p[ix]==0).all()),label_transfer_noop=bool(np.array_equal(
            q,mem["no_transfer_local"][:n])),original=gd.metrics(d.val_y,majority(orig,3),3),
        local_guard=gd.metrics(d.val_y,majority(prev,3),3))
    return result


def run(src,out):
    start=monotonic()
    out.mkdir(exist_ok=True,parents=True)
    rows,checks,active=[],{},{}
    for ds in gd.DS:
        info,old=verified(src,ds)
        d=load(src,ds)
        path=ds+".npz"
        n=len(d.val)
        with (np.load(src/"bert_run"/"votes"/path) as r, np.load(src/"bert"/path) as b,
              np.load(src/"memory"/path) as mem):
            order=np.argsort(d.dates[d.val])
            p4=r["p4"][:,:n]
            np.testing.assert_array_equal(d.ids[d.val],r["ids"][:n])
            np.testing.assert_array_equal(d.ids[d.val],mem["ids"][:n])
            weight=old["curves"]["original"]["weight"]
            orig=((1-weight)*b["logits"][:,:n]+weight*np.eye(d.k)[p4]).argmax(2)
            for key,p in (("single",r["p3"][:n]),("original",majority(orig,d.k)),
                          ("llm",majority(p4,d.k))):
                stats=gd.skill(d.val_y[order],p[order],d.k,2026)
                ok=bool(stats["kappa"]>0 and stats["kappa_permutation_p"]<.05)
                rows.append(dict(dataset=ds,base=key,eligible=ok,**stats))
                if key=="llm":
                    assert ok==info["eligible"]
                    active[ds]=ok
                    print(ds,"kappa %.4f BA %.4f p %.5f"%(stats["kappa"],stats["balanced_accuracy"],
                                                        stats["kappa_permutation_p"]),ok,flush=True)
            if ds in FIN:
                checks[ds]=market(d,align(d,src/"agent"),p4,mem,orig,old["t"])
    table(out/"skill.csv",rows)
    metadata(out/"preflight.json",dict(eligible=active,source=gd.sha(src/"bert_run/lock.json"),
        skill=gd.sha(out/"skill.csv"),finance=checks,seconds=monotonic()-start,code=gd.sha(__file__)))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src",type=Path,default=ROOT.parent)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    run(a.src,a.out)
