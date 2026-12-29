"""Matched TimeCAP encoders and same-calendar top-five retrieval on a historical replay."""
import argparse
from pathlib import Path
from time import monotonic
import numpy as np
import ground_data as gd
from ground_reader import metadata,publish
from eventllm_numeric import vector
from features import scaled
from eventllm_api import OPTIONS,MODEL
from eventcap_inputs import RUNS

REFERENCE=RUNS/"timecap_ground_deepseek_d32_h16_lr-1e3_bs-64_ep10_s2022-26"
# Keep the projection dimensions and initialization identical in all conditions.
# Disabled inputs are explicit zeros. No feature head enters the retrieval representation directly.
ARMS={"base":("history",False,False),"domain":("history",True,False),
      "external":("history",True,True),"append":("direct",False,False),
      "event":("summary",False,False),"joint":("summary",True,False),
      "joint_ext":("summary",True,True),"no_text":(None,False,False)}
READ={"base":"history","event":"summary","append":"direct"}
ALGO=dict(lr=.001,batch=64,epochs=10)
READERS=["deepseek","qwen"]
PRIMARY=[(m+"_event",m+"_"+b) for m in READERS for b in ("base","domain","external","append")]
PRIMARY+=[(m+"_joint",m+"_domain") for m in READERS]
OTHER=[("event",b) for b in ("base","domain","external","append","no_text")]+[
    ("domain","base"),("external","domain"),("append","base"),("joint","domain"),
    ("joint_ext","external"),("joint","event"),("base","no_text"),("reg_ext","reg"),
    ("event","reg"),("event","reg_ext")]
for m in READERS:
    OTHER.extend([(m+"_"+k,k) for k in ["base","domain","external","event","append","joint","joint_ext"]])
    OTHER.extend([(m+"_"+k,m+"_base") for k in ["domain","external","append","joint"]])
    OTHER.extend([(m+"_event",m+"_fixed_vote"),(m+"_fixed_vote",m+"_base"),
        (m+"_event",m+"_reg"),(m+"_event","reg"),(m+"_event","reg_ext"),
        (m+"_joint_ext",m+"_external"),(m+"_event",m+"_event_own"),
        (m+"_event_own",m+"_base"),(m+"_event_own",m+"_domain_own"),
        (m+"_vote_event",m+"_vote_base"),(m+"_vote_event",m+"_vote_append"),
        (m+"_event",m+"_vote_event"),(m+"_base",m+"_vote_base")])
OTHER.extend([("deepseek_"+k,"qwen_"+k) for k in ["base","domain","event","joint","append",
    "vote_base","vote_event","vote_append","external"]])


def register(out):
    import ground_baseline as gb
    metadata(out/"plan.json",dict(seed=2026,seeds=gd.SEEDS,arms=ARMS,reader=READ,models=READERS,
       encoder=gb.CONFIG,optimizer="AdamW",patch=16,stride=8,train=ALGO,topk=5,
       api=MODEL,generation=OPTIONS,max_tokens=1,primary=PRIMARY,other=OTHER,
       split="60/20/20 replay on ground_data prefix, purge ready >= next input, no official select/test",
       test="score predictions once using only archived historical outcomes after locking all seven",
       model_selection="none; every task retained, null skill diagnostics only",
       weight="grid 0:.1:1 max mean validation macro F1, smallest tie, base weight shared within reader. own sensitivity",
       comparisons="original, domain and external share base retrieval. event, joint and joint_ext share event retrieval",
       blocks="max base residual decorrelation on calibration by domain",bootstrap=5000,
       skill="validation only, fixed-margin permutation, no Harness or selection",
       source={f.name:gd.sha(f) for f in [Path(__file__),gd.HERE/"ground_baseline.py",
          gd.HERE/"ground_data.py",gd.HERE/"ground_score.py",gd.ROOT/"encoder/model.py",
          gd.HERE/"eventcap_inputs.py",gd.HERE/"eventcap_embed.py"]}))


def load(out,ds):
    d=gd.load(ds)
    prev=gd.read(REFERENCE/"base"/ds/"split.json")
    for s in ("tr","cal","hold"):
        assert prev["splits"][s]["ids"]==d.ids[getattr(d,s)].tolist()
    f=out/"texts"/(ds+".json")
    v=out/"vectors"/(ds+".npz")
    info=gd.read(v.with_suffix(".json"))
    assert info["inputs"]==gd.sha(f) and info["arrays"]==gd.sha(v)
    rows=gd.read(f)["rows"][:d.n]
    np.testing.assert_array_equal(d.ids,[r["id"] for r in rows])
    np.testing.assert_array_equal(d.dates,[r["date"] for r in rows])
    assert all(r["strict"] in ["train","calibration","purged"] for r in rows)
    assert all(r["history"]==d.texts[i].strip() if d.valid[i] else "repair_key" in r
               for i,r in enumerate(rows))
    assert (d.y[d.hold]==-1).all()
    assert d.ready[d.tr[-1]]<d.start[d.cal[0]] and d.ready[d.cal[-1]]<d.start[d.hold[0]]
    with np.load(v) as z:
        np.testing.assert_array_equal(z["ids"][:d.n],d.ids)
        vectors={k:z[k][:d.n] for k in READ.values()}
    ext=scaled(np.array([vector(ds,r["evidence"])+[int(bool(r["evidence"]))] for r in rows]),d.tr)
    return d,rows,vectors,ext


def fit(out,ds,args):
    import torch
    import ground_baseline as gb
    from eventllm_numeric import fit as regression
    start=monotonic()
    d,rows,vec,ext=load(out,ds)
    feat=d.card.copy()
    folder=out/"models"/ds
    folder.mkdir(parents=True)
    data=dict(ids=d.ids,dates=d.dates,tr=d.tr,cal=d.cal,hold=d.hold,cal_y=d.y[d.cal],
              train_y=d.y[d.tr],ready=d.ready,start=d.start)
    logs={}
    for arm,(key,card,external) in ARMS.items():
        dest=folder/arm
        dest.mkdir()
        d.emb=vec[key] if key else np.zeros_like(vec["history"])
        d.card=np.column_stack([feat if card else np.zeros_like(feat),ext if external else np.zeros_like(ext)])
        scores,neighbors,stats=[],[],[]
        for seed in gd.SEEDS:
            z,h,log=gb.fit(d,"card",seed,dest,args)
            assert np.isfinite(z).all() and torch.isfinite(h).all()
            scores.append(z[d.qs])
            norm=torch.nn.functional.normalize(h,dim=1)
            sim=norm[d.qs]@norm[d.tr].T
            top=d.tr[torch.argsort(-sim,dim=1,stable=True)[:,:5].cpu().numpy()]
            assert (d.ready[top]<d.start[d.qs,None]).all()
            neighbors.append(top)
            log["weights"]=gd.sha(dest/f"card_seed-{seed}.pt")
            stats.append(log)
        data[arm]=np.stack(scores)
        data["refs_"+arm]=np.stack(neighbors)
        logs[arm]=stats
        print(ds,arm,round(monotonic()-start,1),flush=True)
    for arm,x in (("reg",feat),("reg_ext",np.column_stack([feat,ext]))):
        dest=folder/(arm+"_c0.1_lbfgs200")
        dest.mkdir()
        scores=[]
        logs[arm]=[]
        for seed in gd.SEEDS:
            r=regression(x[np.r_[d.tr,d.qs]],d.y[d.tr],d.k,seed,dest/f"seed-{seed}.pt")
            logits=np.log(np.asarray(r.pop("probs")).clip(1e-30,1))
            r["cal"]=gd.metrics(d.y[d.cal],logits[:len(d.cal)].argmax(1),d.k)
            scores.append(logits)
            logs[arm].append(r)
        data[arm]=np.stack(scores)
    publish(folder/"scores.npz",lambda f:np.savez_compressed(f,**data))
    baseline=data["base"][:,:len(d.cal)]
    pred=torch.tensor(baseline,device=args.device).softmax(2).mean(0).argmax(1).cpu().numpy()
    skill=gd.skill(d.y[d.cal],pred,d.k,2026)
    metadata(folder/"done.json",dict(plan=gd.sha(out/"plan.json"),arrays=gd.sha(folder/"scores.npz"),
        vectors=gd.sha(out/"vectors"/(ds+".npz")),texts=gd.sha(out/"texts"/(ds+".json")),
        train=ALGO,seeds=gd.SEEDS,physical=args.physical_gpu,logical=gd.GPU[args.physical_gpu],
        hardware=torch.cuda.get_device_name(),k=d.k,logs=logs,baseline=skill,
        block=gd.choose_block(d.y[d.cal],pred),seconds=monotonic()-start))
    print(ds,"validation",skill["kappa"],skill["balanced_accuracy"],skill["kappa_permutation_p"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--register",action="store_true")
    p.add_argument("--datasets",nargs="+",choices=gd.DS,default=gd.DS)
    p.add_argument("--physical-gpu",type=int,choices=gd.GPU,default=0)
    for k,v in ALGO.items():
        p.add_argument("--"+k,type=type(v),default=v)
    a=p.parse_args()
    assert all(getattr(a,k)==v for k,v in ALGO.items())
    np.random.seed(2026)
    if a.register:
        register(a.out)
    else:
        import ground_baseline as gb
        a.device=gb.device(a.physical_gpu)
        for ds in a.datasets:
            fit(a.out,ds,a)

