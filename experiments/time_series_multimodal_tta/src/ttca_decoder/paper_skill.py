"""Compute base reader checks on the original validation slice, before running the decoder."""
from pathlib import Path
import argparse
import numpy as np
import ground_data as gd
from guard_decode import majority
from ground_reader import metadata
from eventcap_report import table
from paper_tools_cache import ROOT
GRID=[i/10 for i in range(11)]
PRIMARY=[("adaptive",m) for m in ("original","single","llm","lr","direct_guard","no_events","manual")]
EXTRA=[("adaptive",m) for m in ("domain","encoder","no_llm","stale","no_transfer","reordered",
    "direct","lr_guard","event_only","recal_noevents","base_guard","only_local","only_all","recal_manual",
    "naive","early","no_history","no_baseline_examples","appended","joint_reader")]
EXTRA+=[("original","single"),("original","llm"),("llm","single"),("lr","domain"),
        ("reordered","llm"),("appended","llm"),("joint_reader","llm"),("naive","original"),
        ("manual","no_events"),("base_guard","original"),("no_llm","lr"),("direct_guard","llm"),("adaptive","appended_guard"),("adaptive","joint_guard"),("joint_reader","reordered"),("joint_reader","appended")]

def check(out,branch):
    root=out if branch=="encoder" else out/"bert_run"
    root.mkdir(exist_ok=True)
    rows=[]
    plan={}
    blocks={}
    for ds in gd.DS:
        name=ds+".npz"
        path=root/"votes"/name
        meta=gd.read(path.with_suffix(".json"))
        assert gd.sha(path)==meta["sha256"] and gd.sha(out/branch/name)==meta["source"]
        with np.load(out/branch/name) as z,np.load(path) as a:
            np.testing.assert_array_equal(z["ids"][np.r_[z["val"],z["test"]]],a["ids"])
            y=z["val_y"]
            k=z["logits"].shape[-1]
            # A shared calendar is used for paired resampling. Restore chronological order
            # for diagnostics only, including the original unsorted mortality file.
            order=np.argsort(z["dates"][z["val"]])
            single=a["p3"][:len(y)]
            p4=majority(a["p4"][:,:len(y)],k)
        group=ds.split("_")[0]
        for arm,b in (("single",single),("llm",p4)):
            m=gd.skill(y[order],b[order],k,2026)
            block=int(gd.choose_block(y[order],b[order]))
            ok=bool(m["kappa"]>0 and m["kappa_permutation_p"]<.05)
            rows.append(dict(dataset=ds,base=arm,counts=np.bincount(y,minlength=k).tolist(),
                block=block,eligible=ok,**m))
        blocks[group]=max(blocks.get(group,1),block)
        plan[ds]=dict(eligible=ok,reader=gd.sha(path),encoder=meta["source"],group=group)
    table(root/"skill.csv",rows)
    metadata(root/"protocol.json",dict(tasks=plan,blocks=blocks,grid=GRID,
        primary=PRIMARY,extra=EXTRA,seed=2026,seeds=gd.SEEDS,bootstrap=5000,skill=gd.sha(root/"skill.csv"),
        code=gd.sha(__file__),split="author train/val/test. All test forecasts blind. Validation used once for calibration.",
        original="raw logits + one-hot P4. Maximum mean validation macro F1, ties favor lower language weight.",
        adaptive="P4 vote, training error transfer, 32 local or all. Max validation F1 subject to net corrections > 1 SE. Ties fewer edits then larger margin.",
        negative="No selection. Original weight 0.5. Fixed margin 0.2. Local for weather and US equity, all for Japan and healthcare.",
        controls="Manual, stale, no_events, no_transfer share main scope + margin. Recalibrated arms identified separately.",
        blocked="Time blocks on sorted dates, same dates resampled together per domain. No dates removed.",
        notes="No test outcomes or test-slice selection. No oracle. A single greedy response per distinct payload."))
    print((root/"skill.csv").read_text())

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=ROOT.parent)
    ap.add_argument("--branch",choices=["encoder","bert"],default="encoder")
    args=ap.parse_args()
    check(args.out,args.branch)
