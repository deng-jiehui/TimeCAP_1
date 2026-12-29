"""One registered model, diagnostics and controls. Only validation outcomes are accessible."""
import argparse
from pathlib import Path
from time import monotonic
import json
import numpy as np
import torch
import ground_baseline as gb
import ground_data as gd
from ground_reader import metadata,publish
from eventcap_report import table
import bias_archive as ba
import bias_transfer as alt
from bias_pre import U,T,F,FIN,archive
from bias_data import full,transfer,transfer_skill
from bias_state import METHODS,EXISTING,DF,LAGS,STEPS
from bias_train import solve
from eventllm_numeric import CONFIG

NAMES={**METHODS,**EXISTING}
PRIMARY=["instant_flat","no_llm","us_flat","lr"]
REPLAY=("author","gap","later","future")
CODE="""bias_pre bias_calendar bias_archive bias_transfer bias_data bias_state bias_train bias_freeze
ground_data ground_baseline paper_memory eventllm_numeric paper_evidence transport_freeze transport_bank
transport_preflight transport_later transport_forward ground_score bias_diagnostic""".split()

def plan(out):
    audit=gd.read(out/"audit.json")
    assert audit["code"]==gd.sha(gd.HERE/"bias_pre.py")
    assert all(gd.sha(out/n)==h for n,h in audit["files"].items())
    assert audit["archive"]=={FIN[0]:False,FIN[1]:True}
    sources={str(p.relative_to(U.parent)):gd.sha(p) for p in [T/"lock.json",F/"lock.json",
        *[root/"inputs"/(ds+".npz") for root in (ba.OUT,alt.OUT) for ds in (FIN if root==ba.OUT else FIN[1:])]]}
    return json.loads(json.dumps(dict(code={k:gd.sha(gd.HERE/(k+".py")) for k in CODE},
        skill=gd.sha(out/"audit.json"),other=gd.sha(out/"transfer_skill.csv"),methods=NAMES,primary=PRIMARY,
        blocks=gd.read(T/"protocol.json")["blocks"],reps=5000,seed=2026,seeds=gd.SEEDS,
        sources=sources,head="flat",bank=32,optimizer=CONFIG,df=DF,lags=LAGS,steps=STEPS,
        selection="Nikkei calibration first half only. Flat selected over daily VIX from two calibration prefixes. No further changes.",
        primary_sample="2017-08-08..2018-12-31 Nikkei only. SP500 is a negative control everywhere.",
        claim="Main effect: F1 vs refitted one-day and prior cases; report intervals, McNemar and direction. No universal superiority unless beating matched lag and logit controls.",
        diagnostic="1308.T same market transfer and one Tokyo session only. Old periods are known replays. Report later 689 together and separately, plus original 7 and sensitivity excluding mortality and SP.",
        costs="Only unlabeled first half validation posteriors. No access to evaluation prevalence. No calendar changes outside finance.",
        setup="Same evidence, no new language calls. All nonfinance outputs unchanged from case branch. No fallback in any new method.")))


def validation(d,pred,scope):
    n=len(d.val)
    rows=[]
    for arm,p in pred.items():
        for part,idx in [("cal",slice(None,n//2)),("select",slice(n//2,n))]:
            for seed,v in zip(gd.SEEDS,p,strict=True):
                stats=gd.metrics(d.val_y[idx],v[:n][idx],3)
                rows.append(dict(scope=scope,dataset=d.ds,part=part,arm=arm,seed=seed,**stats))
    return rows


def freeze(out,physical):
    tick=monotonic()
    dev=gb.device(physical)
    torch.manual_seed(2026)
    np.random.seed(2026)
    if not (out/"transfer_skill.csv").exists():
        transfer_skill(out,dev)
    config=plan(out)
    if not (out/"protocol.json").exists():
        metadata(out/"protocol.json",config)
    assert config==gd.read(out/"protocol.json")
    print("locked",gd.sha(out/"protocol.json"),flush=True)
    logs=[]
    for scope,members in [("archive",FIN),("original",gd.DS),("transfer",FIN[1:])]:
        for ds in members:
            start=monotonic()
            if scope=="original":
                d,s,periods,old=full(ds,dev)
            else:
                d,s=archive(ds) if scope=="archive" else transfer()
                periods,old={scope:d.test},None
            if ds in FIN:
                path=out/"models"/scope/ds/"lags-12_df-5_c0.1_iter-200"
                pred,trace=solve(d,s,dev,path,old)
                logs.extend(validation(d,pred,scope))
                pred={k:p[:,len(d.val):] for k,p in pred.items()}
                trace={k:v[:,len(d.val):] for k,v in trace.items()}
            else:
                pred={key:old["no_llm"] for key in METHODS}
                for key in ("domain","lr","transport"):
                    pred[key]=old[key]
                trace={}
            if old is not None:
                pred.update({k:old[k] for k in EXISTING})
            for key,idx in periods.items():
                jj=idx-d.test[0]
                folder=out/"blind"/key
                folder.mkdir(parents=True,exist_ok=True)
                data={k:v[:,jj] for k,v in pred.items()}
                assert all(v.shape==(3,len(idx)) and np.isin(v,np.arange(d.k)).all() for v in data.values())
                data.update(ids=d.ids[idx],dates=d.dates[idx])
                data.update({"trace_"+k:v[:,jj] for k,v in trace.items()})
                publish(folder/(ds+".npz"),lambda f:np.savez_compressed(f,**data))
            print(scope,ds,"sealed",sum(map(len,periods.values())),round(monotonic()-start,2),flush=True)
    table(out/"validation.csv",logs)
    metadata(out/"lock.json",dict(protocol=gd.sha(out/"protocol.json"),validation=gd.sha(out/"validation.csv"),
        files={str(f.relative_to(out)):gd.sha(f) for base in ("blind","models")
               for f in sorted((out/base).rglob("*")) if f.is_file()},
        physical=physical,logical=gd.GPU[physical],gpu=torch.cuda.get_device_name(),seconds=monotonic()-tick))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--physical",type=int,required=True,choices=list(gd.GPU))
    p.add_argument("--out",type=Path,default=U)
    a=p.parse_args()
    freeze(a.out,a.physical)
