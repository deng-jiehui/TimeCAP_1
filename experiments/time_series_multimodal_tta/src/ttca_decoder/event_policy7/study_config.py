"""Pinned resources and training partitions for the seven-task experiment."""
import csv
import os
import time
from pathlib import Path
import numpy as np
from inputs import ROOT, SOURCE, OUT, WINDOWS, QUESTIONS, SEED, REVISION, LIMIT, read, sha, publish, digest, utc

HERE = Path(__file__).resolve().parent
RUN = ROOT / "timecap_event_policy7_qwen35_9b_h64_b2_r4_tok48_s2022-26"
PAPER = ROOT / "timecap_paper_search7_df5_pc8_h64_b3_tok48_s2022-26"
EARLY = ROOT / "timecap_paper_active7_d64_lr-1e4_bs16_k5_h64_b2_s2022-26"
HIST = ROOT / "timecap_origin7_history1782_zfp_emb06_d64_lr-1e4_bs16_s2022-26"
SPEC = {q["file"]:q for q in read(QUESTIONS)}
SEEDS = (2022,2024,2026)
FITS = {t:read(SOURCE/"value"/(t+".json")) for t in SPEC}
PRE = {r["task"]:r for r in csv.DictReader((SOURCE/"preflight.csv").open(encoding="utf-8-sig"))}
QUALIFIED = [t for t in SPEC if PRE[t]["role"] == "informative"]
TOTAL = {"cal":1067, "paper":1782}
CLOCK = {t:s["calendar"] for t,s in SPEC.items()}


def setup():
    RUN.mkdir(exist_ok=True)
    p=read(SOURCE/"preflight.json")
    assert sha(SOURCE/"preflight.csv")==read(SOURCE/"preflight.json").get("summary",sha(SOURCE/"preflight.csv"))
    assert p["seeds"]==list(SEEDS) and all(p["roles"][t]==r["role"] for t,r in PRE.items())
    assert all(int(r["permutations"])==10000 for r in PRE.values()) and set(PRE)==set(SPEC)
    assert sum(int(p["fit"]) for p in PRE.values())==3194
    assert sum(int(p["n"]) for p in PRE.values())==TOTAL["cal"]
    out=dict(seeds=SEEDS, generation_seed=SEED, revision=REVISION, words=148,
             max_tokens=LIMIT, temperature=0,top_p=1,queries=2,lookback_hours=336,
             block_sizes=[4,8,16],replicates=20000,horizon=64,roles=PRE,eligible=QUALIFIED,
             preflight=sha(SOURCE/"preflight.csv"),questions=sha(QUESTIONS),
             training=3194,pilot=1906,policy=1281,calibration=1067,official=1782,
             paper_f1=[.676,.632,.614,.398,.428,.947,.962],
             paper_auc=[.745,.676,.675,.546,.640,1.,.995])
    return publish(RUN/"config.json",out)


def load_config():
    file=RUN/"config.json"
    assert file.is_file() and read(file)["preflight"]==sha(SOURCE/"preflight.csv")
    assert read(file)["questions"]==sha(QUESTIONS)
    return read(file)


def save_npz(path, **data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            assert set(data)==set(z.files)
            for name,x in data.items():
                np.testing.assert_array_equal(z[name],x)
    else:
        temp=path.with_name(path.name+f".{os.getpid()}.tmp")
        with temp.open("xb") as f:
            np.savez_compressed(f,**data)
            f.flush()
            os.fsync(f.fileno())
        os.link(temp,path)
        temp.unlink()
    return sha(path)


if __name__=="__main__":
    print("Base preflight",setup())
    for t,r in PRE.items():
        print(t, r["kappa"],r["balanced_accuracy"],r["p"],r["role"])
