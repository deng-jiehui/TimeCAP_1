"""Replay only enhanced prompts via the official API, deduplicated across seeds."""
import argparse
import json
import os
from pathlib import Path
import threading
from time import monotonic
import ground_data as gd
from ground_reader import metadata
from eventllm_api import Reader,OPTIONS,digest
from eventcap_reader import build

SOURCE=gd.AREA/"runs_timecap_ttca/timecap_eventcap_d32_lr-1e3_bs-64_ep10_k5_s2022-26_gateway_v4flash"
NAME="timecap_delay_flash_c0.1_h8-32_s2022-26"
OUT=SOURCE.parent/NAME
MODEL="deepseek-flash"
URL="https://api.deepseek.com/chat/completions"


class Official(Reader):
    def __init__(self,out,workers,key):
        self.url=URL
        self.model=MODEL
        self.expected_response=None
        self.key=key
        self.cache=out/"cache"
        self.cache.mkdir(parents=True,exist_ok=True)
        self.workers=workers
        self.tls=threading.local()
        self.stop=threading.Event()


def prompts(ds):
    ps,keys,k=build(SOURCE,ds)
    prev=gd.read(SOURCE/"votes"/(ds+"_deepseek.json"))
    assert prev["hashes"]==[digest(p) for p in ps]
    assert prev["keys"]==list(map(list,keys))
    return [(p,key) for p,key in zip(ps,keys) if key[0]=="event"],k


def validate(p,r,k):
    payload=dict(model=MODEL,messages=[dict(role="user",content=p)],max_tokens=1,
                 thinking=dict(type="disabled"),**OPTIONS)
    assert r["prompt"]==p and r["key"]==digest(json.dumps(payload,sort_keys=True))
    assert r["max_tokens"]==1 and r["text"] in list("ABC"[:k])
    return ord(r["text"])-65


def run(a):
    key=a.key_file.read_text().strip() if a.key_file else os.environ["DEEPSEEK_API_KEY"]
    api=Official(a.out,a.workers,key)
    for ds in a.datasets:
        dest=a.out/(ds+".json")
        if dest.exists():
            continue
        start=monotonic()
        jobs,k=prompts(ds)
        p=jobs[0][0]
        first=api.ask(p,1)
        validate(p,first,k)
        print(ds,first["model"],flush=True)
        api.expected_response=first["model"]
        records=api.many(ds,[p for p,_ in jobs],1)
        pred=[validate(p,r,k) for (p,_),r in zip(jobs,records,strict=True)]
        metadata(dest,dict(keys=[key for _,key in jobs],pred=pred,receipts=[r["key"] for r in records],
            model=MODEL,returned=first["model"],options=OPTIONS,max_tokens=1,endpoint=URL,
            workers=a.workers,seconds=monotonic()-start,code=gd.sha(__file__)))
        print(ds,len(pred),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT/"votes")
    p.add_argument("--key-file",type=Path)
    p.add_argument("--workers",type=int,choices=range(1,33),default=20)
    p.add_argument("--datasets",nargs="+",choices=gd.DS,default=gd.DS)
    run(p.parse_args())
