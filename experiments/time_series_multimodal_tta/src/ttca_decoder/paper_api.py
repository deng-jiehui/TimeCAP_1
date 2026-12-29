"""One official DeepSeek classification per unique full prompt, with immutable receipts."""
import argparse
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import monotonic,sleep

import numpy as np
import requests
from ground_reader import TASKS,metadata,publish,sha
from paper_local import inputs,iter_messages,PROMPTS
from paper_tools_cache import ROOT,read
sys.path.insert(0,str(PROMPTS.parent))
from llm_evidence_client import load_env_file
MODEL="deepseek-flash"
URL="https://api.deepseek.com/chat/completions"
PARAM=dict(model=MODEL,temperature=0,top_p=1,seed=2026,max_tokens=1,thinking={"type":"disabled"})

def key(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

class Client:
    def __init__(self,out):
        self.out=out
        self.cache=out/"cache"
        self.cache.mkdir(parents=True,exist_ok=True)
        cfg={}
        load_env_file(Path(__file__).resolve().parents[4]/".env",target=cfg)
        assert cfg["OPENAI_BASE_URL"]+"/chat/completions"==URL and cfg["OPENAI_MODEL"]==MODEL
        self.token=cfg["DEEPSEEK_API_KEY"]
        self.local=threading.local()
        self.stop=threading.Event()

    def ask(self,name,data,legal):
        file=self.cache/(name+".json")
        if file.exists():
            r=read(file)
            assert r["sha256"]==name and r["returned"]==MODEL and r["answer"] in legal
            return r
        if not hasattr(self.local,"s"):
            self.local.s=requests.Session()
            self.local.s.trust_env=False
            self.local.s.headers["Authorization"]="Bearer "+self.token
        start=monotonic()
        for trial in range(7):
            if self.stop.is_set():
                return
            try:
                reply=self.local.s.post(URL,json=data,allow_redirects=False,timeout=(8,60))
                if reply.status_code in (401,402,403,400,404):
                    self.stop.set()
                    raise RuntimeError(f"HTTP {reply.status_code} for {name}")
                reply.raise_for_status()
                value=reply.json()
                assert value["model"]==MODEL
                choice=value["choices"][0]
                answer=(choice["message"]["content"] or "").strip()
                if answer in legal:
                    rec=dict(sha256=name,returned=value["model"],answer=answer,finish=choice["finish_reason"],
                        seconds=monotonic()-start,usage=value.get("usage",{}),attempts=trial+1,
                        timestamp=value["created"],request_id=value["id"])
                    metadata(file,rec)
                    return rec
                raise RuntimeError("Invalid output "+repr(answer)+" for "+name)
            except (requests.RequestException,ValueError,KeyError,IndexError):
                sleep(min(12,2**trial))
        raise RuntimeError("Retry limit "+name)

def jobs(out,ds,refs=None):
    f=out/"encoder"/(ds+".npz")
    d,q,_=inputs(f)
    if refs is not None:
        assert refs.shape==(len(q),5) and np.isin(refs,d.tr).all()
        d.refs=refs[None]
    payloads={}
    hashes=[]
    for i,(system,user) in enumerate(iter_messages(ds,d,q)):
        if refs is not None and i<len(q):
            continue
        payload=dict(**PARAM,messages=[dict(role="system",content=system),dict(role="user",content=user)])
        h=key(payload)
        payloads[h]=payload
        hashes.append(h)
    return d.ids[q],payloads,np.array(hashes).reshape(-1,len(q))

def run(a):
    dest=a.out/a.mode
    api=Client(dest)
    for ds in a.datasets:
        start=monotonic()
        f=dest/(ds+".npz")
        ref_file=a.out/"memory"/(ds+".npz")
        refs=np.load(ref_file)["top"][:,:5] if a.mode=="reordered" else None
        ids,payloads,hashes=jobs(a.out,ds,refs)
        print(ds,"unique",len(payloads),"positions",hashes.size,flush=True)
        if f.exists():
            with np.load(f) as z:
                np.testing.assert_array_equal(z["hashes"],hashes)
                np.testing.assert_array_equal(z["ids"],ids)
            assert read(f.with_suffix(".json"))["sha256"]==sha(f)
            continue
        if a.dry_run:
            continue
        legal=list("ABC" if ds.startswith("finance") else "AB")
        pred={}
        with ThreadPoolExecutor(a.workers) as pool:
            tasks={pool.submit(api.ask,h,data,legal):h for h,data in payloads.items()}
            for job in as_completed(tasks):
                r=job.result()
                if r is None:
                    continue
                pred[tasks[job]]=legal.index(r["answer"])
                if len(pred)%100==0 or len(pred)==1:
                    print(ds,len(pred),round(monotonic()-start,1),flush=True)
        assert len(pred)==len(payloads)
        votes=np.array([[pred[h] for h in seq] for seq in hashes])
        result=dict(p3=votes[0],p4=votes[1:]) if refs is None else dict(p4=votes)
        publish(f,lambda s:np.savez_compressed(s,ids=ids,hashes=hashes,**result))
        metadata(f.with_suffix(".json"),dict(sha256=sha(f),params=PARAM,endpoint=URL,
            source=sha(a.out/"encoder"/f.name),mode=a.mode,refs=sha(ref_file) if refs is not None else None,
            code={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name("paper_local.py"),PROMPTS]},
            n=len(ids),unique=len(pred),seconds=monotonic()-start,workers=a.workers))
        print(ds,"done",round(monotonic()-start,1),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT.parent)
    p.add_argument("--workers",type=int,default=24,choices=range(1,33))
    p.add_argument("--datasets",nargs="+",choices=TASKS,default=TASKS[::-1])
    p.add_argument("--mode",choices=["votes","reordered"],default="votes")
    p.add_argument("--dry-run",action="store_true")
    run(p.parse_args())
