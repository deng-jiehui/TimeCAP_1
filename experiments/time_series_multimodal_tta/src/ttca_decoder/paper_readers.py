"""Paired interventions on the original five references and the query evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from time import monotonic,sleep
import numpy as np
import paper_api as api
from paper_local import inputs,iter_messages,PROMPTS
from ground_reader import TASKS,metadata,publish,sha
from paper_tools_cache import ROOT,read


def folder(out,branch,mode):
    return (out if branch=="encoder" or mode in ("joint_reader","reordered") else out/"bert_run")/mode


def jobs(out,ds,branch,mode):
    f=out/branch/(ds+".npz")
    d,q,_=inputs(f)
    src=dict(encoder=sha(f))
    if mode!="votes":
        e=out/"memory"/f.name
        src.update(memory=sha(e))
        assert read(e.with_suffix(".json"))["sha256"]==sha(e)
        with np.load(e) as z:
            np.testing.assert_array_equal(z["ids"],d.ids[q])
            if mode in ("joint_reader","reordered"):
                d.refs=z["top"][None,:,:5]
                assert np.isin(d.refs,d.tr).all()
            if mode in ("appended","joint_reader"):
                # Add the same as-of evidence to the query only. Do not change examples.
                text=d.texts.tolist()
                for j,card in zip(q,z["text"],strict=True):
                    text[j]+="\nExternal evidence available before the target: "+card
                d.texts=np.array(text)
    hashes,payloads=[],{}
    for i,(sys,user) in enumerate(iter_messages(ds,d,q)):
        if mode!="votes" and i<len(q):
            continue
        data=dict(**api.PARAM,messages=[dict(role="system",content=sys),dict(role="user",content=user)])
        key=api.key(data)
        hashes.append(key)
        payloads[key]=data
    return d.ids[q],payloads,np.array(hashes).reshape(-1,len(q)),src


def run(a,client,ds):
    start=monotonic()
    ids,payloads,hashes,src=jobs(a.out,ds,a.branch,a.mode)
    dest=folder(a.out,a.branch,a.mode)
    dest.mkdir(parents=True,exist_ok=True)
    f=dest/(ds+".npz")
    if f.exists():
        with np.load(f) as tmp:
            np.testing.assert_array_equal(tmp["hashes"],hashes)
            np.testing.assert_array_equal(tmp["ids"],ids)
        assert read(f.with_suffix(".json"))["sha256"]==sha(f)
        return
    print(ds,a.mode,len(payloads),flush=True)
    legal=list("ABC" if ds.startswith("finance") else "AB")
    pred={}
    with ThreadPoolExecutor(a.workers) as pool:
        tasks={pool.submit(client.ask,h,data,legal):h for h,data in payloads.items()}
        for job in as_completed(tasks):
            r=job.result()
            if r is not None:
                pred[tasks[job]]=legal.index(r["answer"])
            if len(pred)%500==0 and pred:
                print(ds,len(pred),round(monotonic()-start,1),flush=True)
    assert len(pred)==len(payloads)
    votes=np.array([[pred[h] for h in seq] for seq in hashes])
    result=dict(p3=votes[0],p4=votes[1:]) if a.mode=="votes" else dict(p4=votes)
    if a.mode=="votes" and a.branch=="bert":
        with np.load(a.out/"votes"/f.name) as tmp:
            np.testing.assert_array_equal(tmp["hashes"][0],hashes[0])
            np.testing.assert_array_equal(tmp["p3"],votes[0])
    publish(f,lambda s:np.savez_compressed(s,ids=ids,hashes=hashes,**result))
    metadata(f.with_suffix(".json"),dict(sha256=sha(f),params=api.PARAM,endpoint=api.URL,
        source=src["encoder"],sources=src,mode=a.mode,branch=a.branch,
        code={p.name:sha(p) for p in [Path(__file__),Path(api.__file__),Path(__file__).with_name("paper_local.py"),PROMPTS]},
        n=len(ids),unique=len(pred),seconds=monotonic()-start,workers=a.workers))
    print(ds,"done",round(monotonic()-start,1),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT.parent)
    p.add_argument("--workers",type=int,default=20,choices=range(1,33))
    p.add_argument("--datasets",nargs="+",choices=TASKS,default=TASKS[::-1])
    p.add_argument("--branch",choices=["encoder","bert"],default="encoder")
    p.add_argument("--mode",choices=["votes","reordered","appended","joint_reader"],required=True)
    p.add_argument("--wait",action="store_true")
    a=p.parse_args()
    client=api.Client(a.out/"votes")
    remaining=list(a.datasets)
    deadline=monotonic()+3600
    while remaining:
        for ds in remaining.copy():
            name=ds+".npz"
            if a.wait and (not (a.out/a.branch/name).exists() or
                (a.mode!="votes" and not (a.out/"memory"/(ds+".json")).exists())):
                continue
            run(a,client,ds)
            remaining.remove(ds)
        if remaining:
            if monotonic()>deadline:
                raise RuntimeError("Missing inputs for "+str(remaining))
            sleep(5)
