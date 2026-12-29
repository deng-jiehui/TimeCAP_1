"""Only previously unencoded, exposed text is embedded. Save every small shard."""
import json
from argparse import ArgumentParser
from pathlib import Path
import random
from time import monotonic
import numpy as np
from study_config import RUN, SOURCE, SPEC, SEED, read, publish, sha, digest, save_npz, utc
from inference import hardware
from inputs import clean
from events import query
from wire_vectors import Encoder
from common import EMB


def encode(physical):
    now=monotonic()
    idx=RUN/"index"
    dest=RUN/"features"
    dest.mkdir(exist_ok=True)
    end=dest/"complete.json"
    if end.exists():
        assert sha(dest/"vectors.npz")==read(end)["data"]
        print("verified existing vectors")
        return
    assert read(idx/"complete.json")["files"]["docs.json"]==sha(idx/"docs.json")
    docs=read(idx/"docs.json")
    disc=read(RUN/"discovery.json")["agent"]
    unique={}
    queries=[]
    for t,desc in SPEC.items():
        queries.append([query(desc["question"])]+[query(desc["question"]+" "+s) for s in disc[t]["needs"]])
    def intern(text):
        return unique.setdefault(clean(text),len(unique))
    slots=np.array([intern(d["text"]) for d in docs])
    qix=np.array([[intern(q) for q in s] for s in queries])
    ordered=list(unique)
    embeddings=np.zeros((len(unique),1024),dtype=np.float32)
    existing=SOURCE/"public"
    sig=read(existing/"vectors.json")
    assert sig["vectors"]==sha(existing/"vectors.npy") and sig["model"]==EMB.name
    old=np.load(existing/"vectors.npy",mmap_mode="r")
    with (existing/"pages/texts.jsonl").open() as stream:
        for i,line in enumerate(stream):
            key=clean(json.loads(line))
            if key in unique:
                embeddings[unique[key]]=old[i]
    miss=np.flatnonzero((embeddings==0).all(1))
    print(utc(),"unique",len(unique),"reused",len(unique)-len(miss),"new",len(miss),flush=True)
    hw=hardware(physical)
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==hw["name"]
    uid=getattr(torch.cuda.get_device_properties(0),"uuid",None)
    assert not uid or str(uid).removeprefix("GPU-")==hw["uuid"].removeprefix("GPU-")
    print(utc(),"verified before loading embedding model",hw,flush=True)
    enc=None
    for offset in range(0,len(miss),1024):
        ix=miss[offset:offset+1024]
        section=[ordered[j] for j in ix]
        cache=dest/(digest(section)+".npz")
        if not cache.exists():
            if enc is None:
                enc=Encoder("cuda:0",max_tokens=8192)
            save_npz(cache,values=enc.encode(section))
        with np.load(cache) as z:
            embeddings[ix]=z["values"]
        print(utc(),min(offset+1024,len(miss)),len(miss),flush=True)
    np.testing.assert_allclose(np.linalg.norm(embeddings,axis=1),1.,atol=2e-5)
    saved=save_npz(dest/"vectors.npz",docs=embeddings[slots],questions=embeddings[qix],tasks=list(SPEC))
    publish(end,dict(data=saved,model=EMB.name,weights=sig["weight"],seed=SEED,hardware=hw,
                     cache_hits=len(unique)-len(miss),new=len(miss),documents=len(docs),
                     discovery=sha(RUN/"discovery.json"),index=sha(idx/"complete.json"),
                     utc=utc(),seconds=monotonic()-now,code=sha(Path(__file__))))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--physical",type=int,choices=(0,1),required=True)
    encode(ap.parse_args().physical)
