"""Shared semantic anchor. The separate sparse index reads every word of every eligible article."""
from pathlib import Path
from time import monotonic
import random
import json
import numpy as np
from free_config import OUT,INDEX,TASKS,SEED,SPEC,SOURCE,sha,digest,publish,read,utc,save_npz
from inputs import clean
from events import query
from common import EMB
from inference import hardware
from make_index import load_pool

DEST=OUT/"semantic"
DONE=DEST/"complete.json"
FILE=DEST/"anchors.npz"
LIMIT=448


def verify():
    note=read(DONE)
    assert note["index"]==sha(INDEX) and note["code"]==sha(Path(__file__))
    assert note["data"]==sha(FILE) and note["model"]==EMB.name
    with np.load(FILE,allow_pickle=False) as z:
        assert z["task"].tolist()==list(TASKS)
        assert z["cosine"].shape==(len(TASKS),read(INDEX)["n"])
        return dict(zip(TASKS,z["cosine"],strict=True))


def model(physical):
    # Only physical 0 -> logical 2 or physical 1 -> logical 3 on ustc. hardware checks both.
    card=hardware(physical)
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name(0)!=card["name"]:
        raise RuntimeError("unexpected visible card")
    uid=getattr(torch.cuda.get_device_properties(0),"uuid",None)
    if uid and str(uid).removeprefix("GPU-")!=card["uuid"].removeprefix("GPU-"):
        raise RuntimeError("mismatched physical card")
    print(utc(),"verified before embedding",card,flush=True)
    from transformers import AutoTokenizer,AutoModel
    tokenizer=AutoTokenizer.from_pretrained(EMB,padding_side="left",local_files_only=True)
    encoder=AutoModel.from_pretrained(EMB,dtype=torch.bfloat16,attn_implementation="sdpa",
                                      local_files_only=True).eval().to("cuda:0")
    return tokenizer,encoder,card


def embed(tok,net,items):
    import torch
    res=np.empty((len(items),1024),np.float32)
    enc=tok(items,truncation=True,max_length=LIMIT)["input_ids"]
    order=sorted(range(len(enc)),key=lambda j:-len(enc[j]))
    i=0
    with torch.inference_mode():
        while i<len(order):
            pos=order[i:i+min(128,max(1,8192//len(enc[order[i]])))]
            inputs=tok.pad([dict(input_ids=enc[j]) for j in pos],padding=True,return_tensors="pt")
            h=net(**inputs.to("cuda:0"),use_cache=False).last_hidden_state[:,-1].float()
            res[pos]=torch.nn.functional.normalize(h,dim=1).cpu().numpy()
            i+=len(pos)
    return res


def encode(physical):
    if DONE.exists():
        verify()
        return
    start=monotonic()
    docs,_=load_pool()
    texts={}
    def intern(s):
        return texts.setdefault(clean(s),len(texts))
    qry=[intern(query(SPEC[t]["question"])) for t in TASKS]
    # Preserve chronological ordering. Each vector is independent of all labels and document frequencies.
    keys=[intern(d["title"]+" "+d["body"]) for d in docs]
    mat=np.zeros((len(texts),1024),np.float32)
    src=SOURCE/"public"
    note=read(src/"vectors.json")
    assert note["vectors"]==sha(src/"vectors.npy") and note["model"]==EMB.name
    old=np.load(src/"vectors.npy",mmap_mode="r")
    with (src/"pages/texts.jsonl").open() as f:
        for i,line in enumerate(f):
            key=clean(json.loads(line))
            if key in texts:
                mat[texts[key]]=old[i]
    miss=np.flatnonzero((mat==0).all(1))
    ordered=list(texts)
    print(utc(),"unique",len(texts),"uncached",len(miss),flush=True)
    tok=card=None
    n=0
    for pos in range(0,len(miss),256):
        ix=miss[pos:pos+256]
        items=[ordered[j] for j in ix]
        path=DEST/"shards"/(digest([note["weight"],LIMIT,items])+".npz")
        if not path.exists():
            if tok is None:
                tok,net,card=model(physical)
            save_npz(path,vector=embed(tok,net,items))
            n+=len(ix)
        with np.load(path,allow_pickle=False) as z:
            mat[ix]=z["vector"]
        print(utc(),"vectors",pos+len(ix),"/",len(miss),flush=True)
    np.testing.assert_allclose(np.linalg.norm(mat,axis=1),1.,atol=.001)
    sig=save_npz(FILE,task=TASKS,cosine=mat[qry]@mat[keys].T)
    publish(DONE,dict(data=sig,model=EMB.name,index=sha(INDEX),weights=note["weight"],limit=LIMIT,
                      code=sha(Path(__file__)),device=card,seed=SEED,new=n,old=len(texts)-len(miss),
                      n=len(texts),seconds=monotonic()-start,utc=utc()))
    verify()
