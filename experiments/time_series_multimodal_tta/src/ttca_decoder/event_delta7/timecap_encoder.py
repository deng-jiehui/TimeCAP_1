"""Retrain the published encoder strictly inside each original training sequence.

The symbols tr/val/test below are required by paper_bert.fit. Its 'test' positions
are the historical calibration origins, for which no labels are loaded here.
"""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace as NS
from time import monotonic
from zipfile import ZipFile
import numpy as np
from delta_config import (OUT,PLAN,WINDOWS,PRE,SEEDS,SPEC,TASKS,split,check,receipt,sha,read,publish,
                          save_npz,digest,seal,checkpoint,utc)
from inference import hardware
from audit_fit import prefix

HP=dict(lr=1.e-4,epochs=100,patience=5,batch=16,clip=4.,dynamic_padding=True)
DEST=OUT/"comparator/d64_lr-1e4_bs16_ep100_pat5_k5_s2022-26"


def data(t):
    src=WINDOWS/"encoder"/(t+".npz")
    pre=read(WINDOWS/"preflight.json")["tasks"][t]
    assert sha(src)==pre["sha256"]
    _,b,n=split(t)
    stop=n+1+int(PRE[t]["n"])
    assert stop==4*int(pre["n_train"])//5
    with ZipFile(src) as f,f.open("x.npy") as f0:
        assert np.lib.format.read_magic(f0)==(1,0)
        shape=np.lib.format.read_array_header_1_0(f0)[0][1:]
    ids=prefix(src,"ids",stop).ravel()
    texts=prefix(src,"texts",stop).ravel()
    x=prefix(src,"x",stop).copy().reshape(stop,*shape)
    y=prefix(src,"train_y",n).ravel().astype(int)
    tr=np.arange(b-1)
    val=np.arange(b,n)
    queries=np.arange(n+1,stop)
    assert np.isfinite(x).all() and len(set(ids))==stop
    with receipt("cal",t) as z:
        np.testing.assert_array_equal(ids[queries],z["ids"])
        np.testing.assert_array_equal(texts[queries],z["summary"])
    with receipt("policy",t) as z:
        np.testing.assert_array_equal(ids[val],z["ids"][-len(val):])
    return NS(ids=ids,texts=texts,x=x,train_y=y[tr],val_y=y[val],tr=tr,val=val,test=queries)


def device(card):
    d=hardware(card)
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_name(0)==d["name"]
    u=getattr(torch.cuda.get_device_properties(0),"uuid",None)
    assert not u or str(u).removeprefix("GPU-")==d["uuid"].removeprefix("GPU-")
    print(utc(),"verified before load",d,flush=True)
    return torch.device("cuda:0"),d


def prepare(d,tok,dev):
    import torch
    a=tok(d.texts.tolist(),padding=True,truncation=False,return_tensors="pt")
    d.length=a.attention_mask.sum(1).numpy()
    assert d.length.max()<=512
    d.tokens={k:a[k].to(dev) for k in ("input_ids","attention_mask")}
    d.x=torch.as_tensor(d.x,device=dev,dtype=torch.float32)
    d.y=torch.as_tensor(d.train_y,device=dev,dtype=torch.long)


def recover(d,cfg,dev,path,params,seed):
    """If a checkpoint was written just before interruption, only extract its neighbors."""
    import torch
    import torch.nn.functional as F
    import paper_bert as pb
    start=monotonic()
    model=pb.gb.Model(cfg,dev,patch_len=16,stride=8).float().to(dev)
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    z,h=pb.representations(model,d,np.arange(len(d.ids)),params)
    h=F.normalize(h,dim=1)
    q=np.r_[d.val,d.test]
    refs=d.tr[torch.argsort(-(h[q]@h[d.tr].T),dim=1,stable=True)[:,:5].cpu().numpy()]
    stats=dict(recovered=True,checkpoint=str(path),sha256=sha(path),seed=seed,seconds=monotonic()-start,
               best_validation=pb.gd.metrics(d.val_y,z[d.val].argmax(1).cpu().numpy(),cfg.num_class))
    return z[q].cpu().numpy(),refs,stats


def run(t,tok,dev,hardware_info):
    import paper_bert as pb
    start=monotonic()
    target,done=checkpoint("cal",t,"encoder")
    if done:
        return
    d=data(t)
    prepare(d,tok,dev)
    # Author comparator only. Same head counts as the released encoder scripts.
    heads=16 if t.startswith("weather") else 8 if t=="healthcare_positive" else 4
    cfg=NS(d_model=64,n_heads=heads,e_layers=1,d_ff=128,dropout=.2,activation="gelu",factor=1,
          output_attention=False,task_name="classification",pred_len=0,lm_model="bert",
          seq_len=d.x.size(1),enc_in=d.x.size(2),num_class=len(SPEC[t]["classes"]))
    folder=DEST/t
    folder.mkdir(parents=True,exist_ok=True)
    queries=np.r_[d.val,d.test]
    print(t, "support/validation/queries",len(d.tr),len(d.val),len(d.test),"max tokens",d.length.max())
    results=[]
    records={}
    for seed in SEEDS:
        f=folder/f"bert_h{heads}_seed-{seed}.pt"
        rec=f.with_suffix(".json")
        raw=f.with_suffix(".npz")
        if not rec.exists():
            params=NS(**HP)
            if f.exists():
                logits,refs,info=recover(d,cfg,dev,f,params,seed)
            else:
                logits,refs,info=pb.fit(t,d,cfg,params,dev,seed,f)
            fp=save_npz(raw,logits=logits,refs=refs,ids=d.ids[queries])
            publish(rec,dict(data=fp,training=info,config=vars(cfg),hyperparameters=HP,device=hardware_info,
                             epoch_source=sha(Path(pb.__file__)),impl=sha(Path(__file__)),utc=utc()))
        note=read(rec)
        assert note["data"]==sha(raw) and note["training"]["sha256"]==sha(f)
        assert note["impl"]==sha(Path(__file__)) and note["training"]["seed"]==seed
        records[str(seed)]=sha(rec)
        with np.load(raw,allow_pickle=False) as z:
            np.testing.assert_array_equal(d.ids[queries],z["ids"])
            results.append((z["logits"],z["refs"]))
    logits,refs=map(np.stack,zip(*results))
    assert np.isin(refs,d.tr).all() and np.isfinite(logits).all()
    assert np.all(np.diff(np.sort(refs,axis=-1),axis=-1)>0)
    a=dict(logits=logits,refs=refs,seeds=SEEDS,ids=d.ids[queries],indices=queries,
           val_count=np.int64(len(d.val)),tr=d.tr)
    seal(target,"cal",t,a,__file__,setup=sha(PLAN),seeds=records,hardware=hardware_info,
         fit=len(d.tr),valid=len(d.val),queries=len(d.test),seconds=monotonic()-start)
    print(utc(),t,"TimeCAP stored",logits.shape,flush=True)


def main(args):
    check()
    todo=[t for t in args.tasks if not checkpoint("cal",t,"encoder")[1]]
    if not todo:
        return
    dev,info=device(args.physical)
    import paper_bert as pb
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(pb.BERT,local_files_only=True)
    assert tok.padding_side=="right"
    for t in todo:
        run(t,tok,dev,info)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--physical",type=int,choices=(0,1),required=True)
    p.add_argument("--tasks",choices=TASKS,nargs="+",default=TASKS)
    main(p.parse_args())
