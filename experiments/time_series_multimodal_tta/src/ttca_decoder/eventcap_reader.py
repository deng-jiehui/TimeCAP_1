"""Rebuild each prompt from the new encoder's training neighbors for both readers."""
import argparse
import os
from pathlib import Path
from time import monotonic
import numpy as np
import ground_data as gd
from ground_reader import DEFAULT,task_spec,metadata
from eventllm_api import Reader,OPTIONS,MODEL,PRED,digest
from eventcap_train import READ,READERS


def build(out,ds):
    root=out/"models"/ds
    source=out/"texts"/(ds+".json")
    stamp=gd.read(root/"done.json")
    assert gd.sha(source)==stamp["texts"] and gd.sha(root/"scores.npz")==stamp["arrays"]
    rows=gd.read(source)["rows"]
    q,names=task_spec(ds)
    letters="ABC"[:len(names)]
    options=" / ".join(f"{a} = {b}" for a,b in zip(letters,names))
    head=f"{q}\nReply with exactly one letter. {options}\nReview these five past examples."
    prompts,keys=[],[]
    with np.load(root/"scores.npz") as z:
        n=len(z["ids"])
        np.testing.assert_array_equal(z["ids"],[r["id"] for r in rows[:n]])
        labels=dict(zip(z["tr"],z["train_y"]))
        qs=np.r_[z["cal"],z["hold"]]
        assert len(set(labels)&set(qs))==0
        for arm,field in READ.items():
            refs=z["refs_"+arm]
            assert refs.shape==(3,len(qs),5)
            for seed,arr in zip(gd.SEEDS,refs):
                for i,idx in zip(qs,arr):
                    assert len(set(idx))==5 and all(j in labels and rows[j]["ready"]<rows[i]["start"] for j in idx)
                    lines=[head]
                    for rank,j in enumerate(idx,1):
                        lines.append(f"Summary #{rank}: {rows[j][field]}\nOutcome #{rank}: {letters[labels[j]]}")
                    lines.append(f"Current summary: {rows[i][field]}\nAnswer with one letter only.")
                    prompts.append("\n\n".join(lines))
                    keys.append((arm,seed,rows[i]["id"]))
    return prompts,keys,len(letters)


def local_model(gpu):
    os.environ["CUDA_VISIBLE_DEVICES"]=str(gd.GPU[gpu])
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.manual_seed(2026)
    torch.set_num_threads(1)
    tok=AutoTokenizer.from_pretrained(DEFAULT,local_files_only=True,padding_side="left")
    tok.pad_token=tok.eos_token
    net=AutoModelForCausalLM.from_pretrained(DEFAULT,dtype=torch.float16,attn_implementation="sdpa",
                                             local_files_only=True).eval().to("cuda")
    config=dict(model=str(DEFAULT),weights={f.name:gd.sha(f) for f in DEFAULT.glob("*.safetensors")},
                physical=gpu,logical=gd.GPU[gpu],gpu=torch.cuda.get_device_name())
    return tok,net,config


def local(prompts,model,batch):
    import torch
    tok,net,config=model
    unique=sorted(set(prompts))
    texts=[tok.apply_chat_template([{"role":"user","content":s}],tokenize=False,
            add_generation_prompt=True) for s in unique]
    order=sorted(range(len(texts)),key=lambda i:len(texts[i]),reverse=True)
    results={}
    tokens=0
    with torch.inference_mode():
        for off in range(0,len(order),batch):
            ix=order[off:off+batch]
            x=tok([texts[j] for j in ix],return_tensors="pt",padding=True,
                   add_special_tokens=False,truncation=False).to("cuda")
            assert x.input_ids.shape[1]<net.config.max_position_embeddings
            tokens+=int(x.attention_mask.sum())
            z=net(**x,logits_to_keep=1,use_cache=False).logits[:,-1]
            assert torch.isfinite(z).all()
            for i,idx in zip(ix,z.argmax(1).tolist()):
                results[unique[i]]=tok.decode([idx]).strip()
            if off%(batch*50)==0:
                print("local",off,len(order),flush=True)
    return [results[p] for p in prompts],dict(config,batch=batch,tokens=tokens)


def run(a,ds,api,model):
    root=a.out/"votes"
    path=root/(ds+"_"+a.reader+".json")
    if path.exists():
        old=gd.read(path)
        assert old["input"]==gd.sha(a.out/"models"/ds/"done.json") and old["options"]==OPTIONS
        assert old["max_tokens"]==PRED
        print(ds,a.reader,"already computed",flush=True)
        return
    # When the two local queues meet, the other worker already owns this task.
    if api and (root/(ds+"_remote.active")).exists():
        print(ds,"already active remote reader",flush=True)
        return
    if not api:
        try:
            (root/(ds+"_qwen.claim")).touch(exist_ok=False)
        except FileExistsError:
            print(ds,"active local reader",flush=True)
            return
    start=monotonic()
    prompts,keys,k=build(a.out,ds)
    print(ds,len(prompts),len(set(prompts)),flush=True)
    if api:
        records=api.many(ds,prompts,PRED)
        assert set(r["model"] for r in records)=={"deepseek-v4-1-flash-261017"}
        answers=[r["text"] for r in records]
        config=dict(model=MODEL,workers=a.workers,receipt_keys=[r["key"] for r in records])
    else:
        answers,config=local(prompts,model,a.batch)
    # Identical parser and fallback for either model. Never remove an invalid sample.
    predictions=[ord(s)-65 if s in list("ABC"[:k]) else -1 for s in answers]
    metadata(path,dict(config=config,code=gd.sha(__file__),input=gd.sha(a.out/"models"/ds/"done.json"),
              options=OPTIONS,max_tokens=PRED,n=len(keys),unique=len(set(prompts)),keys=keys,
              hashes=[digest(p) for p in prompts],seconds=monotonic()-start,
              invalid=predictions.count(-1),pred=predictions))
    print(ds,a.reader,"done",predictions.count(-1),round(monotonic()-start,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--datasets",nargs="+",choices=gd.DS,default=gd.DS)
    p.add_argument("--reader",choices=READERS,required=True)
    p.add_argument("--env",type=Path,default=gd.ROOT/".env")
    p.add_argument("--workers",type=int,default=20,choices=range(1,33))
    p.add_argument("--physical-gpu",type=int,choices=gd.GPU,default=1)
    p.add_argument("--batch",type=int,default=16)
    a=p.parse_args()
    (a.out/"votes").mkdir(exist_ok=True)
    api=Reader(a.out/"votes",a.workers,a.env) if a.reader=="deepseek" else None
    model=local_model(a.physical_gpu) if not api else None
    for ds in a.datasets:
        run(a,ds,api,model)

