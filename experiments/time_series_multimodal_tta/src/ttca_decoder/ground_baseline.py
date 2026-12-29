"""Retrain source encoder, keep its retrieval and language votes fixed across arms."""
import argparse
import json
import os
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from ground_data import ROOT, DS, HERE, GPU, SEEDS, load, sha, write, manifest, metrics, skill
from model import Model

CONFIG = dict(d_model=32,n_heads=4,e_layers=1,d_ff=64,dropout=.15,activation="gelu",factor=1,
              output_attention=False,task_name="classification",pred_len=1,lm_model="precomputed",
              text_embedding_dim=1024)


def device(physical):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU[physical])
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.device_count()==1
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device('cuda:0')


def fit(d, mode, seed, root, args):
    torch.manual_seed(seed)
    start = monotonic()
    x = torch.tensor(d.x,dtype=torch.float32,device=args.device)
    c = torch.tensor(d.card,device=args.device)
    s = torch.tensor(d.emb,device=args.device)
    y = torch.tensor(d.y,device=args.device)
    cfg = SimpleNamespace(**CONFIG,seq_len=x.size(1),enc_in=x.size(2),num_class=d.k)
    net = Model(cfg,args.device,patch_len=16,stride=8).to(args.device)
    extra = nn.Linear(c.size(1),d.k,bias=False).to(args.device)
    nn.init.zeros_(extra.weight)
    card = c if mode == "card" else torch.zeros_like(c)
    opt = torch.optim.AdamW([*net.parameters(),*extra.parameters()],lr=args.lr)
    stream = torch.Generator().manual_seed(seed)
    for _ in range(args.epochs):
        net.train()
        for ii in torch.randperm(len(d.tr),generator=stream).split(args.batch):
            idx = d.tr[ii.numpy()]
            logits = net(x[idx],s[idx])[0]+extra(card[idx])
            loss = nn.functional.cross_entropy(logits,y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with (root/f"{mode}_seed-{seed}.pt").open("xb") as f:
        torch.save(dict(model=net.state_dict(),card=extra.state_dict()),f)
    net.eval()
    with torch.inference_mode():
        z, h = zip(*(net(xb,sb) for xb,sb in zip(x.split(128),s.split(128))))
        scores = (torch.cat(z)+extra(card)).cpu().numpy()
        h = torch.cat(h)
    val = metrics(d.y[d.cal],scores[d.cal].argmax(1),d.k)
    return scores, h, dict(seed=seed,seconds=monotonic()-start,cal=val)


def refs(d, h, seed, stream):
    z = torch.nn.functional.normalize(h,dim=1)
    tr = d.tr[d.valid[d.tr]]
    qs = d.qs[d.valid[d.qs]]
    top = tr[torch.argsort(-(z[qs]@z[tr].T),dim=1,stable=True)[:,:5].cpu().numpy()]
    assert (d.ready[top]<d.start[qs,None]).all()
    for q, pos in zip(qs,top):
        examples = [dict(id=d.ids[j],text=d.texts[j],label=int(d.y[j])) for j in pos]
        stream.write(json.dumps(dict(id=d.ids[q],task=d.ds,seed=seed,query=d.texts[q],
                                     examples=examples),ensure_ascii=False)+'\n')
    return top


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--epochs",type=int,default=10)
    ap.add_argument("--batch",type=int,default=64)
    ap.add_argument("--lr",type=float,default=.001)
    ap.add_argument("--physical-gpu",type=int,choices=GPU,default=0)
    a = ap.parse_args()
    np.random.seed(2026)
    a.device = device(a.physical_gpu)
    out = a.out
    root = out/'base'
    root.mkdir(exist_ok=False,parents=True)
    (out/'reader_in').mkdir()
    write(root/'params.json',dict(encoder=CONFIG,seeds=SEEDS,lr=a.lr,epochs=a.epochs,batch=a.batch,
        physical_gpu=a.physical_gpu,logical_gpu=GPU[a.physical_gpu],
        device=torch.cuda.get_device_name(0),patch=16,stride=8,optimizer='AdamW',topk=5,similarity='cosine',
        prefix='through last prior strict calibration position, no old select or test',
        chrono=[.60,.20,.20],purge='earlier target_ready < first later input',
        code={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),HERE/'ground_data.py',
              ROOT/'encoder/model.py',HERE.parent/'timecap_research/features.py']}))
    for ds in DS:
        d = load(ds)
        dest = root/ds
        dest.mkdir()
        write(dest/'split.json',manifest(d))
        pack = dict(ids=d.ids)
        logs = {}
        for mode in ['encoder','card']:
            scores, hidden, rows = zip(*(fit(d,mode,seed,dest,a) for seed in SEEDS))
            pack[mode] = np.stack(scores)
            logs[mode] = rows
            if mode=='encoder':
                f = out/'reader_in'/f'{ds}.jsonl'
                with f.with_suffix('.partial').open('x') as stream:
                    pack['neighbors'] = np.stack([refs(d,h,seed,stream) for seed,h in zip(SEEDS,hidden)])
                os.link(f.with_suffix('.partial'),f)
                f.with_suffix('.partial').unlink()
                logs['input_sha'] = sha(f)
                logs['skill'] = skill(d.y[d.cal],np.mean(scores,axis=0)[d.cal].argmax(1),d.k,2026)
            print(ds,mode,round(sum(r['seconds'] for r in rows),2),flush=True)
        np.savez_compressed(dest/'pred.npz',**pack)
        write(dest/'validation.json',logs)
    write(root/'done.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()})


if __name__=='__main__':
    main()

