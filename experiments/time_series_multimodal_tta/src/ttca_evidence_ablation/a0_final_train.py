"""A0 leave-one-branch-out retraining matched to the frozen 12-epoch A0 run."""
import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

from ablation_stats import DATASETS, SEEDS, RUNS, SRC, Path, read, sha, write

SOURCE=RUNS/'evidence_ablation_20261108_canonical_lr-3e4_bs-32_seed-2026'
FIXED=RUNS/'timecap_context_prototype_20261120_lr-3e4_bs-32_ep-12_ridge-1'
VARIANTS={'full':('patch,daily','append','append'),'no_patch':('daily','append','append'),
          'no_point':('patch','append','append'),'no_fft':('patch,daily','none','append'),
          'no_text':('patch,daily','append','none')}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--fixed',type=Path,default=FIXED)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--physical-gpu',type=int,choices=range(4),default=2)
    args=p.parse_args()
    logical={0:2,1:3,2:0,3:1}[args.physical_gpu]
    os.environ['CUDA_VISIBLE_DEVICES']=str(logical)
    sys.path[:0]=[str(SRC),str(SRC/'fnspid')]
    import torch
    from fnspid.train_structured_only import MyStructuredModel,safe_stats,set_seed
    torch.set_num_threads(1)
    device=torch.device('cuda:0')
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    prev=read(args.fixed/'protocol.json')
    assert (prev['epochs'],prev['batch'],prev['lr'],prev['weight_decay'])==(12,32,.0003,.0001)
    write(out/'protocol.json',dict(source=str(args.source.resolve()),fixed_run=str(args.fixed.resolve()),
        script_sha=sha(__file__),lr=.0003,batch=32,epochs=12,weight_decay=.0001,seeds=SEEDS,
        variants=VARIANTS,physical_gpu=args.physical_gpu,logical_gpu=logical,device=torch.cuda.get_device_name(0),
        scope='Retrospective development IDs only. Reuse common fit/calibration/score indices from fixed-budget A0, no validation-based epoch or architecture selection. Compare original canonical A0 separately to original TimeCAP encoder, P4, and locally reconstructed fusion.'))
    start=time.monotonic()
    for ds in DATASETS:
        dest=out/ds
        dest.mkdir()
        source=args.source/f'{ds}.npz'
        assert read(args.fixed/ds/'fit.json')['source_sha256']==sha(source)
        with np.load(source) as z,np.load(args.fixed/ds/'split.npz') as b:
            tr=b['train'];truth=z['train_y'][tr]
            np.testing.assert_array_equal(z['val_ids'],b['val_ids'])
            np.testing.assert_array_equal(z['train_ids'][tr],b['train_ids'])
            train=z['train_windows'][tr].astype('float32')
            center,scale=safe_stats(train.reshape(-1,train.shape[-1]))
            x=torch.as_tensor((np.concatenate([train,z['val_windows']]).astype('float32')-center)/scale,device=device)
            tx=torch.as_tensor(np.concatenate([z['train_summary'][tr],z['val_summary']]).astype('float32'),device=device)
            y=torch.as_tensor(truth.astype('int64'),device=device)
        n=len(y); nc=int(y.max())+1; weight=1/torch.bincount(y,minlength=nc).float()
        for seed in SEEDS:
            for arm,(branches,freq,text) in VARIANTS.items():
                if arm=='full' and not (ds=='weather_ny' and seed==SEEDS[0]):
                    continue
                started=time.monotonic()
                cfg=SimpleNamespace(d_model=64,n_heads=4,layers=1,dropout=.1,seq_len=x.shape[1],evidence_mode='none',
                    timeseries_tokenizer='patch',multi_timeseries_tokenizers=branches,frequency_mode=freq,
                    fusion_mode='token_transformer',phase_period=5,event_mode='none',summary_text_mode=text,
                    summary_text_embedding_dim=tx.shape[-1] if text=='append' else 0)
                set_seed(seed)
                model=MyStructuredModel(cfg,1,x.shape[-1],nc).to(device)
                opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
                def logits(i):
                    return model(x[i],{}, {'summary_text_embedding':tx[i]} if text=='append' else {})
                for _ in range(12):
                    model.train()
                    for i in torch.randperm(n,device=device).split(32):
                        opt.zero_grad(set_to_none=True)
                        torch.nn.functional.cross_entropy(logits(i),y[i],weight=weight).backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                        opt.step()
                model.eval()
                with torch.inference_mode():
                    # Mirror the reference batching, including the fit/validation boundary.
                    probs=torch.cat([logits(i).softmax(1) for i in torch.arange(len(x),device=device).split(128)]).cpu().numpy()[n:]
                stem=dest/f'{arm}_seed{seed}'
                np.savez_compressed(stem.with_suffix('.npz'),prob=probs)
                torch.save(model.state_dict(),stem.with_suffix('.pt'))
                replay=None
                if arm=='full':
                    with np.load(args.fixed/ds/f'seed{seed}.npz') as z:
                        saved=z['a0'][n:]
                    replay=float(np.abs(probs-saved).max())
                    np.testing.assert_allclose(probs,saved,atol=.001,rtol=.001)
                write(stem.with_suffix('.json'),dict(seconds=time.monotonic()-started,replay_error=replay,
                    n_parameters=sum(p.numel() for p in model.parameters()),seed=seed,arm=arm))
            print(ds,seed,flush=True)
    write(out/'training.json',dict(seconds=time.monotonic()-start))


if __name__=='__main__':
    main()
