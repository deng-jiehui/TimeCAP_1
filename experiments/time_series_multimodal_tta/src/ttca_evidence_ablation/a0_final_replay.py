"""Replay the archived A0 and component ablation checkpoints on the same development IDs."""
import argparse
import os
import sys
import time
import numpy as np

from ablation_stats import DATASETS,SEEDS,SRC,RUNS,Path,read,sha,write,metrics
from a0_final_train import SOURCE

ARCHIVE=RUNS/'encoder_module_ablation_20261119_d64_h4_l1_lr-3e4_bs-32_ep-30'
ARMS={'archive_full':'full','archive_no_fft':'patch_point','archive_no_point':'patch_frequency',
      'archive_no_text':'full_no_text','archive_patch_text':'patch'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--archive',type=Path,default=ARCHIVE)
    p.add_argument('--source',type=Path,default=SOURCE)
    p.add_argument('--physical-gpu',type=int,choices=range(4),default=0)
    args=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=str({0:2,1:3,2:0,3:1}[args.physical_gpu])
    import torch
    sys.path[:0]=[str(SRC),str(SRC/'fnspid')]
    from fnspid.train_structured_only import MyStructuredModel,safe_stats
    from fnspid.ttt_structured_only import model_args_from_summary
    torch.set_num_threads(1)
    start=time.monotonic()
    dest=args.run/'archive_replay'
    dest.mkdir(exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(dest)
    log=[]
    for ds in DATASETS:
        with np.load(args.source/f'{ds}.npz') as z:
            train=z['train_windows'].astype('float32')
            center,scale=safe_stats(train.reshape(-1,train.shape[-1]))
            x=torch.as_tensor((z['val_windows'].astype('float32')-center)/scale,device='cuda:0')
            t=torch.as_tensor(z['val_summary'].astype('float32'),device='cuda:0')
            ids=z['val_ids']; y=z['val_y']; canonical=z['base']
        pred={}
        for alias,folder in ARMS.items():
            probabilities=[]
            for i,seed in enumerate(SEEDS):
                paths=list((args.archive/folder/f'seed{seed}').glob(f'*_{ds}_seed{seed}_*/summary.json'))
                assert len(paths)==1
                s=read(paths[0]);ck=paths[0].with_name('best_model.pth')
                assert s['test_metrics'] is None and s['dataset']==ds
                cfg=model_args_from_summary(s)
                net=MyStructuredModel(cfg,1,x.shape[-1],s['model']['num_classes']).to('cuda:0').eval()
                net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
                with torch.inference_mode():
                    prob=torch.cat([net(x[j:j+32],{}, {'summary_text_embedding':t[j:j+32]}).softmax(1)
                                    for j in range(0,len(x),32)]).cpu().numpy()
                probabilities.append(prob)
                actual=metrics(y,prob.argmax(1),prob.shape[-1])
                # Some validation sections can be single-class; recorded macro uses sklearn labels.
                from sklearn.metrics import f1_score
                f1=f1_score(y,prob.argmax(1),average='macro')
                np.testing.assert_allclose(f1,s['best_val_metrics']['f1_macro'],atol=1e-8,err_msg=f'{ds}/{alias}/{seed}')
                log.append(dict(ds=ds,arm=alias,seed=seed,ck_sha=sha(ck),epoch=s['best_epoch'],
                        replay_accuracy=actual['accuracy'],archived_f1=f1,
                        canonical_max_diff=float(np.abs(prob-canonical[i]).max()) if alias=='archive_full' else None))
            pred[alias]=np.stack(probabilities)
        np.savez_compressed(dest/f'{ds}.npz',ids=ids,**pred)
        print(ds,flush=True)
    write(dest/'audit.json',dict(records=log,seconds=time.monotonic()-start,script_sha=sha(__file__)))


if __name__=='__main__':
    main()
