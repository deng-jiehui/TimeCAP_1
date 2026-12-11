"""Train the raw-only early encoder before testing two-stage summary acquisition."""
import argparse
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ablation_stats import RUNS, SRC, SEEDS, read, sha, write
from a0_final_train import SOURCE, VARIANTS
from class_exit_replay import CITIES, OUT as PREFIX
from residual_case_reader import REPLAY
from weather_summary_swap import frozen

OUT=RUNS/'timecap_staged_summary_exit_k5_q16-33_d64_lr-3e4_bs-32_ep-12_seed2026'


def train(out,region,ds):
    import torch
    sys.path[:0]=[str(SRC),str(SRC/'fnspid')]
    from fnspid.train_structured_only import MyStructuredModel,safe_stats,set_seed
    torch.set_num_threads(1)
    path=(PREFIX if region=='fresh' else REPLAY)/ds/'split.npz'
    with np.load(path) as b:
        ids=b['ids'];fit=b['fit'];cal=b['cal'];later=b['later']
    with np.load(SOURCE/f'{ds}.npz') as z:
        np.testing.assert_array_equal(z['train_ids'][:len(ids)],ids)
        x=z['train_windows'][:len(ids)].astype('float32')
        y=torch.tensor(z['train_y'][fit],dtype=torch.long)
    folder=out/f'{region}_{ds}';folder.mkdir(exist_ok=True)
    center,scale=safe_stats(x[fit].reshape(-1,x.shape[-1]))
    x=torch.tensor((x-center)/scale)
    branches,freq,text=VARIANTS['no_text']
    assert text=='none'
    cfg=SimpleNamespace(d_model=64,n_heads=4,layers=1,dropout=.1,seq_len=x.shape[1],evidence_mode='none',
           timeseries_tokenizer='patch',multi_timeseries_tokenizers=branches,frequency_mode=freq,
           fusion_mode='token_transformer',phase_period=5,event_mode='none',summary_text_mode=text,summary_text_embedding_dim=0)
    weight=1/torch.bincount(y,minlength=2).float()
    for seed in SEEDS:
        stem=folder/f'seed{seed}'
        if stem.with_suffix('.json').exists():continue
        start=time.monotonic();set_seed(seed)
        net=MyStructuredModel(cfg,1,x.shape[-1],2)
        opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.0001)
        gen=torch.Generator().manual_seed(seed)
        for _ in range(12):
            net.train()
            for ix in torch.randperm(len(fit),generator=gen).split(32):
                opt.zero_grad(set_to_none=True)
                loss=torch.nn.functional.cross_entropy(net(x[ix],{},{}),y[ix],weight=weight)
                loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        net.eval()
        with torch.inference_mode():
            p=torch.cat([net(x[ix],{},{}).softmax(1) for ix in torch.arange(len(ids)).split(128)]).numpy()
        np.savez_compressed(stem.with_suffix('.npz'),cal=p[cal],later=p[later],cal_ids=ids[cal],later_ids=ids[later])
        torch.save(net.state_dict(),stem.with_suffix('.pt'))
        write(stem.with_suffix('.json'),dict(seed=seed,seconds=time.monotonic()-start,split_sha=sha(path),fit=len(fit)))
    print('trained',region,ds,flush=True)


def main(out):
    out.mkdir(exist_ok=True)
    frozen(out/'protocol.json',dict(seed=2026,seeds=SEEDS,k=5,lr=.0003,batch=32,epochs=12,weight_decay=.0001,
        hypothesis='Move conditional computation to both sides of summary generation. High-confidence raw-only decisions skip the current summary and classifier. Of remaining cases, a class-calibrated corroboration score can skip only the final LLM; the remainder uses the unmodified five-case LLM. Historical reference summaries already exist.',
        policy='Raw-only class-conditional upper one sixth exits before summarization. Among remaining queries allocate a further one fifth to cheap exits, using the smaller class confidence when both views agree. Compute class thresholds only from sequential calibration data; always defer disagreements. Aggregate nominal fraction one third. No optimization of budgets or thresholds on later.',
        controls='Always call; raw-only exit at one third; summary A0 only at one third; two-stage without cross-view agreement (rank by post-summary confidence); two-stage uniform random with identical nominal budgets. Report F1, accuracy, paired intervals, exact tests, cold summary plus classification call counts, warm classification tokens. Count one current summary per processed query in the cold counterfactual; cache or batching could change real service cost.',
        data='Previously inspected seven development tasks and time-disjoint original-train Houston and New York, plus earliest nested training-prefix replay in three cities. Skill-check raw-only A0, summary A0 and original LLM before intervention. Source cities and known base skill gates of the first-stage study were known. New York uses its own calibration for its base-skill check, but all operating cuts transfer from Houston. Fresh prefix refits models from scratch. No official test.',
        training='Archive uses existing independently trained no-text and original A0 checkpoints with historical validation-based early stopping. Both historical original-train replays refit the same no-text architecture, 12 fixed epochs and 3 seeds. All LLM prompts and natural answers held fixed. No LLM inference in raw early-exit callback.',
        literature=['https://arxiv.org/abs/2502.11418','https://arxiv.org/abs/2305.05176','https://arxiv.org/abs/2207.07061'],
        script_sha=sha(__file__)))
    shutil.copy(Path(__file__).with_name('requirements.txt'),out/'requirements.txt')
    for region,cities in [('fresh',CITIES),('historic',('weather_hs','weather_ny'))]:
        for ds in cities: train(out,region,ds)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args().out)
